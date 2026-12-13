# Gneiss Standard Library Extension Contract

This contract specifies the general-purpose standard library under `stdlib/gneiss/`.
The [concurrency contract](concurrency-contract.md) owns host primitives;
the standard library composes them in Gneiss.

All modules MUST obey:
- **Gneiss conventions:** curried, **data-last**, explicit `(export ...)`, explicit `(decl ...)` on every exported binding, formatted canonically (`gneiss.fmt-cli --check`).
- **VM cost model (`AGENTS.md` §2):** zero hidden $O(N^2)$ `vec-slice`/`vec-concat`/`str-slice-bytes` loops, zero per-call constant allocations, tail-recursive loops (bounded call stack), $O(\log N)$ map/set/heap operations, and $O(N \log N)$ builders/sorting.
- **Corpus completeness:** every Stage 0-compatible `stdlib/gneiss/<mod>.gneiss` MUST be registered in `tests/stage3_compiler.rs` (`stdlib_differentials!`) and `tests/stage3_resolve.rs` (`entries!`). Post-seed modules (`macros`, `parse`, `http`, using macros or `(do ...)`) receive self-hosted coverage instead; formatter inventories still include them; self-hosted compilation exercises their reader path.

**Explicit non-goals:** No `gneiss.grid` module (left to users), no new VM primitives or typeclasses. `gneiss.parse.let-parse` uses the existing hygienic macro engine.

---

## 1. Module Dependency Graph (Strictly Acyclic)

```text
Layer 0 (primitives only):
  gneiss.option, gneiss.result, gneiss.list, gneiss.char, gneiss.ord, gneiss.int, gneiss.pair, gneiss.clock

Layer 1 (depends on Layer 0):
  gneiss.vec       (option, list, ord)
  gneiss.bytes     (vec)
  gneiss.queue     (option, list)
  gneiss.int-map   (option, vec)
  gneiss.str-map   (option, vec)
  gneiss.int-set   (option, vec, int-map)
  gneiss.str-set   (option, vec, str-map)
  gneiss.map       (ord, option, vec)
  gneiss.set       (ord, option, vec, map)
  gneiss.heap      (ord, option, vec)

Layer 2 (depends on Layer 0–1):
  gneiss.str       (option, char, vec)
  gneiss.flow      (bytes)
  gneiss.fs        (bytes)
  gneiss.net       (primitive capabilities)
  gneiss.span      (option, vec, str)
  gneiss.reader, gneiss.fmt, gneiss.fmt-cli

Layer 3:
  gneiss.parse     (char, list, str, vec; exports a self-hosted macro)
  gneiss.http      (flow, bytes, str, int, vec, clock, net)
```

---

### Capability I/O: `gneiss.flow`

Acquire `Env` at the application boundary with `with-env`. Pass only the
`Source` or `Sink` a function needs. The module borrows endpoints: it never
opens, closes, or retries them, and never looks up a default environment.
The caller owns their lifetime. These are conventions for library code;
the language still exposes ambient seed I/O. `Fs` and `Net` are described
by the [concurrency contract](concurrency-contract.md#host-authorities).

| Export | Contract |
| --- | --- |
| `fold-chunks : (a -> Bytes -> Result String a) -> a -> Source -> Result String a` | Deliver nonempty chunks in order until EOF, stopping on the first read or callback error. Chunk boundaries carry no meaning. |
| `copy : Sink -> Source -> Result String Unit` | Stream raw bytes to the sink with bounded buffering. Finish each write before the next read. A failed write may have consumed the current chunk. |
| `read-exact : Int -> Source -> Result String Bytes` | Read exactly N bytes without consuming the next frame. Zero succeeds without reading. Premature EOF returns `Err "unexpected EOF"`. |
| `read-all : Int -> Source -> Result String Bytes` | Read through EOF with a byte limit. At the limit probe one more byte; if present consume only that extra byte and return `Err "input too large"`. |
| `read-text : Int -> Source -> Result String String` | As `read-all`, then decode UTF-8 once, including scalars spanning chunks. Invalid encoding returns `Err "invalid UTF-8"`. |
| `read-until : Bytes -> Int -> Source -> Result String Bytes` | Read bytes until delimiter (inclusive) within a positive byte limit, keeping trailing bytes buffered on `Source`. Returns empty `Bytes` on clean EOF, partial bytes on EOF before delimiter, or `Err "input too large"` at the limit without a match. Rejects nonpositive limits with `Err "nonpositive read limit"` and empty delimiters with `Err "empty delimiter"`. |
| `read-line : Int -> Source -> Result String (Option String)` | Read one line up to `\n` within a positive byte limit, stripping a trailing `\r\n` or `\n`. Returns `Ok None` on clean EOF, `Err "input too large"` at the limit without `\n`, and `Err "invalid UTF-8"` on malformed UTF-8. |
| `write-text`, `write-line : Sink -> String -> Result String Unit` | Write UTF-8 verbatim, with one additional LF for `write-line`. |

Negative counts/limits return `Err "negative byte count"` without reading
(for `read-until` and `read-line`, nonpositive limits return `Err "nonpositive read limit"`).
Propagate endpoint and callback errors unchanged. No rollback of prior I/O.
Read in bounded chunks (at most 8192 bytes); never allocate from the requested
limit or add one to it. Accumulate buffered reads using `BytesBuilder`.

Acceptance: FLOW-1 binary streaming with mocks and CLI pipes, FLOW-2 exact
frames and limit boundaries including zero, FLOW-3 UTF-8 split across reads
and malformed input, FLOW-4 closed handles and callback failure with no
subsequent read, FLOW-5 a self-hosted cookbook example using explicit handles,
FLOW-6 buffered framing (`read-until` / `read-line`) with split delimiters,
mixed framed/raw reads, exact-limit overflow precedence, and UTF-8 lines.

### Capability time: `gneiss.clock`

`after-ms : Int -> Clock -> Result String Int` computes an absolute deadline
on the given monotonic clock. Negative delays return `Err "negative delay"`;
overflow returns `Err "Int overflow"`. `remaining-ms : Int -> Clock -> Int`
returns zero at or past a deadline (including `i64::MIN`), and
`sleep-until : Int -> Clock -> Unit` sleeps for the remaining interval,
returning immediately if due. `measure : Clock -> (Unit -> a) -> Pair a Int`
calls its thunk once, returning its result and elapsed milliseconds.
CLK-1: test deadlines, nesting, exact elapsed time and boundaries on mock clocks.
Absolute times are meaningful only on the same clock; this is not wall time.

### Directories and TCP

`gneiss.fs` takes an explicit directory. `subdir : Fs -> String -> Result String Fs`
restricts it to an existing child. `read-bytes : Fs -> Int -> String -> Result String Bytes`
and `read-text : Fs -> Int -> String -> Result String String` take a byte
limit then a relative path. `write-bytes : Fs -> String -> Bytes -> Result String Unit`
and `write-text : Fs -> String -> String -> Result String Unit` take the path
then contents. Text uses strict UTF-8. See CAP-1/2 for confinement.

`gneiss.net` packages a connected pair as `Connection` with `source : Source`
and `sink : Sink` fields and a listening socket as `Listener`. Export
`connect : Net -> Int -> String -> Result String Connection` (timeout then address),
`listen : Net -> String -> Result String Listener`,
`local-addr : Listener -> Result String String`,
`accept : Int -> Listener -> Result String Connection`,
`close-listener : Listener -> Result String Unit`,
`close : Connection -> Result String Unit`,
`with-connection : Net -> Int -> String -> (Connection -> Result String a) -> Result String a`,
and `with-listener : Net -> String -> (Listener -> Result String a) -> Result String a`.
Close both directions even if the first fails. The listener token itself cannot
initiate connections or create more listeners. Connection setup timeouts do not
bound subsequent I/O. `with-connection` and `with-listener` run their callback
inside a `with-switch` with a `switch-on-release` close hook: connect/listen
errors return directly; on normal `Ok v`, an explicit idempotent close runs
before returning (surfacing any close error); on `Err e`, close runs best-effort
and `Err e` is preserved; on callback trap or outer fiber cancellation, the
release hook closes the resource before propagating trap (`panic`) or
cancellation (`fiber-yield ()`). Acquisition runs inside the switch. Without
an atomic acquire-and-register primitive, cancellation between connect/listen
returning and hook registration falls back to runtime handle reclamation.

### HTTP over borrowed streams (`gneiss.http`)

`gneiss.http` is a post-seed stdlib module (compiled via the self-hosted
compiler, using `(do ...)`). It operates over caller-owned borrowed `Source`
and `Sink` endpoints and neither dials nor closes connections.

#### Legacy close-delimited GET helpers (preserved byte-for-byte)
`write-get : Sink -> String -> String -> Result String Unit` takes a Host
authority and origin-form target, sending HTTP/1.0 with `Host` and
`Connection: close` (rejecting unsafe hosts/targets before writing).
`read-response : Int -> Source -> Result String Response` uses `flow.read-all`
with a total wire-byte limit (including headers), waits for EOF, and returns
`Response { status : Int, body : Bytes }` for final statuses 200–599, rejecting
malformed headers, transfer encoding, duplicate/invalid `Content-Length`, body
length mismatch, and non-empty `204`/`304` bodies.

#### HTTP/1.1 fixed-length framing & keep-alive (`HTTP-3`..`HTTP-5`)
- **Types:**
  - `Version`: `Http10` | `Http11`
  - `Persistence`: `KeepAlive` | `Close`
  - `Header`: record `[name : String] [value : Bytes]` (ASCII token names, raw
    RFC 9110 field-value octets trimmed of SP/HTAB OWS only; helpers `header`,
    `header-bytes`, `find-header`, `find-header-str`).
  - `Body`: **opaque** single-use incoming body handle (empty, fixed-length on
    borrowed `Source`, or close-delimited until EOF). A runtime latch allows
    only one consumption attempt, even across fibers or if that attempt fails.
  - `BodyDone`: **opaque** completion proof returned only when a body reaches
    its exact frame boundary (`body-reusable? : BodyDone -> Bool` is `true` for
    empty/fixed-length completions and `false` for close-delimited EOF).
  - `RequestHead`: record `[method : String] [target : String] [version : Version] [headers : [Header]] [persistence : Persistence] [body : Body]`
  - `ResponseHead`: record `[status : Int] [version : Version] [headers : [Header]] [persistence : Persistence] [body : Body]`
- **Body consumption (explicit keep-alive ownership):**
  - `fold-body : (a -> Bytes -> Result String a) -> a -> Body -> Result String (Pair a BodyDone)`
  - `read-body : Int -> Body -> Result String (Pair Bytes BodyDone)`
  - `copy-body : Sink -> Body -> Result String BodyDone`
  - `drain-body : Int -> Body -> Result String BodyDone`
  - `can-reuse? : Persistence -> BodyDone -> Bool` (true iff `KeepAlive` and `body-reusable?`).
  - Callers must pair each head's persistence with the `BodyDone` from consuming
    that same exchange's body. A connection may only be reused when
    `can-reuse?` holds; any partial read, error, or omitted consumption requires
    closing the connection.
- **Stream head readers (byte-level wire parsing via `flow.read-until`):**
  - `read-request-head : Int -> Int -> Source -> Result String (Option RequestHead)`
    takes `max-head-bytes`, `max-headers`, and `source`; returns `Ok None` on
    clean EOF before the request line. Parses `METHOD SP target SP HTTP/1.(0|1) CRLF`
    (origin-form targets, `*` only for `OPTIONS`; rejects `CONNECT`), requires
    exactly one valid `Host` for HTTP/1.1, rejects `TE+CL`, duplicate/invalid/overflow
    `Content-Length`, whitespace before `:`, obs-fold, bare CR/LF, and unsupported
    `Expect`. Accepts HTTP/1.1 `Transfer-Encoding: chunked` (case-insensitive,
    single `chunked` coding only; rejects `Transfer-Encoding` on HTTP/1.0 and
    unknown/duplicate/nonfinal codings). Requests without `Content-Length` or
    `Transfer-Encoding` have `BodyEmpty`.
    Both the request reader and writer accept `Host` authorities consisting of
    a nonempty ASCII unreserved name (`[A-Za-z0-9._~-]+`), IPv4 address, or
    bracketed IPv6 literal, optionally followed by `:port` (decimal 0–65535).
  - `read-response-head : String -> Int -> Int -> Source -> Result String ResponseHead`
    takes originating `method`, `max-head-bytes`, `max-headers`, and `source`.
    Rejects `CONNECT` and `101` upgrades, skips bounded interim `1xx` responses
    (counted against `max-head-bytes`), frames `HEAD`/`204`/`304` as `BodyEmpty`,
    HTTP/1.1 `Transfer-Encoding: chunked` as streaming chunked `Body`, fixed
    `Content-Length` as `BodyFixed`, and unframed responses as close-delimited
    `BodyUntilEof` with forced `Close` persistence.
    Interim `Connection: close` forces `Close` on the final head. `Content-Length`
    and `Transfer-Encoding` are forbidden on `1xx` and `204` (`Content-Length`
    remains permitted as metadata on `304` and otherwise eligible `HEAD` responses).
- **Outgoing writers (HTTP owns framing headers, coalesced writes):**
  - `write-request : Sink -> String -> String -> String -> [Header] -> Persistence -> Bytes -> Result String Unit`
    takes `sink`, `method`, `host`, `target`, `headers`, `persistence`, `body`.
  - `write-response : Sink -> Version -> Int -> [Header] -> Persistence -> Bytes -> Result String Unit`
  - `write-head-response : Sink -> Version -> Int -> [Header] -> Persistence -> Option Int -> Result String Unit`
  - All writers validate inputs before writing, reject caller-supplied
    `Host`/`Content-Length`/`Transfer-Encoding`/`Connection`/`Upgrade`/`TE` headers,
    forbid non-empty bodies on `TRACE` requests and `204`/`205`/`304` responses,
    emit exact framing (`write-response` omits length for `204`/`304` and emits
    `Content-Length: 0` for `205`) and `Connection` headers,
    and coalesce head + small bodies (`<= 65536` bytes) into a single `flow-write`.

#### Chunked streaming & scoped HTTP/1.1 server (`HTTP-6`..`HTTP-8`)
- **Incoming chunked decoding (RFC 9112 §7.1):**
  - Integrated into opaque `Body` (single-use latch; returns reusable `BodyDone`
    only after consuming `0\r\n`, bounded validated trailers, and final `\r\n`).
  - Streams each chunk in bounded slices (`<= 8192` bytes) without buffering whole
    chunks in RAM; validates strict ASCII hex size (no sign/overflow), optional
    valid chunk-extension octets (SP/HTAB around separators and in quoted values,
    no bare CR/LF or other controls), exact chunk `\r\n` terminator,
    bounded chunk-size line (`<= 1024` bytes), bounded trailers (`<= 8192` bytes
    and `<= 32` trailer fields, independent of decoded body size), and rejects
    forbidden framing/routing/auth trailers (`transfer-encoding`, `content-length`,
    `host`, `connection`, `upgrade`, `te`, `expect`, `trailer`, `authorization`,
    `proxy-authorization`, `cookie`, `set-cookie`, `content-encoding`,
    `content-type`, `content-range`, `cache-control`, `max-forwards`).
  - Legacy `read-response` continues rejecting `Transfer-Encoding` (`HTTP-2`).
- **Outgoing chunked streaming:**
  - `OutgoingBody`: `OutEmpty` | `(OutBytes Bytes)` | `(OutChunked ((Bytes -> Result String Unit) -> Result String Unit))`
  - `write-request-stream : Sink -> String -> String -> String -> [Header] -> Persistence -> OutgoingBody -> Result String Unit`
  - `write-response-stream : Sink -> Version -> Int -> [Header] -> Persistence -> OutgoingBody -> Result String Unit`
  - `OutChunked` requires `Http11` (rejects `Http10` with `"chunked encoding requires HTTP/1.1"`),
    is forbidden on `TRACE` and `204`/`205`/`304`, emits `Transfer-Encoding: chunked`
    (never `Content-Length`), ignores empty emitted chunks (never emitting a
    premature `0\r\n\r\n`), guards the emitter callback against concurrent or
    post-return calls (`Err "chunk emitter closed"`), and writes the final
    `0\r\n\r\n` terminator **only** when the producer and every write succeed.
    A scoped writer joins before return, latches the first write error for later
    emissions, and writes large chunks as one frame with payload slices of at
    most 65536 bytes.
- **Scoped server & connection loop:**
  - `OutgoingResponse`: record `[status : Int] [headers : [Header]] [body : OutgoingBody] [persistence : Persistence]`
  - `HandlerResult`: record `[response : OutgoingResponse] [body-done : Option BodyDone]`
  - `ServerConfig`: record `[max-head-bytes : Int] [max-headers : Int] [max-connections : Int] [idle-timeout-ms : Int] [request-timeout-ms : Int] [drain-timeout-ms : Int] [accept-poll-ms : Int]` plus `default-server-config : ServerConfig` and `body-empty? : Body -> Bool`.
  - `serve-connection : Clock -> Chan Unit -> ServerConfig -> (RequestHead -> Result String HandlerResult) -> net.Connection -> Result String Unit`
    runs a keep-alive loop over one connection until `Close`, clean EOF, `stop`
    signaled (`chan-try-recv stop` returns `Some _`), idle/request timeout,
    invalid head, or handler/write error. Automatically responds bodylessly to
    `HEAD` requests. Stop interrupts idle head reads and is checked again before
    handler dispatch. Only reuses the connection when the request was `KeepAlive`,
    the response was `KeepAlive`, `stop` is not signaled, AND either the request
    had an empty body or the handler returned `Some done` with `body-reusable? done`.
    When a nonempty request body was not completed, forces `Connection: close`
    on the outgoing response and closes the connection.
  - `serve : Clock -> net.Listener -> Chan Unit -> ServerConfig -> (RequestHead -> Result String HandlerResult) -> Result String Unit`
    borrows `listener` (caller owns closing it), validates positive config limits,
    enforces `max-connections` via a bounded semaphore channel (selectable against
    `stop`), runs each connection inside its **own inner `with-switch`** (trap
    isolation: one trapping handler closes that connection without terminating
    sibling connections or the server), treats `net.accept` `"timed out"` as a
    shutdown-poll retry, and on `stop` (value sent or channel closed) stops
    accepting, waits up to `drain-timeout-ms` for in-flight connections to finish,
    then cancels and joins any remaining survivors before returning `Ok ()`.

Acceptance:
- `HTTP-1`: mock exact legacy `write-get` request and injection rejection.
- `HTTP-2`: legacy `read-response` binary bodies, non-2xx, malformed framing,
  and oversize input (unchanged semantics).
- `HTTP-3`: HTTP/1.1 pure + stream request/response parsing across split
  delimiters, interim `1xx`, `HEAD`/`204`/`304`, non-UTF-8 header value octets,
  and RFC 9112 smuggling rejections (`TE+CL`, duplicate `CL`, missing/duplicate
  `Host`, bare LF, obs-fold, `101`/`CONNECT`, conflicting outgoing headers).
- `HTTP-4`: persistent keep-alive multi-exchange sequences (including pipelined
  requests in one refill, `BodyDone`/`can-reuse?` gating, clean EOF -> `None`,
  and `Connection: close` / HTTP/1.0 close transitions).
- `HTTP-5`: loopback TCP keep-alive client/server exchanges verified on both VM
  and Native (`live_allocs = 0`).
- `HTTP-6`: chunked request/response decoding & `OutChunked` streaming (multi-chunk,
  split chunk headers/terminators, chunk extensions, valid & forbidden trailers,
  chunk-line/trailer bounds independent of body size, empty emitted chunk skip,
  producer error leaving stream unterminated, post-return emitter rejection,
  `Http10`/`204`/`205`/`304`/`TRACE` chunked rejections, keep-alive after chunked).
- `HTTP-7`: `net.with-connection` / `net.with-listener` cleanup on `Ok`, `Err`,
  close-error surfacing, trap, and cancellation.
- `HTTP-8`: `http.serve` loopback tests on VM and Native (`live_allocs = 0`):
  keep-alive + chunked streaming, auto-`HEAD`, unconsumed request body forcing
  `Connection: close`, per-connection trap isolation (sibling survives!), idle
  and request timeouts, `max-connections` backpressure, and graceful shutdown
  drain + survivor cancellation.
TLS and redirects remain in subsequent slices.

## 2. Core Foundations (`stdlib-core` slice)

### 2.1 `gneiss.ord` (`stdlib/gneiss/ord.gneiss`) — *pre-landed on `main`*
- `(define-type Ordering Lt Eq Gt)`
- `compare-int : Int -> Int -> Ordering`
- `compare-str : String -> String -> Ordering`
- `compare-char : Char -> Char -> Ordering`
- `compare-bool : Bool -> Bool -> Ordering`
- `reverse : (a -> a -> Ordering) -> a -> a -> Ordering`
- `by : (a -> b) -> (b -> b -> Ordering) -> a -> a -> Ordering`
- `then : (a -> a -> Ordering) -> (a -> a -> Ordering) -> a -> a -> Ordering`
- `is-lt?`, `is-eq?`, `is-gt? : Ordering -> Bool`

### 2.2 `gneiss.int` (`stdlib/gneiss/int.gneiss`)
- `abs : Int -> Int` (traps on `i64::MIN` overflow)
- `min : Int -> Int -> Int`
- `max : Int -> Int -> Int`
- `clamp : Int -> Int -> Int -> Int` (`clamp lo hi x`)
- `signum : Int -> Int` (`-1`, `0`, `1`)
- `even? : Int -> Bool`
- `odd? : Int -> Bool`
- `div-euclid : Int -> Int -> Int` and `mod-euclid : Int -> Int -> Int` (data-last `(div-euclid d x)` and `(mod-euclid d x)` forming a true Euclidean pair matching Rust `i64::div_euclid`/`rem_euclid`: `d * q + r == x` with `0 <= r < |d|` for all non-zero `d`, including negative `d`; traps on `d = 0` or `i64::MIN / -1`)
- `gcd : Int -> Int -> Int` (non-negative; handles negatives and `0`, trapping on unrepresentable `i64::MIN` magnitude such as `gcd MIN 0` or `gcd MIN MIN`)
- `lcm : Int -> Int -> Int` (non-negative; returns `0` if either arg is `0`)
- `pow : Int -> Int -> Int` (`(pow exp base)` -> `base^exp` for `exp >= 0` in $O(\log \text{exp})$ binary exponentiation; traps cleanly on negative `exp`)
- `parse : String -> Option Int` (wrapper over `str->int`)
- `to-string : Int -> String` (wrapper over `int->str`)

### 2.3 `gneiss.pair` (`stdlib/gneiss/pair.gneiss`)

Construct pairs with the canonical prelude constructor `Pair : a -> b -> Pair a b`.

- `first : Pair a b -> a`
- `second : Pair a b -> b`
- `swap : Pair a b -> Pair b a`
- `map-first : (a -> c) -> Pair a b -> Pair c b`
- `map-second : (b -> c) -> Pair a b -> Pair a c`
- `both : (a -> c) -> (b -> d) -> Pair a b -> Pair c d`

### 2.4 `gneiss.str` Extensions (`stdlib/gneiss/str.gneiss`)
Preserve all existing exports; add:
- `chars : String -> [Char]`
- `from-chars : [Char] -> String`
- `trim-start : String -> String`
- `trim-end : String -> String`
- `strip-prefix : String -> String -> Option String`
- `strip-suffix : String -> String -> Option String`
- `index-of : String -> String -> Option Int` (byte offset of first occurrence of `needle` in `haystack`)
- `contains? : String -> String -> Bool`
- `split : String -> String -> [String]` (empty separator returns per-char strings or single-element; non-empty splits on exact substring occurrences, e.g. `","` or `"\n\n"`)
- `split-char : Char -> String -> [String]`
- `split-once : String -> String -> Option (Pair String String)`
- `split-whitespace : String -> [String]` (splits on ASCII whitespace runs, omitting empty tokens)
- `replace : String -> String -> String -> String` (`replace from to s` — single-pass with `StrBuilder`)
- `parse-ints : String -> [Int]` (extracts all signed base-10 integers from arbitrary text, e.g. `"x=2, y=-18"` -> `[2 -18]`; ignores lone `-` not followed by a digit; skips out-of-range integers safely or returns all valid `i64`s)

### 2.5 `gneiss.vec` Extensions (`stdlib/gneiss/vec.gneiss`)
Preserve all existing exports; add:
- `sort-by : (a -> a -> ord.Ordering) -> [a] -> [a]` (stable $O(N \log N)$ bottom-up or top-down merge sort using index bounds + `VecBuilder`, never quadratic)
- `sort-ints : [Int] -> [Int]`
- `sort-strs : [String] -> [String]`
- `binary-search-by : (a -> ord.Ordering) -> [a] -> Option Int` ($O(\log N)$; comparator returns `Lt` when elem < target, `Eq` on match, `Gt` when elem > target)
- `find-index : (a -> Bool) -> [a] -> Option Int`
- `contains-by? : (a -> a -> Bool) -> a -> [a] -> Bool`
- `take : Int -> [a] -> [a]`
- `drop : Int -> [a] -> [a]`
- `take-while : (a -> Bool) -> [a] -> [a]`
- `drop-while : (a -> Bool) -> [a] -> [a]`
- `chunks : Int -> [a] -> [[a]]` (non-empty chunks of size `n > 0`; `n <= 0` returns `[]`)
- `windows : Int -> [a] -> [[a]]` (sliding windows of size `n > 0`; returns `[]` if `n <= 0` or `n > len`)
- `zip-with : (a -> b -> c) -> [a] -> [b] -> [c]`
- `enumerate : [a] -> [Pair Int a]`
- `count : (a -> Bool) -> [a] -> Int`
- `partition : (a -> Bool) -> [a] -> Pair [a] [a]`
- `min-by : (a -> a -> ord.Ordering) -> [a] -> Option a`
- `max-by : (a -> a -> ord.Ordering) -> [a] -> Option a`
- `sum : [Int] -> Int`
- `product : [Int] -> Int`
- `scan : (b -> a -> b) -> b -> [a] -> [b]` (returns intermediate accumulator values including initial `b`, length `len + 1`)
- `transpose : [[a]] -> [[a]]` (rectangular matrix transpose; handles empty cleanly)
- `unique-ints : [Int] -> [Int]` (preserves first-seen order in $O(N \log N)$ using `IntMap`)
- `unique-strs : [String] -> [String]` (preserves first-seen order in $O(N \log N)$ using `StrMap`)
- `set : Int -> a -> [a] -> [a]` (returns updated copy if in bounds; traps cleanly or matches `vec-get` bounds)
- `update : Int -> (a -> a) -> [a] -> [a]`

---

## 3. Containers & Algorithms (`stdlib-containers` slice)

### 3.1 Native-Backed Maps: `gneiss.int-map` & `gneiss.str-map`
Thin ergonomic modules over the native persistent AVL primitives (`IntMap v` / `StrMap v`):
- `empty`, `singleton`, `from-entries`, `entries`, `keys`, `values`, `len` ($O(1)$ via `int-map-len`/`str-map-len`), `is-empty?` ($O(1)$)
- `contains?`, `get`, `get-or`, `insert`, `remove`
- `update : Key -> (Option v -> Option v) -> Map v -> Map v`
- `insert-with : (v -> v -> v) -> Key -> v -> Map v -> Map v`
- `map-values : (v -> w) -> Map v -> Map w`
- `filter : (Key -> v -> Bool) -> Map v -> Map v`
- `fold : (b -> Key -> v -> b) -> b -> Map v -> b`
- `union-with : (v -> v -> v) -> Map v -> Map v -> Map v`

### 3.2 Native-Backed Sets: `gneiss.int-set` & `gneiss.str-set`
Opaque record wrappers (`IntSet` / `StrSet`, sealing internal state in a private `Contents` record) over `IntMap Unit` / `StrMap Unit`:
- `empty`, `singleton`, `from-vec`, `to-vec`, `len`, `is-empty?`
- `contains?`, `insert`, `remove`
- `union`, `intersection`, `difference`, `is-subset?`
- `fold`, `filter`

### 3.3 Generic FIFO Queue: `gneiss.queue` (`Queue a`)
Sealed wrapper (private `Contents` record) around an Okasaki two-list queue (`List a` front + `List a` reversed back + cached `size : Int`), amortized $O(1)$ along linear single-threaded consumption (persistent branching on a single retained pre-reversal queue repeats the $O(N)$ reversal per branch):
- `empty : Queue a`
- `singleton : a -> Queue a`
- `is-empty? : Queue a -> Bool`
- `len : Queue a -> Int` ($O(1)$)
- `push : a -> Queue a -> Queue a` ($O(1)$)
- `push-all : [a] -> Queue a -> Queue a`
- `pop : Queue a -> Option (Pair a (Queue a))` (amortized $O(1)$ for linear use)
- `peek : Queue a -> Option a`
- `from-vec : [a] -> Queue a`
- `to-vec : Queue a -> [a]`

### 3.4 Generic Ordered Map: `gneiss.map` (`Map k v`)
Sealed wrapper (private `Contents` record pairing comparator and tree) around a purely functional height-balanced AVL tree carrying its comparator `cmp : k -> k -> ord.Ordering` and cached `size : Int` (likewise `gneiss.heap.Heap`, `gneiss.vec.VecBuilder`, and `gneiss.str.StrBuilder` seal their internal invariants in private `Contents` types so external callers cannot forge inconsistent states):
- `empty : (k -> k -> ord.Ordering) -> Map k v`
- `singleton : (k -> k -> ord.Ordering) -> k -> v -> Map k v`
- `from-entries : (k -> k -> ord.Ordering) -> [Pair k v] -> Map k v`
- `len : Map k v -> Int` ($O(1)$)
- `is-empty? : Map k v -> Bool`
- `contains? : k -> Map k v -> Bool` ($O(\log N)$)
- `get : k -> Map k v -> Option v` ($O(\log N)$)
- `get-or : v -> k -> Map k v -> v`
- `insert : k -> v -> Map k v -> Map k v` ($O(\log N)$)
- `remove : k -> Map k v -> Map k v` ($O(\log N)$)
- `update : k -> (Option v -> Option v) -> Map k v -> Map k v`
- `insert-with : (v -> v -> v) -> k -> v -> Map k v -> Map k v`
- `entries : Map k v -> [Pair k v]` (sorted ascending in $O(N)$)
- `keys : Map k v -> [k]`
- `values : Map k v -> [v]`
- `min-entry : Map k v -> Option (Pair k v)` ($O(\log N)$)
- `max-entry : Map k v -> Option (Pair k v)` ($O(\log N)$)
- `map-values : (v -> w) -> Map k v -> Map k w`
- `filter : (k -> v -> Bool) -> Map k v -> Map k v`
- `fold : (b -> k -> v -> b) -> b -> Map k v -> b`
- `union-with : (v -> v -> v) -> Map k v -> Map k v -> Map k v`

### 3.5 Generic Ordered Set: `gneiss.set` (`Set a`)
Opaque wrapper over `gneiss.map.Map a Unit`:
- `empty : (a -> a -> ord.Ordering) -> Set a`
- `singleton : (a -> a -> ord.Ordering) -> a -> Set a`
- `from-vec : (a -> a -> ord.Ordering) -> [a] -> Set a`
- `to-vec : Set a -> [a]` (sorted ascending)
- `len : Set a -> Int` ($O(1)$)
- `is-empty? : Set a -> Bool`
- `contains? : a -> Set a -> Bool`
- `insert : a -> Set a -> Set a`
- `remove : a -> Set a -> Set a`
- `min : Set a -> Option a`
- `max : Set a -> Option a`
- `union : Set a -> Set a -> Set a`
- `intersection : Set a -> Set a -> Set a`
- `difference : Set a -> Set a -> Set a`
- `is-subset? : Set a -> Set a -> Bool`
- `fold : (b -> a -> b) -> b -> Set a -> b`
- `filter : (a -> Bool) -> Set a -> Set a`

### 3.6 Generic Priority Queue / Min-Heap: `gneiss.heap` (`Heap a`)
Purely functional leftist or pairing min-heap carrying `cmp : a -> a -> ord.Ordering` and cached `size : Int`:
- `empty : (a -> a -> ord.Ordering) -> Heap a`
- `singleton : (a -> a -> ord.Ordering) -> a -> Heap a`
- `from-vec : (a -> a -> ord.Ordering) -> [a] -> Heap a`
- `is-empty? : Heap a -> Bool`
- `len : Heap a -> Int` ($O(1)$)
- `peek : Heap a -> Option a` ($O(1)$)
- `push : a -> Heap a -> Heap a` ($O(\log N)$ or $O(1)$ amortized)
- `pop : Heap a -> Option (Pair a (Heap a))` ($O(\log N)$)
- `merge : Heap a -> Heap a -> Heap a` ($O(\log N)$)
- `to-sorted-vec : Heap a -> [a]` ($O(N \log N)$)

---

## 4. Acceptance & Scale Criteria

- **All new/modified `stdlib/gneiss/*.gneiss` files** pass `gneiss.fmt-cli --check`, `s3_p4_stdlib_*` differential compiler tests, and `stage3_resolve` library entry tests.
- **Core tests (`tests/stdlib_core.rs`):** unit & edge-case coverage for `ord`, `int` (including negative `mod-euclid`/`div-euclid`, `gcd`/`lcm` with 0 & negatives, `pow`), `pair`, `str` (`split`, `split-whitespace`, `split-once`, `replace`, `parse-ints` on messy AoC lines), and `vec` (stability & scale of `sort-by` on 2,000+ elements, `binary-search-by`, `windows`/`chunks`, `transpose`, `scan`, `unique-ints`).
- **Container tests (`tests/stdlib_containers.rs`):** unit, invariant, and scale tests for `int-map`, `str-map`, `int-set`, `str-set`, `queue` (5,000 push/pop FIFO), `map`/`set` (1,000+ inserts/deletes with custom record keys verifying sorted order & balance), `heap` (2,000 elements heap-sort + Dijkstra shortest-path end-to-end test on a weighted graph using custom record keys with `gneiss.map` + `gneiss.heap`!).
- Every single test MUST complete well under the 2s debug / 0.25s release budget.


## 5. Primitive Mirrors and Ambient Prelude

The frozen seed and self-hosted `gneiss.*` modules retain the complete primitive
prelude. This preserves seed compilation and byte-identical bootstrap artifacts.
Other self-hosted modules receive the same curated prelude through both compiler
CLI and service resolution. It contains arithmetic, comparisons, conversions,
I/O, `panic`, `None`/`Some`/`Err`/`Ok`/`Pair`, and the existing seven prelude
macros (`cond`, `when`, `unless`, `let-ok`, `let-some`, `and*`, `or*`).
Collection defaults `len`, `get`, `get-opt`, `push`, `map`, `filter`, `filter-map`,
`any?`, `all?`, `find`, and `fold` directly name the corresponding vector Core
primitives. They require no implicit module imports or wrapper definitions.

Specialized raw `int-map-*`, `str-map-*`, `bytes-*`, `bit-*`, `vec-*`, and raw
string scanning/concatenation/conversion primitives are absent from user ambient
scope. Import their public stdlib modules instead. Explicit imports and local
bindings retain normal shadowing rules; no Core primitive ABI changes.

New public mirrors (all curried, with the collection last):

- `str.len : String -> Int` aliases `byte-len`; `char-len : String -> Int` counts
  Unicode scalar values with an allocation-free UTF-8 byte scan. `concat`,
  `concat-all`, `eq?`, `lt?`, `to-lower`, `to-upper`, and
  `index-of-byte-from : Int -> Int -> String -> Option Int` complete the mirrors.
  Case conversion changes ASCII letters only and preserves other scalars.
  Offset search takes byte then starting byte offset; invalid byte/start returns
  `None`. Case conversion copies disjoint chunks into a builder, never suffixes.
- `vec.push : a -> [a] -> [a]` and
  `vec.from-fn : Int -> (Int -> a) -> [a]` mirror the native primitives.
  Repeated `push` copies vectors; use `VecBuilder` when accumulating many items.
- `bytes.singleton`, `concat`, `concat-all`,
  `index-of-byte-from : Int -> Int -> Bytes -> Option Int`, and
  `index-of-from : Bytes -> Int -> Bytes -> Option Int` mirror native primitives,
  including their validation and trap behavior.
- `char.to-int`, `from-int`, `to-string`, `eq?`, `lt?`, `to-lower`, and `to-upper`
  provide scalar operations; case conversion is ASCII-only. Lexer-specific
  identifier predicates belong privately to `gneiss.reader`.
- `int.band`, `bor`, `bxor`, `bnot`, `shl`, `shr`, and `ushr` directly wrap `bit-*`
  primitives, retaining their operand order and checked shift-count behavior.

`vec` retains `fold`, `fold-indexed`, `traverse-result`, and `traverse-option`.
`FoldStep`, `fold-until`, `fold-result`, `fold-windows`, `fold-rev-indexed`, and
`str.fold-bytes-until` are removed. Set subset checks use native short-circuit
`vec.all?` after their length guard. Existing windows, scan, fold-indexed, byte
scan, and traversal tests own the remaining collection behaviors.

## 6. `gneiss.parse`

An Angstrom-inspired parser library implemented in self-hosted Gneiss with no
VM additions. It depends on `gneiss.char`, `gneiss.list`, `gneiss.str`, and `gneiss.vec`; its
exported `let-parse` macro requires the existing post-seed macro engine, just as
`gneiss.macros` does. The module is excluded from Stage 0 AST/resolver/compiler
differentials (including the frozen-reader inventory) and included in formatter and self-hosted execution coverage.

`Parser a` threads the immutable input and a byte cursor. `parse-string` requires
end-of-input; `parse-prefix` returns `Pair value remainder`. Scans advance indices
without repeatedly copying input suffixes. Character parsers consume Unicode
scalars, byte parsers consume individual UTF-8 bytes; callers must keep the cursor
at a scalar boundary when switching back to character parsers or string slices.

Public combinators: `pure`, `fail`, `map`, `map2`, `and-then`, `apply`, `keep`,
`skip`, `keep-left`, `keep-right`, `both`, `alt`, `choice`, `option`, `optional`,
`many`, `many1`, `count`, `sep-by`, `sep-by1`, `many-till`, `between`, `skip-many`,
`commit`, `label`, and `lazy`. `keep`/`skip` support data-last `~>` applicative
pipelines. `lazy` defers recursive grammar construction until parsing.
`let-parse [pattern parser ...] body ...` sequences parsers hygienically; both
qualified and selective imports preserve definition-site helper resolution.

Input parsers: `end-of-input`, `at-end?`, `peek-byte`, `peek-char`, `any-byte`,
`any-char`, `satisfy`, `satisfy-byte`, `char`, `not-char`, `string`, `take`,
`take-while`, `take-while1`, `take-till`, `skip-while`, `spaces`, `spaces1`,
`hspace`, `newline`, `uint`, `int`, and `lexeme`. `take` counts scalars;
whitespace follows `char.is-whitespace?`; `newline` accepts LF or CRLF.
Integers accept decimal i64 values; `int` permits either sign and overflow is a
parse error. A sign without digits can backtrack normally.

Alternatives retry from their original cursor regardless of consumption unless
an executed `commit` prevents backtracking. `choice` selects the furthest failure
(first on ties); a committed failure takes priority. `label` stores contexts
outermost first. Repetition uses builders and detects zero-progress success;
`many`/`skip-many` stop, and `many-till` reports a parse error when its item cannot
advance and the terminator does not match.

`ParseError` exposes byte `offset`, 1-based `line` and Unicode scalar `col`,
outer-to-inner `context`, and `message`. Positions are calculated only after
failure, treating LF and CRLF as line endings. `format-error` renders
`line L, col C: MESSAGE` with ` (in outer > inner)` when labels are present.
`tests/stdlib_parse.rs` owns combinator behavior, exact error fields, backtracking,
commit, recursive grammar, macro hygiene, a realistic token grammar, and scale.
