# Gneiss stdlib cookbook

Each recipe has a runnable module in [`examples/cookbook/`](../examples/cookbook/).
From the repository root, run:

```sh
cargo run -- run examples/cookbook/prelude_pipelines.gneiss
cargo run -- run examples/cookbook/text_and_bytes.gneiss
cargo run -- run examples/cookbook/containers.gneiss
cargo run -- run examples/cookbook/parsing.gneiss
cargo run -- run examples/cookbook/flows.gneiss
```

These commands use the self-hosted frontend, including imported parser macros.
The examples print deterministic results and return exit code zero.
`cargo test --test cookbook -- --nocapture` compiles all recipes together once,
runs each `main` with empty arguments, checks exact output, and checks that stdlib
examples appear in `LiveSession::describe_symbol`. The formatter and bootstrap
suites separately own canonical formatting and Stage 0 parity.

## 1. The user prelude and collection pipelines

[Run the complete pipeline recipe](../examples/cookbook/prelude_pipelines.gneiss).

User modules receive arithmetic, comparisons, conversions, I/O, `Option`,
`Result`, `Pair`, and control macros automatically. The collection names in the
following table operate on **vectors**. Import specialized modules explicitly:

```gneiss
(module cookbook.prelude_pipelines)
(import gneiss.int as int)
```

| Operation | Example | Result |
| --- | --- | --- |
| Count | `(len [10 20])` | `2` |
| Index, trapping outside bounds | `(get 1 [10 20])` | `20` |
| Safe index | `(get-opt 9 [10 20])` | `None` |
| Append one element | `(push 30 [10 20])` | `[10 20 30]` |
| Transform | `(map int->str [1 2])` | `["1" "2"]` |
| Select | `(filter int.odd? [1 2 3])` | `[1 3]` |
| Transform and discard absent results | `(filter-map int.parse ["1" "bad" "2"])` | `[1 2]` |
| Accumulate, accumulator first | `(fold + 0 [1 2 3])` | `6` |
| Any match, short-circuiting | `(any? int.even? [1 2 3])` | `true` |
| All match, short-circuiting | `(all? int.odd? [1 3])` | `true` |
| First matching element | `(find int.even? [1 2 3])` | `(Some 2)` |

Gneiss functions are curried and usually take the data last. `~>` inserts the
previous result as the last argument of each step:

```gneiss
(~> ["1" "bad" "2" "3"]
  (filter-map int.parse)
  (filter int.odd?)
  (map (fn [n] (* n 10)))
  (fold + 0))
; => 40
```

Use `cond` for ordered branches and `let-some` / `let-ok` to stop a sequence at
its first absent value or error. The body determines the final result, so wrap
successful values explicitly:

```gneiss
(cond [(all? int.odd? [1 3 5]) "all odd"] [:else "mixed"])
; => "all odd"

(let-some [x (int.parse "4") y (int.parse "5")]
  (Some (+ x y)))
; => (Some 9)

(let-ok [x (Ok 6) y (Ok 7)]
  (Ok (+ x y)))
; => (Ok 13)
```

`let-some` returns `None` immediately on absence; `let-ok` returns the original
`Err`. Later bindings and the body are then skipped. Both support destructuring.

A single `push` copies a vector. For accumulation in loops, use
`gneiss.vec.VecBuilder`, `builder-push`, and `builder-finish`, or a fold into a
persistent container. Avoid repeatedly appending to a growing vector or slicing
away its front.

## 2. Text, Unicode scalars, and binary frames

[Run the complete text and bytes recipe](../examples/cookbook/text_and_bytes.gneiss).
Import `gneiss.str as str`, `gneiss.char as char`, and `gneiss.bytes as bytes`.

| Expression | Result | Unit |
| --- | --- | --- |
| `(str.len "éλ😀")` | `8` | UTF-8 bytes |
| `(str.byte-len "éλ😀")` | `8` | UTF-8 bytes, alias of `len` |
| `(str.char-len "éλ😀")` | `3` | Unicode scalars |
| `(str.chars "éλ😀")` | `[#\é #\λ #\😀]` | Scalar vector |
| `(char.to-int #\λ)` | `955` | Scalar value |
| `(str.index-of "λ" "éλ😀")` | `(Some 2)` | Byte offset |

A scalar is not necessarily a displayed character: combining marks count
separately. `str.slice-bytes` requires scalar boundaries. Use `str.chars` and
`str.from-chars` when manipulating scalars; use `Bytes` for arbitrary binary data.
`bytes.to-str` returns `Result String String` and rejects malformed UTF-8.

### Split, replace, and normalize ASCII case

```gneiss
(str.split "," "a,b,c")
; => ["a" "b" "c"]
(str.split-once ":" "key:value:rest")
; => (Some (Pair "key" "value:rest"))
(str.split-whitespace " a  b\n")
; => ["a" "b"]
(~> " A,É,B " str.trim str.to-lower (str.replace "," ":"))
; => "a:É:b"
```

`str.to-lower`, `str.to-upper`, and their character counterparts convert ASCII
letters only. They preserve other scalars; they do not implement full Unicode
case folding. Splitting uses literal nonoverlapping separators and preserves
empty fields. An empty separator returns `[text]`; an empty replacement pattern
leaves text unchanged. Whitespace splitting and trimming recognize space, tab,
LF, and CR.

### Build text and binary output in chunks

```gneiss
(~> str.builder-empty
  (str.builder-push "hello")
  (str.builder-push-char #\space)
  (str.builder-push "λ")
  str.builder-finish)
; => "hello λ"
```

`StrBuilder` and `BytesBuilder` keep chunk accumulation efficient. Finish once at
the boundary. Here a frame has a two-byte kind, a four-byte payload length, and
the payload:

```gneiss
(let [payload (bytes.from-str "Hi")
      frame (~> bytes.builder-empty
              (bytes.builder-push (bytes.from-u16-be 7))
              (bytes.builder-push (bytes.from-u32-be (bytes.len payload)))
              (bytes.builder-push payload)
              bytes.builder-finish)]
  (Pair (bytes.u16-be 0 frame) (bytes.u32-be 2 frame)))
; => (Pair (Some 7) (Some 2))
```

`bytes.u16-be` / `u32-be` take the byte offset first and return `None` for a short
header. Validate the declared payload length before slicing untrusted frames.
The corresponding `from-u16-be` / `from-u32-be` encode low bits; they do not check
that a number fits a protocol's range. Little-endian variants end in `-le`.

```gneiss
(bytes.hex-encode (bytes.from-str "Hi"))
; => "4869"
(bytes.base64-encode (bytes.from-str "Hi"))
; => "SGk="
(let-ok [hex (bytes.hex-decode "4869")
         decoded (bytes.base64-decode (bytes.base64-encode hex))
         text (bytes.to-str decoded)]
  (Ok text))
; => (Ok "Hi")
```

Decoders return descriptive errors rather than trapping on malformed encodings.
The complete recipe prints the frame as `0007000000024869`.

## 3. Containers and ordering

[Run the complete container recipe](../examples/cookbook/containers.gneiss).

| Need | Module | Construction |
| --- | --- | --- |
| Integer keys | `gneiss.int-map` | `im.empty`, `(im.singleton 7 42)` |
| String keys | `gneiss.str-map` | `sm.empty`, `(sm.singleton "red" 1)` |
| Arbitrary ordered keys | `gneiss.map` | `(ordered.empty comparator)` |
| Ordered distinct values | `gneiss.set` | `(set.from-vec comparator values)` |
| Specialized integer/string sets | `gneiss.int-set`, `gneiss.str-set` | `empty`, `from-vec` |
| FIFO worklist | `gneiss.queue` | `queue.empty`, `(queue.from-vec values)` |
| Priority scheduling | `gneiss.heap` | `(heap.from-vec comparator values)` |
| Comparators and tie breakers | `gneiss.ord` | `compare-int`, `by`, `then`, `reverse` |

Maps, sets, queues, and heaps are persistent: updates return a new value. Map and
set lookup/update are O(log N); their cached `len` is O(1). Native integer/string
maps avoid writing a comparator. Count occurrences with one map update per word:

```gneiss
(fold (fn [table word] (sm.insert-with + word 1 table))
  sm.empty ["red" "blue" "red"])
; sm.get-or 0 "red" on the result => 2
```

`insert-with` calls its combining function with **incoming value first, existing
value second**. `union-with` combines first-map then second-map values. `get`
returns an option; `get-or` takes default, key, then map. Map folds receive
accumulator, key, then value, in ascending key order.

### Custom record keys and stable tie breaking

```gneiss
(define-record Job [priority : Int] [name : String])
(define job-order
  (ord.then
    (ord.by job-priority ord.compare-int)
    (ord.by job-name ord.compare-str)))
```

`ord.by` projects a key before comparison; `ord.then` uses its second comparator
only on ties. With jobs `(Job 2 "write")`, `(Job 1 "read")`, and `(Job 1 "plan")`,
an ordered map yields values `plan,read,write`. A heap built with `job-order`
pops `plan` first. Use `(ord.reverse job-order)` for a max-heap. Comparator
equality defines key identity in maps and sets, so include every field that must
distinguish keys. Use consistent comparators when merging containers.

```gneiss
(match (heap.pop (heap.from-vec job-order [(Job 2 "write") (Job 1 "plan")]))
  [(Some (Pair job rest)) (job-name job)]
  [None "empty heap"])
; => "plan"

(set.to-vec (set.from-vec ord.compare-str ["red" "blue" "red"]))
; => ["blue" "red"]

(match (queue.pop (~> queue.empty (queue.push "first") (queue.push "second")))
  [(Some (Pair item rest)) item]
  [None "empty queue"])
; => "first"
```

Set difference and subset tests also put the collection last:
`(set.difference excluded members)` removes excluded values, and
`(set.is-subset? superset candidate)` tests the candidate.

Heap `pop` is O(log N). Queue push/pop are amortized O(1) when consuming each
returned queue in sequence; repeatedly branching from a retained queue can
repeat its front-list reversal. Keep the returned remainder as your next worklist.

## 4. Parser combinators

[Run the complete parsing recipe](../examples/cookbook/parsing.gneiss).
Import `gneiss.parse as p`. Parsers are values, and `parse-string` requires all
input to be consumed. Use `parse-prefix` to obtain a `Pair` of value and remainder.

### Elm-style pipelines and sequential bindings

Start with a constructor or curried function, keep its arguments, and skip
punctuation:

```gneiss
(define coordinate
  (~> (p.pure Pair)
    (p.keep p.int)
    (p.skip (p.char #\,))
    (p.keep p.int)))
(p.parse-string coordinate "4,-2")
; => (Ok (Pair 4 -2))
```

`keep` takes the next argument parser first and the accumulated function parser
last. `skip` preserves the accumulated value. For dependent steps or readable
names, use the hygienic `p.let-parse` macro:

```gneiss
(p.parse-string
  (p.let-parse [x p.int _ (p.char #\,) y p.int]
    (+ x y))
  "4,-2")
; => (Ok 2)
```

The body is a plain value, automatically wrapped with `pure`. A failed binding
stops the sequence. `p.lexeme` consumes trailing whitespace; `p.sep-by` and
`p.many` collect repeated values using builders.

### Backtracking and commit

Consumption alone does not commit an alternative. On an uncommitted failure,
`alt` retries its second parser from the original cursor:

```gneiss
(define branch (p.keep-right (p.string "ab") (p.string "c")))
(p.parse-string (p.alt branch (p.string "abd")) "abd")
; => (Ok "abd")
```

After a distinguishing prefix, insert `commit` to keep an error in that branch:

```gneiss
(define committed
  (p.keep-right (p.string "ab")
    (p.keep-right p.commit (p.string "c"))))
(p.parse-string (p.alt committed (p.string "abd")) "abd")
; => Err, formatted as: line 1, col 3: expected "c"
```

Place `commit` only after you know which production applies. `choice` reports the
furthest failure, choosing the first on ties; committed failures take priority.

### Recursive grammars and located errors

`lazy` takes a function from Unit to a parser. Delay recursive references until
input is being parsed, rather than eagerly constructing an infinite grammar:

```gneiss
(define (expression unit)
  (p.alt p.int
    (p.between (p.char #\() (p.char #\))
      (p.let-parse [left (p.lazy expression)
                    _ (p.char #\+)
                    right (p.lazy expression)]
        (+ left right)))))
(p.parse-string (p.lazy expression) "(1+(2+3))")
; => (Ok 6)
```

Character parsers consume Unicode scalars; byte parsers consume UTF-8 bytes.
Keep the cursor at a scalar boundary when switching from bytes to characters.
Repetition must make progress to collect additional values.

```gneiss
(match (p.parse-string
         (p.label "count" (p.keep-right (p.string "é\n") p.uint))
         "é\nx")
  [(Ok n) (int->str n)]
  [(Err e) (p.format-error e)])
; => "line 2, col 1: expected at least one matching character (in count)"
```

`ParseError` exposes `parse-error-offset` in bytes, `parse-error-line` and
`parse-error-col` as 1-based positions, `parse-error-context`, and
`parse-error-message`. Columns count scalars; LF and CRLF start a new line.
Locations are computed on failure. Nested labels render outermost first, for
example ` (in request > count)`.

## 5. Passing input and output as capabilities

[Run the flow recipe](../examples/cookbook/flows.gneiss). It reads a mock
input and writes `hello λ` to the real standard output. To use a real pipe
instead, save this program as `relay.gneiss`:

```gneiss
(module relay)
(import gneiss.flow as flow)

(decl main : [String] -> Int)
(define (main args)
  (with-env
    (fn [env]
      (match (flow.copy (env-stdout env) (env-stdin env))
        [(Ok ()) 0]
        [(Err _) 1]))))
```

```sh
printf 'hello λ\n' | cargo run --quiet -- run relay.gneiss
```

`with-env` belongs at the edge of the program. Pass a `Source` to a parser
or a `Sink` to a reporter. For instance, `(flow.write-line (env-stdout env))`
is a function that accepts a string. A caller can pass that function to a
reporter without giving it the ability to close the sink. For a test, use
`(mock-sink ())` and inspect its bytes with `mock-contents`.

Choose the read operation by how the sender marks the end:

- **Known frame size:** `(flow.read-exact 4 input)` consumes only the four
  header bytes. A short frame returns `Err "unexpected EOF"`.
- **Finite text:** `(flow.read-text 65536 input)` accepts at most 64 KiB.
  At the limit it waits for EOF or one extra byte, consuming that byte on
  overflow. Use `read-all` for binary input with the same limit semantics.
- **Streaming:** `copy` and `fold-chunks` work incrementally. A chunk can end
  inside a UTF-8 scalar or line. `copy` passes bytes through unchanged.

The caller owns closing. Errors stop the operation but cannot undo bytes
already read or written. These stream capabilities run on the VM and native
backend; the JavaScript backend does not yet support them.

### Timing a read without a wall clock

`gneiss.clock` works in monotonic milliseconds. For a repeatable test, import
it as `clock` and supply a virtual clock:

```gneiss
(let [clk (mock-clock 100)]
  (clock.measure clk (fn [_] (clock.sleep-until 125 clk) "done")))
; => (Pair "done" 25)
```

Use `(env-clock env)` instead for elapsed time in a running application.
Deadlines are local to the clock that produced them.

### Giving a reader one directory

Run this program from a directory containing `config/title.txt`. The file
size limit is a byte count, even when reading text.

```gneiss
(module title)
(import gneiss.fs as fs)
(import gneiss.flow as flow)

(decl print-title : Fs -> Sink -> Result String Unit)
(define (print-title config output)
  (match (fs.read-text config 4096 "title.txt")
    [(Err message) (Err message)]
    [(Ok text) (flow.write-text output text)]))

(decl main : [String] -> Int)
(define (main args)
  (with-env
    (fn [env]
      (match (fs.subdir (env-fs env) "config")
        [(Err _) 1]
        [(Ok config)
          (match (print-title config (env-stdout env))
            [(Ok ()) 0]
            [(Err _) 1])]))))
```

The directory handle restricts operations made through it. Passing it to
`print-title` does not sandbox arbitrary Gneiss code: `with-env` and legacy
file primitives are still available to ordinary process code. To delegate
just one read, pass the partially applied function or the contents instead.

### Sending a request over a connected stream

TCP separates the numeric destination from the HTTP `Host` header.
`net.connect` takes a connect timeout in milliseconds; `http.read-response`
takes a limit on the entire wire response. The latter is **not** a timeout.

```gneiss
(module fetch)
(import gneiss.net as net)
(import gneiss.http as http)

(decl fetch : Net -> Result String http.Response)
(define (fetch network)
  (match (net.connect network 2000 "127.0.0.1:8080")
    [(Err message) (Err message)]
    [(Ok conn)
      (let [reply (match (http.write-get (net.connection-sink conn) "localhost:8080" "/")
                     [(Err message) (Err message)]
                     [(Ok ()) (http.read-response 65536 (net.connection-source conn))])
            closed (net.close conn)]
        (match (Pair reply closed)
          [(Pair (Err message) _) (Err message)]
          [(Pair _ (Err message)) (Err message)]
          [(Pair (Ok response) (Ok ())) (Ok response)]))]))
```

Call `fetch` with `(env-net env)` inside `with-env`. This small HTTP/1.0
client expects a server that closes the connection after one response.
It returns the status and binary body, including for error statuses.
It does not negotiate TLS or decode chunked transfers.
