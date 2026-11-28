# Gneiss language and bootstrap design

Gneiss is a Scheme-shaped, eagerly evaluated language with inferred static types, curried functions, and a live development environment. Ordinary source files remain authoritative. The runtime should let a person or an agent inspect a running program, repair a proposed change, and install a coherent update without silently changing the types of existing values.

This is an initial design, not an implemented specification or a soundness proof. The concrete Stage 0 specification—exact grammar, primitive semantics, explicitly typed Core IR schema, and live-state acceptance scenarios—lives in [core-contract.md](core-contract.md).

The near-term goal is a small Rust seed that can run enough Gneiss to move language implementation and development tooling into Gneiss early. Native-code performance, concurrency, type classes, and typed macros remain longer-term goals; they should have clear extension boundaries without becoming prerequisites for bootstrapping.

## Design influences

[Hackett](https://github.com/lexi-lambda/hackett) demonstrates a Haskell-like language with S-expressions, curried functions, exhaustive patterns, and type-aware macros. Gneiss chooses eager evaluation and begins with a smaller type system. Its eventual macro design must accommodate cooperation between expansion and checking rather than assume that expansion can always finish before checking begins.

[Unison](https://www.unison-lang.org/docs/the-big-idea/) separates names from immutable, hash-identified definitions. Its [update workflow](https://www.unison-lang.org/docs/usage-topics/workflow-how-tos/update-code/) helps repair dependents of changed definitions. Gneiss can borrow immutable revisions and dependency indexing while retaining source files and Git as the normal authoring and history interfaces.

[Autolith](https://github.com/lambda-symbolics/autolith/blob/master/README.org) places an agent in a live Common Lisp image with introspection, self-modification, checkpointing, and recovery. The relevant aspiration is an environment whose own tools are programmable and inspectable. Gneiss should eventually support such a harness, but the first demonstration should be a local development tool changing its own behavior safely, without needing an LLM integration.

These references motivate different parts of the design; none determines Gneiss's runtime semantics.

## Agreed language direction

| Area | Direction |
| --- | --- |
| Evaluation | Eager, left to right, initially single-threaded |
| Functions | Curried semantics; multiple arguments are successive application |
| APIs | Data-last, with pipelines applying ordinary function values |
| Bindings | Sequential `let` (shadowing and per-binding polymorphism); local `define` groups are mutually recursive |
| Bodies | Local definitions first, followed by expressions; last expression supplies the result |
| Naming | Uppercase identifiers for type/value constructors; lowercase for bindings and type variables |
| Types | HM-style inference, separate `decl` and unified `[name : Type]` inline annotations |
| Data | Algebraic types via `define-type` and nominal records via `define-record`; `Vec` (`[a]`) as the default collection |
| Patterns | Bare nullary and applied constructors, literals, bindings, wildcard, irrefutable `let` destructuring; exhaustive `match` and `define-fn` |
| Collections | Traversal through stdlib operations; no built-in head/tail vector pattern required |
| Modules | One file per module, acyclic imports, explicit exports |
| Development | Incomplete candidate edits allowed; only checked, coherent revisions installed |
| Production | Live updates disabled by default; explicit activation does not bypass checking |
| Implementation | Rust seed, with early migration of language tooling into Gneiss |

Details marked proposed require review before they become compatibility commitments; settled Stage 0 commitments are pinned in [core-contract.md](core-contract.md).

## Surface syntax

### Functions and annotations

```scheme
(module basic)
(export map)

(decl map : (a -> b) -> [a] -> [b])
(define (map fn items)
  (define (go [acc : Vec b] [xs : Vec a])
    (if (vec-empty? xs)
      acc
      (let [hd  (vec-head xs)
            rst (vec-rest xs)]
        (go (vec-push (fn hd) acc) rst))))
  (go [] items))
```

This illustrates intended syntax, not a commitment to implementing vector map through repeated push/rest. The standard library should select an efficient traversal and builder for the chosen representation.

`(f a b)` means `((f a) b)`. Evaluation first obtains `f`, then `a`, then applies `f` to `a`, then evaluates `b`, then applies the intermediate result. Intermediate application order matters once effects exist. A multi-parameter definition lowers to nested single-argument functions; fully applied calls may be optimized only while preserving observable behavior (and without breaking cross-definition live-update contracts).

Inline annotations use a single unified `[name : Type]` form across `define`, `let`, `fn`, and function parameters, where everything after `:` up to `]` is a single type expression:

```scheme
(let [[typed-fn : Int -> Int] (fn [x] (+ x 1))]
  (typed-fn 10))

(define [typed-fn : Int -> Int]
  (fn [x] (+ x 1)))
```

Binding annotations describe the whole value. Parameter annotations constrain individual arguments. A separate `decl` describes the complete function type; no trailing return annotation is needed. Expression ascription uses `(: expr Type)`.

Type variables introduced by a `decl` or a binding annotation are scoped over its definition (including local annotations) and are treated as rigid (skolem) variables checked with their universal meaning rather than silently unified to a less-general type. Free type variables in a local binding annotation that are not already bound in an enclosing scope are implicitly universally quantified for that binding.

`[a]` is type shorthand for `Vec a`. In type expressions, juxtaposition (`Result Error a`) is left-associative and binds tighter than right-associative infix `->`. Ordinary expression application remains parenthesized.

### Bindings and initialization

`let` is sequential (`let*`-style): its binding vector alternates binding patterns and initializer expressions, evaluated left to right. Each binding enters scope for subsequent initializers and the body, allowing shadowing and independent let-polymorphism per binding. A binding position accepts a lowercase identifier, wildcard `_`, an annotated binding `[name : Type]`, or an irrefutable single-constructor destructuring pattern `(Span start end)`. An odd number of forms is a syntax error with the unmatched binding's source location.

Local `define` and `define-fn` forms precede body expressions and form a mutually recursive binding group (as do top-level definitions in a module). Each body has at least one expression.

Recursive inference uses strongly connected component (SCC) dependency groups. Within a genuinely recursive SCC, uses are monomorphic; generalization follows checking the group. Acyclic dependencies are ordered topologically and retain full polymorphism. Polymorphic recursion is not part of the seed.

For eager initialization in recursive groups, the seed statically restricts dependency cycles to syntactic functions (`define` function heads, `define-fn`, or `define` whose RHS is a `fn`). Non-function bindings in a group may reference earlier or acyclic bindings, but participating in a value cycle is a static compile error rather than a runtime uninitialized-read trap.

```scheme
(define (is-even n)
  (define (even? k) (if (int= k 0) true (odd? (- k 1))))
  (define (odd? k)  (if (int= k 0) false (even? (- k 1))))
  (even? n))
```

General user-visible mutable references and their value-restriction rules are deferred; the eventual design must not apply unrestricted HM generalization to mutable storage.

### Data and patterns

Uppercase identifiers denote type constructors and data constructors; lowercase identifiers denote value bindings and type variables. Nullary constructors are ordinary values written bare in both expressions and patterns (`None : Option a`), avoiding any special 0-argument application rule or typo-as-wildcard hazard.

```scheme
(define-type (Option a)
  None
  (Some a))

(define-fn unwrap-or
  [(fallback None) fallback]
  [(_ (Some value)) value])

(match result
  [None fallback]
  [(Some value) (use value)])
```

Multi-clause patterned functions use `define-fn` so they never collide syntactically with value definitions initialized by a vector literal (`(define v [(f x) y])`). Each clause groups an argument-pattern sequence and body expressions. Clauses have equal arity, are checked together, and are tried in source order. Selection occurs after the declared arguments have been supplied; partial application retains arguments without executing a clause body. Wildcards bind nothing. Lowercase bare identifiers bind values; uppercase bare identifiers and parenthesized uppercase forms resolve constructors.

Exhaustiveness is required, including for `define-fn` and single-constructor destructuring in `let`. Literal domains such as integers normally need a catchall. Unreachable clauses are diagnosed.

Nominal records (`define-record`) are supported as pure front-end sugar over a single-constructor ADT plus generated data-last field accessors and functional updaters (e.g., `span-start`, `span-with-start`), requiring zero additions to the Core IR, verifier, or VM. Guards, or-patterns, structural/row-polymorphic records, built-in n-ary tuples, and pattern synonyms are deferred rather than silently assigned semantics.

Linked lists can be ordinary user-defined recursive ADTs. Vectors do not need `::` syntax. Exact-length vector patterns may be added later without making structural recursion the default traversal interface.

### Pipelines and vectors

```scheme
(~> items
    (map transform)
    (filter keep?)
    (fold combine initial))
```

Each stage evaluates to a function and receives the preceding value. Exact evaluation order: evaluate the initial expression once; for each stage, evaluate the stage expression and then apply it. Lowering must bind intermediate values sequentially so eager stage effects stay strictly left-to-right.

`[]` is an empty vector expression; `[e1 e2]` evaluates its elements left to right. In syntax positions, bracketed forms represent parameter lists, binding vectors, annotations (`[x : T]`), or match/function clauses. The reader preserves delimiter kind; enclosing forms interpret their contents before runtime collection typing applies.

For the seed, vectors are immutable contiguous sequences with O(1) length and indexing plus builder/fold primitives that avoid quadratic construction. A persistent vector or slice-view representation can be swapped in behind the same stdlib interface after benchmarking. Slices may retain a backing allocation; storage inspection should eventually make this visible.

## Rust seed and early Gneiss implementation

### Ownership boundary

| Component | Initial owner | Intended owner |
| --- | --- | --- |
| Source reader and surface lowering | Minimal Rust seed | Gneiss |
| HM inference and exhaustiveness diagnostics | Minimal Rust seed | Gneiss |
| Core compilation and optimization | Minimal Rust evaluator/compiler | Gneiss |
| Stdlib collections and language utilities | Primitives plus Gneiss | Mostly Gneiss |
| REPL, inspection UI, repair workflow | Thin Rust launcher | Gneiss |
| Heap, GC, execution, tail calls, host interfaces | Rust | Rust initially |
| Explicitly-typed Core verification and atomic publication | Rust | Small trusted Rust boundary |
| Update planning and revision indexing policy | Simple implementation | Gneiss over narrow runtime operations |

The Rust front end is deliberately temporary. It implements only the subset needed to write the next front end. Do not first implement a complete language, macro system, effect system, or optimizer in Rust and then port it.

The seed VM is a small stack-based bytecode loop with explicit operand and call-frame stacks so tail calls reuse frames without growing the Rust host stack. Heap objects (closures, ADT values, vectors, strings, maps) live in a non-moving slab/arena referenced by typed handle indices (`GcId(u32)`) and reclaimed by a simple mark-and-sweep collector. This keeps the seed GC entirely in safe Rust, handles cyclic recursive closures cleanly, and makes heap-graph retaining-path inspection straightforward.

The seed provides `Int` (64-bit signed, trapping on overflow and division by zero), `Bool`, `Unit`, `Char` (Unicode scalar value), `String` (immutable UTF-8 with byte and scalar primitives), `Vec`, deterministic ordered maps (`IntMap`, `StrMap`), closures, recursive function groups, parameterized ADTs, exhaustive `match`, `panic`, and typed file/console primitives. Equality primitives are monomorphic (`int=`, `bool=`, `char=`, `str=`) rather than introducing magic polymorphic `=` that would conflict with future type classes. Seed modules are acyclic with one file per module.

The explicit Core IR is a small System F-style typed intermediate language: explicit type abstractions and type applications, explicitly typed unary lambdas, sequential `Let`, function-only `LetRec`, `If`, flat single-level exhaustive `Case` (after decision-tree compilation in the front end), constructors, vectors, and typed primitives. Lowering preserves source spans, binding identities, constructor identities, and dependency references.

### Bootstrap progression

The first handoff is running Gneiss stdlib code and a small Gneiss reader/formatter on the Rust seed. That forces strings, characters, vectors, ADTs, recursion, source locations, and diagnostics to become usable immediately. A simple Emacs mode for comments, delimiters, and indentation is an early development aid, not a dependency on implementing an LSP.

Next, implement the reader, resolver, inference engine, pattern compiler/checker, and core emitter in Gneiss. They emit explicitly typed Core IR consumed by the Rust execution boundary. Differential tests compare the seed front end with the Gneiss front end on accepted programs, rejected programs, inferred types, normalized Core IR, and observable results.

Self-hosting means the Gneiss front end can process its own source and reproduce an equivalent checked artifact. Stage 0 is built from Rust source; it builds/runs stage 1 written in Gneiss; stage 1 builds stage 2. Compare normalized artifacts and behavior, using deterministic ordered collections so compilation is reproducible. A fresh checkout must bootstrap without a private installed image or a historical index. Keep stage 0 as a recovery path until replacement is demonstrated.

A self-modifiable compiler cannot be the sole authority asserting that its new code is safe. The trust boundary is a small (~300–500 LOC) Rust verifier that checks explicit Core typing, flat `Case` exhaustiveness, `LetRec` function-only cycles, and revision linkage before bytecode compilation and installation—without needing unification, generalization, or pattern-matrix compilation in Rust. This verifier guarantees type, tag, and arity safety (not termination or absence of runtime traps like overflow, out-of-bounds indexing, or `panic`); the verifier, bytecode compiler, and VM remain the trusted computing base.

## Values and revisions

### Safety invariant

A live value never silently acquires a different type, constructor layout, or closure environment. Every executed revision must receive values compatible with the assumptions under which it was checked. Installation must preserve this property for retained values and executable code, not just for newly compiled source.

Because source files and Git are authoritative, a definition's default stable ID is its canonical source path `(module-path, definition-name)`. Immutable revision IDs identify a particular checked implementation, its types, dependencies, and layouts. A published generation is an immutable table mapping stable definition IDs to compatible revision IDs. In a live session, renames are handled as explicit retargeting actions or guided repair steps rather than hidden UUIDs stored alongside Git files.

Type identity (`TypeId`) distinguishes incompatible ADT revisions even when their printed names match. The first implementation conservatively treats any changed ADT definition as a new incompatible `TypeId`. More permissive compatibility is a later, explicit feature.

### Update proposal

The initial installation boundary is between top-level evaluations or explicit host event dispatches. An active evaluation carries a reference to a single immutable generation table and observes that generation coherently from start to finish. An infinite computation cannot be updated merely because another file changed; cooperative interruption or watchdog rollback is handled at the host boundary.

Callable dispatch follows one uniform rule:
- **Top-level definition references** (inside function bodies and as standalone named function handles) resolve through the active evaluation's generation table. At the next evaluation boundary, a compatible update to `f` is automatically visible to callers and stored handles referencing `f`.
- **Evaluated closures—including partial applications—pin their code revision and captured environment.** Partial application is not magically rewritten when the originating multi-argument function changes (since `(define (f x y) ...)` and `(define (f x) (let [k (work x)] (fn [y] ...)))` share the same type but not the same staging). Callers that want a partially bound callback to track updates to `f` write `(fn [y] (f fixed y))`, whose body dispatches `f` through the generation table.

Same printed signatures are insufficient evidence of compatibility: compare canonical quantified types, referenced `TypeId` identities, calling convention, and layout assumptions. At first, require exact equivalence rather than type subsumption. Cross-definition calls keep a uniform calling convention while live updates are enabled (arity specialization is restricted to intra-revision calls unless calling convention is part of the compatibility check).

For incompatible changes, the candidate includes affected source definitions and live-state obstacles. It may commit only if old paths remain confined to a coherent old generation or are explicitly replaced/released. Arbitrary old/new mixing is prohibited. Initial implementation rejects incompatible updates that have retained live obstacles rather than implementing multi-generation coexistence immediately.

Migration constructs new values, validates them, and replaces designated roots at the publication boundary. It does not reinterpret old allocations or rewrite every alias invisibly. Mutable state, native resources, and external effects need additional rules before migration is enabled.

### Repair interaction

Editing a definition opens or extends a candidate automatically. A valid compatible edit can publish at the next boundary. An incompatible edit exposes structured conditions and available actions: inspect dependencies, edit an affected definition, retry, shelve, discard, or resolve a retained-value obstacle. The installed generation remains available while candidate checking fails.

Conditions and actions are serializable development data with generation guards, not indefinitely suspended host call stacks. Applying an action revalidates it against the current installed generation; a stale candidate must be rebased/rechecked before commit. Human and agent tools use the same protocol. A general language-level CL condition system is not a bootstrap prerequisite.

Closure inspection shows creation/source location, code revision, captured values/types, and retaining paths (directly traversable over the handle-indexed heap). Actions can keep/pin a revision, replace a known root with a recreated closure, or retarget a compatible named reference. Release means removing references, not freeing a reachable closure. Reflection exposes descriptions and checked operations, not unchecked pointers or arbitrary type casts.

Failed candidate checking or publication leaves installed state unchanged. Rollback of code publication does not undo files, network requests, or prior execution effects. Candidate checking does not execute arbitrary user initializers. Initially, top-level live installation is restricted to function definitions and explicitly pure constant declarations; general initializer execution requires a separate staged-state design.

For the self-hosted programmable harness (Stage 7), the Rust launcher retains an out-of-band interrupt and rollback escape hatch (e.g., Ctrl-C or host recovery command) that atomically restores the active root to the previous known-good generation if a type-valid tool revision hangs or misbehaves.

## Index storage and collection

The source-derived index is a cache and runtime support structure, not an eternal history. Unchecked edits need not become durable revisions. Revision hashes include canonical checked Core content and resolved dependency identities, plus relevant compiler/schema settings. Recursive dependency groups require group-aware hashing (canonical ordering of the SCC); hashing each member independently through a cycle is not a valid scheme.

Roots include installed generations, active frames, retained closures, pending/shelved updates, and explicit pins. Collection removes unreachable revisions and source snapshots. Compaction deduplicates shared content and reclaims physical storage; compiled artifacts can have an independent size-bounded eviction policy. Avoid retaining a complete generation from every tiny closure if precise dependency retention is sufficient, but correctness precedes that optimization.

Current source can rebuild the current index. Old source snapshots and metadata required to inspect a still-live revision remain until that revision is collectible. Git owns long-term source history. Inspection reports why old revisions remain live and their retained size. Crash-safe publication needs an atomic manifest or journal so recovery selects a complete generation.

## Extension boundaries

Typed macros eventually need syntax objects with scopes and source locations, and a controlled interface to request checking and return verified expansions. Expansion dependencies include macro code, compile-time helpers, and consulted type information. Start with a finite, explicit protocol rather than arbitrary cycles between inference and expansion. Isolate compile-time execution from live application state and uncontrolled I/O. Hygiene and termination/resource limits need their own design. Character literals use `#\a` syntax so `'` remains free for future syntax quotation.

Ad-hoc polymorphism can later elaborate coherent type-class constraints to explicit dictionary arguments in the core. Dictionary implementations and instance selection become revision dependencies. Existing dictionaries cannot silently change layout or type. Adding an instance can affect resolution even when previously selected code is unchanged, so instance environments also need invalidation rules. Higher-kinded types are not required for the first version.

Development and release share typing guarantees. Development tolerates incomplete candidates and interactive recovery. Production rejects updates unless enabled; builds with update support disabled permanently may specialize more aggressively than builds merely running with updates disabled. Effects, concurrency, native-code generation, durable image snapshots, and agent integrations remain separate designs.

## Implementation sequence and acceptance evidence

This sequence is the fresh project plan; no external issue tracker is required.

| Stage | Deliverable | Acceptance evidence |
| --- | --- | --- |
| Core contract | Small grammar, evaluation rules, positive/negative examples, typed-core schema ([core-contract.md](core-contract.md)) | Examples settle parsing, currying order, recursive initialization, scoped type variables, exhaustive heads, and live scenarios |
| Rust seed | Reader, minimal HM front end, Core verifier, handle-indexed heap, bytecode VM with tail calls | Core suite passes; deep tail recursion is bounded; Core verifier rejects ill-typed/non-exhaustive Core; static cycle checks reject invalid recursive values |
| Early Gneiss tooling | Stdlib, reader/formatter and development loop in Gneiss | Seed runs tools against their own source; useful span-based errors; collection workloads avoid accidental quadratic behavior |
| Self-hosted front end | Gneiss resolver, inferencer, pattern compiler/checker and Core emitter | Stage 1 builds stage 2 identically; differential corpus agrees; clean source checkout reproduces bootstrap |
| Minimal live environment | Compatible function updates, generation boundary, inspectable revisions | Stored compatible named references see updates; partial applications stay pinned; active evaluation stays coherent; failed update leaves old behavior available |
| Repair and reclamation | Incompatible-change flow, closure retention actions, GC/compaction | Repair a changed return type; inspect and release an old closure; reclaim its code; recover from interrupted publication |
| Programmable harness | REPL/inspection/update policy in Gneiss with Rust recovery entry | Tool modifies its own formatter/handler, survives a rejected change, and rolls back cleanly from a bad tool revision via Rust escape hatch |

The live-runtime work can begin with a narrow compatible-update experiment while the Gneiss front end is being developed. Persistent indexing, full migration, and a polished UI must not delay the first self-hosting handoff.

The live-state acceptance scenarios—covering stored named functions, partial application, closures capturing local data, changed return types, changed ADT layouts, stale repair actions, retained old revisions, and self-hosted tool rollback—are specified with exact expected outcomes in [core-contract.md](core-contract.md).

## Remaining open questions (post-Stage 0)

The Stage 0 surface grammar, primitive semantics, acyclic module syntax, Core IR schema, and live-dispatch rules are specified in [core-contract.md](core-contract.md). The main design questions intentionally left open for later stages are:

- **Persistent vector representation:** benchmarking flat contiguous vectors vs. slice views vs. RRB-tree persistent vectors once real Gneiss compiler workloads exist.
- **Structural records & n-ary tuples:** row-polymorphic records or dedicated tuple syntax if nominal `define-record` plus stdlib `Pair`/`Triple` ever feels insufficient.
- **Multi-generation coexistence & value migration:** how incompatible updates eventually coexist with retained old generations instead of rejecting until roots are replaced.
- **Macro / type-class protocol:** syntax-object representation, elaboration-time type queries, and instance-environment invalidation.

## Repository baseline

At planning time the checkout contained `Cargo.toml` and `examples/basic.gneiss`, with no Rust source target yet. The example still uses the earlier `Vectorof b` typo and `head`/`rest`/`push` names; it is left untouched until explicitly replaced.
