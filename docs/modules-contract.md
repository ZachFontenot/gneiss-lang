# Static ML module system contract

This is the authoritative **V1 implementation contract**, not a claim that the
surface features are already implemented. Its semantic target is the verified
[static module calculus](modules-formal-contract.md). The [Core contract](core-contract.md)
continues to govern ordinary expressions, HM inference, evaluation, and the trust
boundary; this document extends only the self-hosted surface language. The
[live contract](stage5-contract.md), [bootstrap design](language-and-bootstrap.md),
and [testing policy](testing.md) remain applicable.

## 1. Scope and proof boundary

V1 provides signatures, concrete and nested structures, aliases, first-order
parameterized type components, sharing refinements, transparent ascription,
opaque sealing, and applicative functors. All semantic elaboration belongs in
`compiler/gneiss/compiler/`. Structures and applications flatten to existing
System F Core declarations. There are **no changes** to `src/core/ir.rs`,
`src/core/verify.rs`, or `src/vm/`, and no module objects at runtime. Every emitted
program still passes independent Core verification before execution/publication.

The frozen seed (`src/syntax/`, `src/resolve.rs`, `src/types/`) is untouched.
Compiler, reader, formatter, and bootstrap stdlib implementations continue to be
written in Stage 0 Gneiss. New module syntax may occur in user/dogfood fixtures,
not in the seed's transitive bootstrap sources. Stage 0 → 1 → 2 → 3 fixed-point
checks must remain byte-identical between the self-hosted generations, and
existing non-module identity encodings remain byte-for-byte unchanged.

Reader/parser/formatter and live source-splicing/metadata adapters necessarily
learn the surface forms. These are not changes to Core or VM semantics.
The formatter currently lives at [tools/gneiss/fmt.gneiss](../tools/gneiss/fmt.gneiss),
not the former `tools/gneiss/format.gneiss` path.

Deferred: first-class `pack`/`unpack` existential modules (require a Core IR and
Lean extension first), HM higher-kinded variables, recursive modules or functors,
generative functors, higher-order functor parameters/results, and implicit
`open`. Boundary-1 `derive` and Boundary-2 `define-elaborator` macros will layer
on this contract under separate contracts. Existing syntax macros and their
file-module exports continue to work; this contract adds no macro facility.

The Lean development proves a **resolved, explicitly typed calculus**, not this
parser, HM algorithm, hash algorithm, formatter, cache, or compiler. Surface
admission must establish its `BodyTyped`, `ModuleTyped`, and `WellTypedModProg`
premises, including target-signature agreement, unique names, well-formed global
types, successful exact dependency collection, and collision-free allocation.
`elaborate_sound` then establishes `WellTypedGeneration`; Core execution uses
`type_safety`. No universal executable-verifier acceptance theorem, cryptographic
hash injectivity, ordering law, or runtime parametricity is claimed. The formal
contract's lowercase `t`/`m` are mathematical component labels; their surface
spellings here are `T`/`M`.

## 2. Tokens, paths, and namespaces

### 2.1 Casing and reader extension

`UIdent` begins with ASCII `A`–`Z`, followed by ASCII alphanumerics or `-_?!`.
Signatures (`Ord`, `Bind`, `MapSig`), structures (`IntOrd`, `IntMap`), functors
(`MakeMap`), parameters (`K`, `A`), and type components (`T`, `Key`, `Map`, `M`)
use UIdent. Values use existing lowercase/operator identifiers. Lowercase names
in types remain HM variables: `(type (M a))` binds constructor `M` of arity one
and type parameter `a`; `M a` is never application of an HM variable.

Keep the reader's existing identifier character sets exactly: lowercase starts
are `a`–`z` or `+-*/<>=~$&|^%`; continuations are ASCII alphanumerics or
`-_?!'/<>=+*~$&|^%`. Preserve special atoms `_`, `...`, `:`, and `->` and their
existing parser restrictions. In `reader.valid-ident?`, change only the dot
transition: a nonempty UpperCase segment may now precede `.`; reset segment
classification after each dot. Empty segments, leading/trailing dots, and invalid
segment characters remain errors. This lexical superset does not make every
sequence of segments a resolvable path.

Parser path classification distinguishes:

```ebnf
FilePath      ::= LIdent ("." LIdent)*
StructTail    ::= UIdent ("." UIdent)*
ModPath       ::= StructTail | FilePrefix "." StructTail
SigPath       ::= UIdent | FilePrefix "." UIdent
FunctorPath   ::= UIdent | FilePrefix "." UIdent
MemberPath    ::= ModPath "." (LIdent | UIdent)
```

`FilePrefix` must resolve to an existing import qualifier (the full imported path
or its `as` alias), not an arbitrary prefix guessed from the filesystem. File
paths retain existing path restrictions, including no leading `/`; `module` and
`import` still require lowercase segments. Local structure/parameter prefixes
and nested structures resolve through module environments. A final UIdent is
classified by context (type, constructor, signature, structure, or functor).
Thus `K.T`, `IntMap.empty`, `IntMap.Empty`, `ord.IntOrd.compare`, and
`Outer.Inner.Map` are valid; `Outer.inner.Map` is not a structure traversal.
Existing `vec.map`, `opt.Some`, and `math./` remain valid. Update self-hosted
parser qualified-name validation accordingly; never extend the seed lexer.

Bare `:` is the existing atom. `:where` and `:seal` are existing keyword tokens:
a keyword begins after `:` with `a`–`z`, then ASCII alphanumerics or `-_?!`.
No punctuation token is added. `:>` is invalid (`invalid keyword`, entire token).
`=` is already a valid atom and is the **only** manifest-equation delimiter.
The parser recognizes `define-sig`, `define-struct`, `define-functor`, `sig`,
`struct`, and `type` as reserved form heads in the self-hosted language; keyword
operands are accepted only in the positions below. Legacy bootstrap source
compatibility must be checked before introducing these reserved heads.

### 2.2 Names and visibility

Preserve separate existing type and constructor namespaces (including a record
and its constructor sharing a name). Add one module-name namespace shared by
signatures, structures, functors, and functor parameters. A new module name may
not collide with an explicitly declared/imported type or constructor in that
scope, and conversely. A signature and structure cannot both be named `Ord`.
Duplicate bindings in any individual namespace fail at the second name token.
Generated record members obey the existing value collision rules.

Ambient primitive type names remain reserved **in type declarations**, not in the
new module namespace: a structure `IntMap` is legal, while declaring a replacement
primitive type `IntMap` is not. Context distinguishes the ambient type `IntMap`
from structure `IntMap`; qualified access traverses only the latter. Explicit
imports/local names still follow the existing prelude-shadowing rules. Parameter
names must be distinct and may not shadow a module name in their enclosing scope.

An unsealed structure exposes its locally declared components and nested
structures, including constructors and generated record helpers; surrounding
imports/names are in lexical scope but are not re-exported as members. A view
exposes only selected signature components. Signatures have type/value/structure
components, not constructor declarations, in V1; an ascribed view therefore does
not export implementation constructors merely because it lists a type. A manifest
alias may still refer to a separately accessible public ADT with public constructors.

## 3. Surface grammar

The following EBNF extends file `TopDecl`; `Type`, `ValDecl`, `ValDef`,
`FnMatchDef`, `TypeDecl`, and `RecordDecl` retain their Core-contract grammar.
`TypeOne` means exactly one type atom, with parentheses around a compound type
when used in a sharing vector. Elsewhere `Type` consumes the rest of its form.
Comments/trivia are not grammar operands.

```ebnf
SigDef       ::= "(define-sig" UIdent SigItem* ")"
TypeHead     ::= UIdent | "(" UIdent LIdent+ ")"
TypeItem     ::= "(type" TypeHead ")"
              | "(type" TypeHead "=" Type ")"
SigItem      ::= TypeItem | ValDecl | "(struct" UIdent ":" SigExpr ")"
SigExpr      ::= SigPath | "(sig" SigItem* ")"
              | "(" SigExpr ":where" "[" Refinement+ "]" ")"
Refinement   ::= ComponentPath TypeOne
              | "(" ComponentPath LIdent+ ")" TypeOne
ComponentPath ::= UIdent ("." UIdent)*

StructDef    ::= "(define-struct" UIdent Ascription? StructRhs ")"
Ascription   ::= ":" SigExpr | ":seal" SigExpr
StructRhs    ::= StructItem* | ModExpr
StructItem   ::= TypeDecl | RecordDecl | ManifestAlias
              | ValDecl | ValDef | FnMatchDef | StructDef
ManifestAlias ::= "(type" TypeHead "=" Type ")"
ModExpr      ::= ModPath | "(" FunctorPath ModPath+ ")"

FunctorDef   ::= "(define-functor" "(" UIdent Parameter+ ")"
                  Ascription? StructItem* ")"
Parameter    ::= "[" UIdent ":" SigExpr "]"
TopDecl      ::= ExistingTopDecl | SigDef | StructDef | FunctorDef
```

V1 permits empty signatures and structures, but not zero-argument functors.
No inline `(struct ...)` module expression, expression-level `ascribe`/`seal`,
or nested `define-sig`/`define-functor` is admitted. `struct` is only a signature
item head. Named wrappers provide all views: `(define-struct View :seal S Target)`.
A structure RHS is either a body of items or exactly one module expression;
a bare path or application cannot be mixed with body items. The uppercase
FunctorPath head distinguishes an application from lowercase body-form heads.

Signatures/functors are file-top-level only. Structure bodies are declaration
groups, not expression bodies. `type` aliases inside a structure are always
manifest; abstract declarations exist only in signatures. There are no trailing
result expressions. Functor bodies use the same structure-item grammar. Result
ascription applies to the whole instance, with parameter names in scope.

Manifest equations use `(type T = Int)` and `(type (M a) = Option a)`; the equals
sign distinguishes a realization from an abstract declaration without overloading
type application. `(type T Int)` is rejected, not an alternative spelling.
Type-head parameters are distinct lowercase type variables, scoped over the RHS;
all free RHS variables must be bound there. There is no alias generalization.

Sharing vectors alternate component heads and **single** RHS nodes, like `let`
vectors. Examples: `[Key Int]`, `[(M a) (Option a)]`,
`[Key Int (Map a) (Vec a)]`. Parentheses are required for arrows/applications on
the RHS. Paths are relative to the signature being refined; `Inner.T` selects a
nested type. Refinements are applied left to right; duplicate targets fail as
already manifest. Nested `:where` expressions compose by the same rule.

Multi-parameter functors take an ordered, exact-length list of path arguments.
Later parameter signatures may mention earlier parameters; a parameter cannot
mention itself or a later parameter. Applications are saturated, not curried
module functions. To apply a functor to another application, first name the
intermediate instance with `define-struct`.

### 3.1 File exports and imports

`export` may name values, types (with their existing constructor/record bundles),
existing macros, signatures, structures, and functors. New module namespace names
export the corresponding complete **public view**, never hidden implementation
members. An omitted export form exports all file-top-level declarations as before.
No qualified dotted export item is added. Selective imports may name new module
namespace items using the existing UIdent item syntax; collision checks above
apply. Existing value/macro export behavior is unchanged.

`(import app.ordered as ordered)` exposes exported `ordered.Ord`,
`ordered.IntOrd`, and `ordered.MakeMap`; an exported structure's public members
include paths such as `ordered.IntOrd.compare`, `ordered.IntMap.Map`, and, for an
unsealed instance, `ordered.IntMap.Empty`. A signature's private lexical
references remain resolved to definition-site identities rather than requiring
clients to import its implementation dependencies. There is no `open`; use
explicit selection or `(define-struct M ordered.IntMap)` for a short alias.

### 3.2 Complete illustrative source

This small representation demonstrates identity and interfaces, not a balanced
map algorithm. Every value definition has an explicit paired `decl`, including
inside structures/functors. The examples use existing `gneiss.ord` operations.

```scheme
(module app.ordered)
(import gneiss.ord as ord)
(export Ord MapSig Bind IntOrd RevIntOrd IntOrdAlias MakeMap IntMap AliasMap
  ReverseMap PublicMap OpaqueIntMap OptionBind)

(define-sig Ord
  (type T)
  (decl compare : T -> T -> ord.Ordering))

(define-sig MapSig
  (type Key)
  (type (Map v))
  (decl empty : Map v)
  (decl singleton : Key -> v -> Map v))

(define-sig Bind
  (type (M a))
  (decl pure : a -> M a)
  (decl and-then : (a -> M b) -> M a -> M b))

(define-struct IntOrd
  (type T = Int)
  (decl compare : T -> T -> ord.Ordering)
  (define compare ord.compare-int))

(define-struct RevIntOrd
  (type T = Int)
  (decl compare : T -> T -> ord.Ordering)
  (define (compare x y) (ord.compare-int y x)))

(define-struct IntOrdAlias IntOrd)

(define-functor (MakeMap [K : Ord])
  (type Key = K.T)
  (define-type (Map v)
    Empty
    (Entry Key v))
  (decl empty : Map v)
  (define empty Empty)
  (decl singleton : Key -> v -> Map v)
  (define (singleton key value) (Entry key value)))

(define-struct IntMap (MakeMap IntOrd))
(define-struct AliasMap (MakeMap IntOrdAlias))
(define-struct ReverseMap (MakeMap RevIntOrd))
(define-struct PublicMap : MapSig IntMap)
(define-struct OpaqueIntMap :seal (MapSig :where [Key Int]) IntMap)

(define-struct OptionBind : (Bind :where [(M a) (Option a)])
  (type (M a) = Option a)
  (decl pure : a -> M a)
  (define (pure x) (Some x))
  (decl and-then : (a -> M b) -> M a -> M b)
  (define-fn and-then
    [(f None) None]
    [(f (Some x)) (f x)]))
```

The result-annotation and nested-structure forms can be used in the same file:

```scheme
(define-functor (MakeHiddenMap [K : Ord])
  :seal (MapSig :where [Key K.T])
  (type Key = K.T)
  (define-type (Map v)
    Empty
    (Entry Key v))
  (decl empty : Map v)
  (define empty Empty)
  (decl singleton : Key -> v -> Map v)
  (define (singleton key value) (Entry key value)))

(define-sig OuterSig
  (struct Inner : Ord))

(define-struct Outer : OuterSig
  (define-struct Inner IntOrd))
```

## 4. Static semantics

### 4.1 Type constructors and signature matching

Collect component names/arities, resolve manifest aliases, then normalize type
expressions by capture-avoiding substitution of their fixed-arity parameters.
Alias dependencies must be acyclic; recursive nominal ADTs still use existing SCC
rules. Applications must be fully saturated wherever a proper type is required.
An arity-one abstract `M` is a rigid constructor symbol in the elaborator, not an
HM variable that may unify with arbitrary constructors. `a b` is never an HKT.
At specialization every such symbol is replaced by a concrete type-constructor
realization; no higher-kinded variable crosses Core.

For implementation interface I to match requested S:

1. Every requested name exists in I in the required namespace. Extra members are
   allowed (width restriction). Match nested structures recursively.
2. Type arities agree exactly. Build a realization substitution from S's type
   components to I's components. For a manifest requirement, the normalized
   equation after substitution must equal I's equation, modulo parameter alpha
   renaming. An abstract requirement accepts a manifest or abstract realization
   of the same arity; it does not require a constructor representation.
3. Substitute realizations into required value schemes, normalize all accessible
   manifest equations, and compare schemes modulo alpha-equivalence of bound HM
   variables. V1 requires **equal schemes**, not subsumption by a more-general
   implementation, ad-hoc coercions, or variance. Check ordinary definitions
   against their declarations with the existing rigid-skolem HM rules and value
   restriction first.
4. Apply the same substitution throughout nested requirements and sharing
   equations. Module-level functor interfaces, where present in resolved metadata,
   match invariantly as in the formal model; V1 surface signatures cannot declare
   functor components or higher-order parameters.

`decl` in a signature is a requirement and needs no body. In an implementation
it must have its ordinary same-group definition; orphan/duplicate declaration,
function-only recursion, exhaustiveness, and value restriction rules still hold.
Signature component order does not change matching; normalized type-variable
indices and component maps make equality deterministic.

`:where` first resolves the component path in the selected signature, checks
that it is abstract, and checks the exact head arity. It replaces that component
with a manifest constructor, with the listed parameters bound in its RHS. Check
RHS well-formedness and all sharing cycles; leave every other component unchanged
except for the consequences of normal equation normalization. Unknown path,
non-type target, manifest target, wrong arity, unbound RHS variable, and cyclic
alias each fail before application matching. A repeated refinement is not an
idempotent overwrite.

### 4.2 Views and abstraction

Transparent `:` projects to the signature's requested names while retaining the
implementation equations for those type names, recursively in nested structures.
Thus `PublicMap.Key = Int` and `PublicMap.Map v = IntMap.Map v`, but
`PublicMap.Empty` is not exported. A signature's `decl` list controls exported
values; implementation helpers do not leak.

Opaque `:seal` exposes exactly the signature equations. Abstract components expose
neither underlying equations nor constructors. `OpaqueIntMap.Key = Int` is public
because of its refinement; `OpaqueIntMap.Map v` cannot be equated to
`IntMap.Map v` through that sealed view. Its `empty` and `singleton` schemes use
its abstract type component. Implementation checking happens before projection
and retains private access to the complete nominal table.

Sealing is **static access control**, not generativity or runtime wrapping. Views
and aliases preserve the canonical module owner and emit no extra type or value
declarations (`sealing_erases`). The elaborator retains an abstract capability
for each inaccessible equation; it must not use erased Core identity equality to
prove a surface equality that the view does not expose. In particular it must not
recover hidden equations from another public alias or from a canonical-instance
cache. Interface/capability validation happens on each application before sharing
its implementation fragment. Identity deduplication does not widen visibility.
Separate sealed views of the same owner with the same abstract component retain
that component identity, while neither reveals its representation.

Core has no surface access-control verifier: it retains private constructor
layouts for execution. This is the formal `Exposes` boundary, not a claim that
hostile hand-written Core cannot access those layouts. Privileged live heap
inspection may display a representation; that does not make hidden constructor
names resolvable in source.

### 4.3 Ordering and cycles

File imports, signature references, structure dependencies, aliases, and functor
template/application dependencies must form an acyclic module graph. Collect
names first so forward references can be diagnosed/ordered; reject cycles at the
reference token that closes a deterministic source-order depth-first traversal,
with related locations for the cycle. Reject direct and indirect recursive
functor application, including increasing argument paths; a recursion depth
limit is not a substitute for rejecting a template dependency cycle.

Within each ordinary value group retain function-only SCC recursion. Initialize
prerequisites before dependents, with source declaration order as the stable
tie-break for otherwise independent constants/structures/applications. This is
source order subject to the existing topological dependency rule, never a read
of an uninitialized later value. Each canonical instance initializes once per
program/generation installation under the existing changed-constant rules; alias
or view creation does not initialize again. Imported modules precede importers;
for independent cross-file demands use the existing deterministic module order,
then declaration order. Live installation retains the pure-constant restriction.

## 5. Canonical identity and deterministic allocation

### 5.1 Paths and serialization

These are internal trees, not reader tokens:

```text
Path = Root(file-module-name, top-level-module-name)
     | Member(Path, nested-structure-name)
     | Apply(functor-Root, [Path, ...])
```

Resolve full file-module names, never import aliases, before building a Root.
An alias or interface view canonicalizes to its target tree. Nested aliases also
normalize before Member construction. A concrete structure body has its named
Root/Member owner. A functor instance has Apply owner; local nominal types and
nested structure bodies are owned by that Apply or its Member descendants.
Arguments are an ordered nonempty list, so permutations differ. Interpret a
Root in Lean as a root labeled by its encoded full name, Member as `child`, and
an ordered application as the left fold of binary `app` over the functor and its
arguments. Exact argument count is checked before this embedding; partial
applications are not surface values. This reuses formal `F(P)` identity without
a generative step.

Use this exact byte encoding for new allocation keys. `N(n)` is nonnegative
base-ten ASCII without leading zeroes (zero is `0`). `S(s)` is
`N(UTF8-byte-length(s)) + ':' + UTF8(s)`. `L(xs)` is
`N(length(xs)) + '[' + concatenate(xs) + ']'`, where elements are already encoded.
`R`, `M`, and `A` below are literal single ASCII tag bytes:

```text
E(Root(m,n))     = R S(m) S(n)
E(Member(p,n))   = M E(p) S(n)
E(Apply(f,args)) = A E(f) L(map E args)
QualifiedType(owner,name) = S(E(owner)) S(name)
```

Concatenation in this notation inserts **no** whitespace or newlines. Lengths and
list counts make the encoding injectively decodable before hashing. No source
span, local alias spelling, requester file, body text, or source-order ordinal
is part of a path.

### 5.2 Nominal allocation keys and SCCs

Keep the existing resolver encoding/hash for every nominal declaration outside
a new structure/functor body, including all bootstrap/prelude types. New nominal
declarations use the following versioned encoding; manifest aliases allocate
nothing. Build the nominal dependency graph after normalization/specialization.
Process SCC dependencies first. Sort each SCC by the bytewise lexicographic
`QualifiedType` key, assigning indices 0 through n−1. Encode field types as:

```text
Var(i)             = v N(i) ;
Primitive(name,ts) = b S(name) L(map T ts)
Nominal(id,ts)     = d HEX16(id) L(map T ts)
Recursive(i,ts)    = r N(i) ; L(map T ts)
Function(a,b)      = f T(a) T(b)
```

Here `T` is this encoding; spaces in the display are not bytes, but `;` is a
literal terminator. Variables are declaration parameters indexed by binder
order. `HEX16` is exactly 16 lowercase hexadecimal ASCII digits of the UInt64.
Use `Recursive` for references inside the SCC and `Nominal` for already allocated
external nominal types. Primitive names are exactly the existing Core primitive
type names, with all ordered arguments (`Vec`, `IntMap`, `StrMap` included).
Normalize aliases first; no unresolved names remain.

Encode a declaration as:

```text
D = QualifiedType(owner,name) N(arity) ; RecordInfo L(constructors)
RecordInfo = n | y L(map S field-names-in-declaration-order)
Constructor = S(local-constructor-name) L(map T ordered-field-types)
Group = L(map D sorted-SCC)
Key = "gneiss.static-modules.type.v1:" Group QualifiedType(owner,name)
```

Constructor order defines tags and is never sorted. Record field names/order
participate even if field types are unchanged, matching the existing nominal
record policy. The SCC layout represents mutual recursion finitely; changing a
member propagates to every identity in that SCC and to dependent layouts via
external IDs. Keep legacy and new nominal groups separate by the module dependency
DAG: a cycle crossing an outer declaration group and a structure is a forbidden
module cycle, not a reason to rehash legacy declarations.

Hash Key's UTF-8 bytes using the existing 64-bit FNV-1a arithmetic: initial
`14695981039346656037`, xor each byte then multiply by `1099511628211` modulo
2^64, finally bitwise OR `0x8000000000000000`, as `hash.gneiss` does. The result is
Core `TypeId`; do not silently remove the high-bit convention or change legacy
inputs. The full allocation key is retained alongside the hash for checking. These
serialization/SCC rules are compiler obligations beyond the formal model, whose
layout is an ordered list of normalized Core field-type lists. Constructor and
record names conservatively distinguish additional source revisions; they do
not weaken any modeled layout distinction. Instantiate the formal finite
allocation separately for each admitted linked program; the live key registry
also enforces cross-generation collision rejection.

Before emission/publication maintain a program-wide `TypeId -> full key` registry,
including legacy/prelude allocations. Identical keys may be deduplicated only if
declarations agree; different keys producing the same UInt64 fail with
`nominal TypeId collision` at the later allocating type name, with both keys and
source origins as related data. A live session also checks keys against retained
historical identities, so a new key cannot reuse a retained old ID. Never resolve
collisions with traversal-order salt. Test using an injected colliding allocator;
this is a finite-domain check, not a proof that FNV is collision-free.

Consequently, conditional on successful checked allocation:

- `IntOrdAlias = IntOrd` gives exactly equal TypeIds for
  `MakeMap(IntOrdAlias).Map` and `MakeMap(IntOrd).Map`.
- Distinct owners `IntOrd` and `RevIntOrd` give distinct instance Map TypeIds even
  though both realize `T = Int`. Equality of parameter representations is not
  equality of module paths.
- Changing Map's constructor layout gives a new key and a different TypeId, or a
  collision diagnostic; it can never silently reuse the old ID.

These implement `applicative_alias_eq`, `applicative_distinct_args_ne`, and
`nominal_layout_change_ne`. A comparator **body** edit is not a layout input.

## 6. Elaboration, ownership, and caching

### 6.1 Checking and lowering

After existing reader/macro processing, parse the new declarations, collect
names, resolve the module DAG, normalize interfaces/sharing, and type-check
ordinary definition groups. Existing syntax hygiene and origin tracking must be
preserved; macro expansion does not bypass module access checks.

Check every functor body **parametrically at its definition**, even if it is never
instantiated. Parameters provide rigid abstract constructor symbols, required
value schemes, and nested signatures; only manifest equations in their declared
interfaces are available. Check the optional result signature in that environment.
Record a typed template with source spans and resolved definition-site globals.
Do not emit synthetic Core declarations for abstract parameter symbols. A broken
unused functor is a compile error.

For an application, check argument paths/public views in parameter order,
substitute actual realizations and globals, and specialize the typed template.
Validate the specialized types, result interface, nominal allocation and exact
dependencies again; never infer an extra use of argument-specific members not
admitted during parametric checking. Each unique canonical application has one
specialized fragment. No functor definition emits executable Core until demanded
by an application; definition-time validation is still mandatory.

Flatten concrete nominal declarations into `CoreTypeDecl`s and values into
`CoreDef`s. Expand manifest aliases completely. Ordinary explicit type arguments,
record desugaring, pattern compilation, and System F lowering are unchanged.
Collect minimal dependencies once from the final schemes/terms: include precisely
the referenced nominal TypeIds and global DefIds with expected schemes. Signature
names and module membership alone add no `CoreDef.deps` entries. The independent
verifier checks exactness, scoping, layouts, value restriction, and cycle policy.

### 6.2 DefId convention and cross-file ownership

A concrete structure definition `f.S`, nested `f.S.Inner`, and member `value`
flatten to `f.S.value` and `f.S.Inner.value`. Ordinary file-level definitions keep
`f.value`. UpperCase structure segments and lowercase file-module segments
prevent collisions. Source aliases do not emit forwarding CoreDefs.

For an instance owner P, define `H(P)` as lowercase hexadecimal encoding of every
byte of `E(P)` (two digits per byte, **not a hash**). Its internal DefId prefix is
`@static-module/` followed by `H(P)`; a value is prefix + `.` + local value name.
For nested concrete bodies use their full canonical Member path in H. This is
collision-free string mangling, uses an unavailable surface `@` prefix, and needs
no Core schema change (`DefId` is a string). Diagnostics, stack traces, and live
inspection display a parallel readable name such as
`app.ordered.MakeMap(app.ordered.IntOrd).singleton`, with source aliases such as
`app.client.IntMap.singleton` as metadata. Protocols carry raw internal IDs as
strings, never as new source identifier tokens.

The owner is the **canonical application**, never the first requester. If files
`a` and `b` both instantiate `ordered.MakeMap ordered.IntOrd`, their exported
structures point to the same fragment, TypeIds, and DefIds. Build a project-wide
ordered instance registry keyed by full E(P). Module summaries record demands and
references, not separately owned copies. Link the union of demands transitively
and emit each canonical `CoreTypeDecl`/`CoreDef` once. A duplicate key must have
identical semantic content; disagreement is a compiler/cache error, not last-wins
merging. Primary implementation spans come from the functor template; retain all
application spans as provenance. Cached and uncached assembly select the same
origins/order, independent of which requester was visited first.

Enumerate registry/type-table entries by encoded path. Emit CoreDefs in the
stable prerequisite-first initialization order from §4.3, using the earliest
demand in the deterministic full-project module/declaration order to schedule
each shared fragment (never to name or own it). Within a fragment use stable
declaration/SCC order. This ordered CoreDef vector lets the existing bytecode
compiler preserve initialization order without a VM change or fictitious deps.
A demand initializes its fragment only once after prerequisites. Removing one requester does not remove a
fragment still demanded by another. No per-requester wrapper is required and no
incompatible old/new layout is kept active solely to evade live repair.

### 6.3 Incremental module compile cache

Extend resolver `ModuleCache` and service `ResolvedCache`, not a second compiler
pipeline. Today resolver reuse requires matching source/path/file context and
reusable imports; service reuse carries inferred artifacts and metadata and only
replaces cache roots after successful work. Preserve those transaction boundaries.

Each summary must contain normalized exported signatures; structure trees and
public capability views; canonical aliases; fixed type arities/equations;
constructor/value visibility; typed functor templates and their defining
lexical environments; exact source/provenance/docs; referenced upstream summaries;
and canonical instance demands. The project registry stores specialization keys,
full allocation keys, fragments, dependency schemes, and demand provenance.
Persistent compiler artifact caches must include the module-language version.

Invalidate consumers transitively when an upstream signature, realization,
visibility, structure owner, or functor template changes. Include body revisions
in fragment-cache validity even though they are excluded from nominal identity.
A comparator body edit may preserve the interface and Map TypeId, but must refresh
its global Core body/revision; a Map layout edit invalidates dependent templates,
instance layouts, schemes, inference artifacts, and metadata. Source-only edits
refresh spans/docs even when semantic identities survive. Conservative transitive
import invalidation is acceptable in V1; stale interface reuse is not.

A cache hit cannot export a wider capability view or skip argument matching.
Refresh definition-site imported scopes as the existing macro path does. Eval
uses the cached public module environments, not reconstructed private Core names.
Candidate compilations may have isolated successful caches but may not replace
active-generation metadata on failure; failed checking leaves last-good compiler
artifacts intact. Cold compile, warm compile, alternate entry/file ordering,
serialization/reload, and two requesters must produce equivalent linked Core and
source-accurate metadata.

## 7. Live source updates and tooling

Extend `src/live/splice.rs`'s `Kind` with `Sig`, `Struct`, and `Functor` and recognize
`define-sig`, `define-struct`, and `define-functor`. Extract the functor name from
the first element of its parenthesized header, just as function/type heads are
handled. Keys remain `(name, kind)`: changing a struct's body/ascription replaces
that one form. Changing kinds does not silently delete the old form; the assembled
module must pass namespace checking. Incoming duplicate keys retain the existing
duplicate-form diagnostic spanning the duplicate whole form.

Preserve immediately attached full-line `;` documentation, siblings, imports,
exports, and blank-line boundaries under existing splice rules. Incoming docs
replace attached old docs; absent incoming docs preserve them. Splice a batch
atomically and validate the complete resulting module. Nested members are **not**
file-top-level splice keys: C-c C-c inside a structure/functor sends its enclosing
file-top-level `define-struct`/`define-functor` form (or a selected batch of whole
forms). It must not append a free-standing `compare` when editing `IntOrd.compare`.
Nested edits through load-module/project follow ordinary source replacement.

Live `eval` resolves qualified members with the active module's public scope;
module definitions are submitted through define-form/load operations, not as
first-class expressions. `describe-symbol`, `,doc`, CAPF, eldoc, xref and reference
queries carry module kinds, public signatures/schemes, canonical targets, source
aliases, docs, and precise member spans. Completion of `IntMap.` or
`ordered.IntOrd.` offers only accessible immediate members; traversal drills into
nested structures. A trailing dot is a completion prefix, not a valid expression
token. Public type display preserves abstraction even if private Core metadata
knows the representation. `,inspect` uses existing live-root/heap inspection and
shows readable canonical owners and revision provenance, not module objects.

Editing only `IntOrd.compare`'s body while preserving its scheme, nominal layout,
and retained transitive footprint publishes with zero obstacles for retained
`MakeMap(IntOrd).Map` values. This is precisely the compatibility premise of
`functor_argument_body_edit_preservation`, not a promise that arbitrary edits
inside an argument are compatible. Function references continue through existing
GenTable dispatch; pinned closures retain their existing inspection semantics.

Editing MakeMap's Map ADT layout allocates a different TypeId and removes the old
active declaration on replacement. Retained Map roots yield `LiveValueObstacle`
and affected closures/callers yield their existing conditions. Active generation
and roots remain unchanged until `*gneiss-repair*` / `,repair` stages replacements
or releases and retries successfully. Preserve expected-generation guards,
atomicity, source excerpts, and two-step migration rules. This implements
`functor_layout_change_rejected`; retaining both layouts under one identity or
silently keeping an obsolete active instance is forbidden.

## 8. Canonical formatting

Extend `gneiss.fmt`'s CST layout rules; semantic structure is determined ignoring
comments/blanks, as today. Preserve the 80 Unicode-scalar-column soft width,
two-space body indentation, delimiter kinds, comments, multiline-string behavior,
maximum one blank line, and exactly one final newline for nonempty files. Never
reorder declarations or sharing constraints. Formatting twice must equal once.

For the new forms use these deterministic rules (opening column is c):

- Nonempty `define-sig`, body-form `define-struct`, and `define-functor` always
  break before each body item, each at c+2. Their empty-body forms fit on one line
  when possible. `sig` likewise breaks before each item when nonempty.
- Header consists of head + name (or functor parameter header) + optional
  ascription. Keep head/name together if they fit. Keep `: SigExpr` / `:seal
  SigExpr` on the header line only if that complete header has a flat rendering
  fitting width; otherwise start the annotation at c+2. If keyword and signature
  cannot fit together, place the signature at c+4. Body items still start at c+2.
- An alias/application RHS definition fits on one line if the whole form fits
  and contains no comments. Otherwise break before the RHS at c+2, independently
  of header breaking. Applications use existing list fallback: head then each
  argument on its own c+2 line if a flat form does not fit.
- A functor parameter header fits flat when possible; otherwise keep its name
  after `(` and place each complete `[Param : SigExpr]` on a new line at that
  header's opening column+2. Parameter brackets fit flat when possible; otherwise
  keep `Param :` together and break before SigExpr at bracket-opening-column+2.
- A `:where` expression fits flat when possible. Otherwise emit its base signature
  after `(`, then `:where` at c+2 and its vector at c+2 on the next line. In a
  broken sharing vector, first pair starts after `[`, subsequent pairs start at
  vector-opening-column+1. Keep each head/RHS pair together if it fits; otherwise
  break its RHS at vector-opening-column+3. Recursively format compound types.
- `(type T)`, `(type (M a))`, and manifest `(type ... = ...)` fit flat when
  possible. Otherwise keep `type` and the type head together if they fit, then
  put `= Type` at c+2; if that tail cannot fit, put Type at c+4 after a line
  containing `=`. Abstract long heads use the existing list fallback.
- `(struct Name : SigExpr)` uses the same header/ascription rule. For any header
  subgroup too wide to fit, use existing recursive list fallback rather than
  exceeding width except for indivisible tokens. Comments force appropriate
  breaks, retain their order/attachment, and do not count as operands. Closing
  delimiters follow the final item unless a comment forces a new line, then
  align at the opening column. Existing `decl`/value/type-body formatting remains.

The source examples above illustrate new body indentation; golden tests must
also cover long headers, sharing pairs, comments between header operands, empty
bodies, nested structs, and CRLF input. CST formatting does not require successful
name resolution and preserves valid-but-not-yet-resolved module syntax.

## 9. Conformance and implementation slices

All cases use the self-hosted compiler, then unchanged Core verification. Negative
cases assert the stated diagnostic substring **and** exact half-open byte Span
`(file, start, end)`. In the tables, a quoted source slice identifies that exact
occurrence in the stated added/replacement form; tests compute offsets from it,
not a hardcoded token index. Related locations do not replace the primary span.
Live obstacle assertions use root/retaining path/old TypeId, because obstacles
are not syntax diagnostics; source diagnostics separately retain their spans.

### 9.1 Positive cases

Use §3.2 as the fixture unless a case states otherwise.

| ID | Concrete case and required result |
| --- | --- |
| M-P1 | Compile §3.2; exported Ord matches IntOrd, Map constructors elaborate and Core verifies. |
| M-P2 | `IntMap.singleton` and `AliasMap.singleton` have identical normalized Map TypeIds; their global targets and entire emitted instance fragment agree (`applicative_alias_elaboration_eq`). |
| M-P3 | IntMap.Map and ReverseMap.Map are distinct, while both Key equations normalize to Int. |
| M-P4 | PublicMap exposes `Key = Int` and the IntMap.Map equation; OpaqueIntMap exposes only `Key = Int` and abstract Map. Inspect emitted Core: views add no declarations. |
| M-P5 | OptionBind specializes arity-one M to Option; `(OptionBind.and-then OptionBind.pure (Some 7))` evaluates to `Some 7`. No higher-kinded Core variable remains. |
| M-P6 | Outer.Inner.compare resolves with `Outer.Inner.T = Int`; inline `(sig (type T))` and `(OuterSig :where [Inner.T Int])` match the corresponding view. |
| M-P7 | In separate files a/b importing app.ordered, define M1/M2 from `(ordered.MakeMap ordered.IntOrd)`; link both: one Map declaration, one copy of each instance DefId, one initialization, requester-order-independent IDs. |
| M-P8 | Add transparent result annotation `: (MapSig :where [Key K.T])` to MakeMap: parametric checking succeeds; MakeHiddenMap's opaque result hides constructors. |
| M-P9 | Add two-parameter `MakePairOrd` from the fixture below. `(MakePairOrd IntOrd RevIntOrd)` is stable across aliases; swapping arguments changes canonical owner. |
| M-P10 | Retain `(IntMap.singleton 1 true)` as root `m`; change IntOrd.compare to reverse its arguments with the same decl: zero obstacles, one generation bump, `m` remains well typed. |
| M-P11 | C-c C-c replaces a documented define-struct and a documented define-functor in a batch, preserving siblings and absent incoming docs; incoming docs replace only their attached blocks. |
| M-P12 | Cold/warm cache, changed entry, upstream body/interface/layout edits, and removing one of two requesters all agree with fresh compilation; failed edits do not replace last-good artifacts. |
| M-P13 | Reader accepts every path in §2.1; formatter golden tests for §8 are idempotent; public completion/doc/eldoc omit hidden names and retain definition/application provenance. |
| M-P14 | Legacy non-module TypeIds and bootstrap fixed-point bytes are unchanged; every flattened CoreDef has exact minimal dependencies under Core verification. |

M-P9's additional fixture (in the same file, with the same imports):

```scheme
(define-functor (MakePairOrd [A : Ord] [B : Ord])
  (define-record T
    [first : A.T]
    [second : B.T])
  (decl compare : T -> T -> ord.Ordering)
  (define (compare x y)
    (let [first-order (A.compare (t-first x) (t-first y))]
      (if (ord.is-eq? first-order)
        (B.compare (t-second x) (t-second y))
        first-order))))
```

### 9.2 Negative and incompatible-update cases

| ID | Input/edit | Required diagnostic substring; primary source slice |
| --- | --- | --- |
| M-N1 | Add the mismatched value fixture below. | `type mismatch`; RHS `ReverseMap.empty` (canonical expected/actual Map owners in related detail). |
| M-N2 | Evaluate `OpaqueIntMap.Empty`. | `member is not exposed`; `OpaqueIntMap.Empty`. |
| M-N3 | Apply `IntMap.singleton` where a function requiring `OpaqueIntMap.Map Int` is expected. | `abstract type equation is not exposed`; the offending `IntMap.singleton` reference. Test normalization must not recover the equation from shared Core IDs. |
| M-N4 | In a decl use bare `OptionBind.M` as a proper type. | `type constructor arity mismatch`; `OptionBind.M` (expected 1, got 0). |
| M-N5 | Refine `(Ord :where [Missing Int])`. | `unknown signature type component`; `Missing`. |
| M-N6 | Refine `((Ord :where [T Int]) :where [T Int])`. | `cannot refine manifest type component`; second `T` (outer vector). |
| M-N7 | Refine `(Bind :where [M Int])`. | `type component arity mismatch`; vector head `M` (expected 1, got 0). |
| M-N8 | Refine `(Bind :where [(M a) (Pair a b)])`. | `unbound type parameter`; RHS `b`. |
| M-N9 | Apply `(MakeMap OptionBind)`. | `functor argument signature mismatch`; `OptionBind` (missing T, checked in requested component order). |
| M-N10 | Add `(define-struct A B)` and `(define-struct B A)` in that order. | `cyclic module dependency`; RHS `A` in the second form, with both related definitions. |
| M-N11 | Add `(define-sig IntOrd)` to the fixture. | `duplicate module name`; newly declared `IntOrd`. |
| M-N12 | Replace `(type T = Int)` with `(type T Int)`. | `expected = in manifest type equation`; `Int`. |
| M-N13 | Use `(define-struct Hidden :> MapSig IntMap)`. | `invalid keyword`; `:>`. |
| M-N14 | Use `(module app.Ordered)`. | `invalid module path`; `app.Ordered`. |
| M-N15 | Apply `(MakeMap (MakeMap IntOrd))`. | `expected module path argument`; whole inner `(MakeMap IntOrd)`. |
| M-N16 | Add unused Bad functor fixture below. | `member is not exposed`; `K.missing`, even with no application of Bad. |
| M-N17 | Apply `(MakePairOrd IntOrd)` using M-P9's fixture. | `functor argument count mismatch`; whole `(MakePairOrd IntOrd)` (expected 2, got 1). |
| M-N18 | Add nested `(define-sig Local)` in a structure. | `signature definitions are file-top-level only`; whole `(define-sig Local)`. |
| M-N19 | Add struct aliases `(type T = U)` and `(type U = T)` in that order. | `cyclic type equation`; RHS `T` in the second alias. |
| M-N20 | Match IntOrd against `(Ord :where [T String])`. | `manifest type equation mismatch`; `IntOrd` in `(define-struct BadOrd : (Ord :where [T String]) IntOrd)`. |
| M-N21 | Refine `(Ord :where [T])`. | `missing sharing equation right-hand side`; unmatched `T`. |
| M-N22 | Inject the same UInt64 for two different keys into the allocation test seam. | `nominal TypeId collision`; second allocating type name; no Core publication. |
| M-N23 | Retain root `m` as M-P10; change Entry fields from `Key v` to `Key v String`, updating singleton's body to `(Entry key value "")` while keeping its decl unchanged. | NeedsRepair containing `LiveValueObstacle` for `m`, its retaining path, and old Map TypeId; new TypeId differs, generation unchanged. Replacing/releasing m and fixing affected callers permits atomic retry. |
| M-N24 | Change a required value scheme while preserving the name. | `signature value scheme mismatch`; the implementation `compare` name in its decl, with requirement span related. Use IntOrd compare of type `T -> T -> Bool` against Ord. |
| M-N25 | Use `(type t)` in a signature. | `expected UpperCase type component name`; `t`. |

M-N1 and M-N16 additions (intentionally rejected, but lexically valid):

```scheme
(decl wrong : IntMap.Map Int)
(define wrong ReverseMap.empty)

(define-functor (Bad [K : Ord])
  (decl compare : K.T -> K.T -> ord.Ordering)
  (define compare K.missing))
```

M-N3's expected function type is
`Int -> Int -> OpaqueIntMap.Map Int`; test via expression ascription so its single
reference span is unambiguous. Additional focused tests must cover wrong namespace
paths, duplicate parameter binders, non-type sharing targets, abstract equations
used through aliases, mutually recursive template rejection, value restriction,
and hidden nested-member access with the same reason-plus-span discipline.

### 9.3 Sized implementation slices

| Slice | Deliverable and acceptance gate | Non-goals |
| --- | --- | --- |
| 1 | Self-hosted reader/AST/parser path/forms, formatter rules and goldens, live splice Kind/editor enclosing-form selection. M-P11/P13 lexical-format portion; M-N12–N15/N17–N18/N21/N25 parse portions. All legacy lexer/parser/formatter fixtures unchanged. | No type identity allocation or runtime module representation. |
| 2 | Signature normalization/matching, concrete/nested structs, aliases, sharing, transparent/opaque capability views, flattening and collision registry. M-P1/P4–P6/P14 without functors; M-N2–N8/N10–N14/N18–N22/N24. | No application cache or higher-order modules. |
| 3 | Definition-time parametric functor checking, ordered applications, SCC allocation, canonical cross-file fragment ownership, module-summary cache and invalidation. M-P2/P3/P7–P9/P12/P14; M-N1/N9/N15–N17/N22 plus hostile cache/visibility tests. | No generativity, Core extensions, or bootstrap-source migration. |
| 4 | Ord/MakeMap/MakeSet dogfood in non-bootstrap fixtures or optional modules, qualified metadata/completion/doc/inspection, compatible edits and repair through real REPL/server/Emacs paths. M-P10–P13 and M-N23; full matrix and unchanged bootstrap fixed point. | No balanced-map performance promises, macros, or first-class modules. |

Each slice is a focused verified checkpoint; grammar-only support must not claim
semantic support before its acceptance gate. Test language behavior through real
Gneiss source; reserve internal tests for allocation collision injection, exact
identity/dedup ownership, and cache invariants not observable at the surface.
No hand-built Core duplicate of surface tests is needed. Hostile Core tests keep
their existing trust-boundary coverage. Use RAII unique temp resources.

Before completing each implementation slice run `cargo test` and
`cargo clippy --all-targets -- -D warnings`; retain formal verification under the
formal contract's policy and existing fixed-point coverage. Inspect per-test
elapsed times (>2s debug or >0.25s release requires profiling or an explicit
coverage-based justification). Audit sequence slicing/concatenation in loops,
repeated subtree traversals, per-call constants, and duplicated branches. Use
ordered maps and builders and one boundary traversal for dependencies; the module
system must respect the same VM cost model as the existing compiler.
