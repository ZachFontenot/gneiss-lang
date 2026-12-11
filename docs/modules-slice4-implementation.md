# Slice 4 implementation boundary

Slice 4 implements `modules-contract.md` §7 without changing the frozen seed,
Core schema, verifier or runtime. The public module capability view is the
source of truth for live expression admission and qualified editor queries.
Sealed constructor names and hidden type equations must not be recoverable from
private Core layouts through completion, symbol description or eldoc.

Qualified completion traverses public structures and offers immediate members;
a trailing dot is accepted only as a completion prefix. Metadata retains source
aliases, canonical readable owners, documentation and definition/application
locations. Heap inspection may show private runtime representation, together
with nominal identity and revision provenance.

Acceptance uses real self-hosted compilation and live publication: a compatible
functor argument body edit preserves a retained instance root and dispatches new
global calls; a functor nominal layout change blocks publication with the old
root's retaining path until an atomic repair. Documented structure/functor batch
replacement preserves unrelated siblings and absent incoming documentation.
The non-bootstrap `examples/modules/` program demonstrates reusable orderings,
map/set functors and opaque sharing views, with explicit declarations.

Coverage belongs to `modules_slice4` (live/protocol/CLI dogfood), the REPL
completion unit test (input bounds and candidate filtering), and Emacs ERT
(CAPF, eldoc and xref qualified paths). Existing bootstrap fixed-point, module
identity/cache and hostile Core suites retain their ownership.

## Retained roots and metadata

The internal compiler eval response carries `static-scheme` and rendered `static-type` beside erased Core.
`LiveRoot` retains that compiler-owned scheme independently of its runtime
`CoreType`; subsequent eval and repair replacement return it to the compiler.
This preserves sealed capabilities across binding, compatible publication and
migration. The external Core decoder remains restricted to ordinary hexadecimal
TypeIds. The private static-scheme decoder additionally accepts capability IDs;
root substitution and independent Core verification still check every expression
against the actual retained runtime types before execution. Eval, root listings
and named-root inspection use the public static type text. Source `type-at`
queries at module member selections likewise use the public parametric scheme
rather than reconstructing hidden equations from erased Core.

Public module descriptors carry readable canonical names, capability-aware type
text, kinds, source spans and documentation. Source enrichment scans each module
once. Constructor and nominal owner display in heap inspection is readable, and
root inspection includes `created-gen` and `origin-revision` alongside its
`type-id`. These provenance fields are absent (`nil`) for a heap inspection
without an explicitly selected named root.
