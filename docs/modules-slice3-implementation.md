# Slice 3 implementation boundary

Applicative functors follow `modules-contract.md` §§4–6. Definitions are checked
in declaration order subject to the module DAG, including unused templates.
Parameter abstract constructors are rigid and retain their declared arities;
validation artifacts never appear in published Core. Applications check ordered,
saturated arguments against their public views before consulting instance reuse.

The canonical instance key is the complete `E(Apply(root, arguments))`. Internal
value names use `@static-module/<hex key>.<member>` and nested concrete owners
include `Member` in the encoded key. No requester path participates in identity.
Linked fragments are emitted once, prerequisite first. Cached file summaries keep
public views and defining environments; any changed imported source invalidates
consumers, and failed inference never replaces the last successful cache.

Acceptance is owned by `modules_slice3` for real-source admission, verification,
execution and cache edits, `modules_identity` for exact encoding/collision seams,
and the existing bootstrap and formatting gates for Stage 0 compatibility.
Every negative fixture checks both its diagnostic reason and exact byte span.

## Checking and publication

`module_dependencies` owns the module DAG reference summaries; `module_functor`
owns ordered parameter-scope checks and rigid checking witnesses.
`module_instances` compares specialized definitions once at the link boundary.
The existing resolver/inference pipeline checks temporary parameter and template
scopes, retains their inferred artifacts in its transaction, and removes checking
scopes before publication and public metadata. Required parameter values provide
schemes, never executable implementations. Abstract parameter types have one
unspellable witness constructor so exhaustiveness cannot treat them as empty.

Value and constructor selections carry the demand's capability scheme even when
another requester supplied the shared runtime implementation. Argument matching
and view reconstruction happen before implementation deduplication. Comparison
keys erase capabilities only after admission; source checking retains them.

## Performance and coverage

The existing deterministic instruction-count test caught and prevents propagation
of empty-structure visibility sentinels through all ancestor views. Sentinels live
only at lexical roots. At 32/128 nested empty structures, the checked implementation
used 154,571/731,819 VM instructions; signature and dependency traversals also
retain their existing scaling assertions.

Slice 3 surface tests share one frontend initialization (about 2.5–2.8 seconds
in the debug test profile). Ordinary candidate compilations measured about
2–180 milliseconds. Deliberate fresh-frontend comparisons exceed the two-second
review signal because they construct independent resolver/inference caches for
body, signature, layout, requester-removal and hostile-visibility cases. They
own cold/warm parity; they do not duplicate bootstrap fixed-point coverage.

A public instance view also retains capabilities in nominal constructor layouts.
If an argument hides an equation used by a nominal field, the instance's public
nominal type receives a static capability that erases to the same allocated
TypeId. A single reverse dependency graph propagates the exact hidden-equation
set through local and nested nominal layouts. The capability key includes that
set, so another view of the same canonical owner cannot recover a hidden field
by matching through a more revealing constructor path. Constructors remain
available through the requesting view with its protected field/result schemes.
The pattern compiler enumerates erased layouts only after capability-aware type
checking. Public and sealed-argument demands therefore share runtime fragments
without necessarily admitting direct surface assignments between their Map views.

Parameter shadowing masks outer module members before installing the parameter
interface. Imported signature witnesses retain their original source spans.
