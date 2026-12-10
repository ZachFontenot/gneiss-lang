# Static ML modules: formal contract

This slice models static modules above the existing System F Core. It changes no
Core syntax or runtime representation. The Lean sources use only Lean's standard
library; exported theorems are audited in `GneissCore/Audit.lean`.

## Identity and scope

A canonical module path is a named root, a nested member path, or an applicative
path `F(P)`. Aliases normalize to the target path. A nominal allocation key
contains the canonical owning path, local type name, and canonical constructor
layout. For a functor instance the owner includes **both** the functor and argument
paths. `IntOrd.t = Int` and `RevIntOrd.t = Int` do not identify those modules:
`MakeMap(IntOrd).Map` and `MakeMap(RevIntOrd).Map` have different identities.
`IntOrdAlias = IntOrd` preserves identity through functor application.

Core identities remain `UInt64`. Collision freedom is a checked condition on the
finite allocation domain, not an axiom claiming an injection from infinitely many
paths into 64 bits. Allocation failure/collision must prevent publication.
Canonical layout includes ordered constructors and their ordered field types;
changing it changes the allocation key. The model does not verify a hash function.

## Static interfaces

Signatures describe fixed-arity type constructors, value schemes, nested
structures, and functor interfaces. A parameterized component such as `(type
(m a))` is an arity-one first-order constructor: it is applied before reaching
Core and is never a higher-kinded Core variable. Manifest components expose a
type equation; abstract components withhold that equation and constructor access.
`:where` replaces one abstract component with a manifest constructor of the same
arity, leaving other components unchanged.

Signature matching supports width restriction and hiding manifest equations.
Transparent ascription keeps implementation equations available; opaque sealing
restricts external observations to the exported signature. These are static
access controls, not removal of constructor metadata from the trusted Core table.

## Elaboration and live updates

Elaboration flattens module declarations into the unchanged `CoreProgram`.
Module aliases and interface views do not allocate duplicate runtime declarations.
Applicative applications use canonical instance paths. Value implementations are
explicitly typed Core terms; this slice does not formalize parsing or HM inference.
The semantic target is the existing `HasType` and `WellTypedGeneration`, which are
the premises of `type_safety`. Exact dependencies remain an obligation at the
existing independent Core verification boundary.

A compatible implementation edit preserves the type table and referenced global
schemes while allowing bodies to change. More general unrelated edits preserve
only the retained value's transitive nominal/source footprint and referenced
schemes. The proof must construct `CompatibleUpdate` before invoking the existing
`live_update_preservation`. Changing a retained nominal layout, or removing its
old identity after allocating a new layout, fails that condition. Coexistence of
old and new layouts is not a compatible replacement under one identity.

## Proof inventory

Names in the first two groups are in `GneissCore.Modules`; example names are in
`GneissCore.Modules.Examples`. All appear in the axiom audit.

| Theorem(s) | Checked claim |
| --- | --- |
| `canonicalPath_alias` | Alias normalization preserves canonical paths. |
| `applicative_alias_eq`, `applicative_canonical_eq` | Equal canonical arguments produce equal allocated instance identities. |
| `applicative_distinct_args_ne` | Distinct admitted argument paths produce distinct nominal identities. |
| `nominal_layout_change_ne` | Different admitted layouts have distinct allocations. |
| `sigSub_refl`, `sigSub_trans` | Signature matching is a preorder. |
| `componentSub_hides_rep`, `sigSub_structure` | Manifest hiding and width/nested signature matching. |
| `opaque_sealing_hides_rep`, `opaque_signature_hides_rep` | Abstract sealed views expose neither equations nor constructors. |
| `transparent_ascription_preserves_eq` | Transparent component views retain representation equations. |
| `transparentSignature_type_names`, `transparentSignature_value_exports` | Transparent projection restricts exported names. |
| `where_refinement_preserves_eq`, `where_refinement_other_type` | Refinement exposes the exact equation and leaves other type lookups unchanged. |
| `typeConstructor_wrong_arity` | Incorrect constructor application arity is rejected. |
| `dependencyRefs_type_exact`, `dependencyRefs_def_exact` | Emitted dependency membership equals collected use membership. |
| `elaborate_definition_dependencies` | Admitted definitions emit successful dependency results. |
| `applicative_alias_elaboration_eq` | Alias arguments preserve the entire lowered fragment. |
| `sealing_erases` | Sealing changes no emitted runtime declaration. |
| `elaborate_globals` | Lowered generation schemes equal source declaration schemes. |
| `elaborate_sound` | Source admission derives existing `WellTypedGeneration`. |
| `value_body_edit_compatible` | Body edits preserving metadata derive `CompatibleUpdate`. |
| `functor_argument_body_edit_preservation` | Such elaborated edits derive compatibility and retained-value typing together. |
| `functor_instance_live_update_preservation` | Footprint-compatible elaborated updates invoke Core live preservation. |
| `functor_layout_change_rejected` | A changed or removed retained nominal declaration is incompatible. |

| Concrete example theorem(s) | Acceptance case |
| --- | --- |
| `makeMap_alias_identity`, `makeMap_distinct_orderings` | Alias equality and IntOrd/RevIntOrd inequality with a concrete finite allocation. |
| `ord_where_int`, `intOrd_matches_ord` | Int realization refines and matches Ord. |
| `sealed_map_hides_constructors`, `sealed_expression_hides_map` | Opaque Map view hides representation and constructor access. |
| `bind_option_refinement`, `option_component_applied`, `option_component_rejects_zero_arguments` | Arity-one Option realization, application, and wrong-arity rejection. |
| `retained_map_typed`, `map_types_well_formed` | Concrete map values and constructor tables satisfy Core judgments. |
| `comparator_body_typed`, `comparator_generation_well_typed` | Replaceable comparison implementations inhabit the required Core scheme. |
| `comparator_edit_compatible`, `comparator_edit_preserves_map` | Comparator body replacement preserves a retained Map. |
| `map_layout_change_rejected`, `map_reallocation_requires_repair` | Both hostile same-ID replacement and removal of the old ID require repair. |
| `elaborated_map_types`, `elaborated_compare_schemes` | The actual module program emits the demonstrated metadata. |
| `elaborated_body_edit_preserves_map`, `elaborated_alias_instance_same` | End-to-end elaboration preserves retained typing and alias application equality. |
| `module_program_well_typed`, `elaborated_generation_well_typed` | The concrete source admission premises are inhabited and derive generation typing. |
| `initial_module_program_verifies`, `edited_module_program_verifies` | Both concrete generations pass the existing executable Core verifier. |

## Precise proof boundary

This is a **resolved, explicitly typed static module calculus**, not a proof of a
surface parser, HM inference, name resolution, or a compiler implementation.
`ModuleRef` carries a resolved path and signature; the linker must establish that
signature against its target. Functor bodies and resolved value templates are
pure Lean functions of canonical paths/allocation, permitting static
specialization. Functor signature matching is invariant in this first calculus.
Value schemes and manifest equations enter in normalized Core form; normalization
and confluence of a future surface type-expression language are not asserted.
The `Ord` examples therefore show the interface after realization at `Int`.

`BodyTyped` checks actual Core value typing, successful dependency collection,
manifest-template scoping, normalized nominal parameters, and membership in the
collision-free allocation universe. `ModuleTyped` checks application arguments
and signature views. `WellTypedModProg` additionally requires well-formed global
nominal declarations and unique module/definition names. `elaborate_sound` proves
the actual `WellTypedGeneration` conclusion by induction over source declaration
membership. It does not assume that conclusion as its premise. This is the
semantic target used by `type_safety`; the existing code does not in fact define a
`WellTypedProgram` declaration despite the older contract's terminology.

Dependency collection uses the existing `recordType` and `expressionUses`
traversals, deduplicating their exact nominal/global references and recording the
expected global schemes. The dependency theorems establish membership equality
and rule out the failure fallback for admitted programs. The independent
`verifyProgram` gate remains necessary for all publication checks, including its
depth bounds, value restriction and top-level cycle policy. A universal theorem
that every semantically admitted module program passes that executable gate is
not claimed. Concrete examples exercise that gate separately.

Opaque sealing is a theorem about the static `Exposes` capability judgment. Core
keeps private constructors to execute implementation code; Core itself does not
enforce surface access control. Transparent projection retains implementation
equations only for requested type names, projects nested structures, and exports
only the requested values and constructors. The model makes no runtime
parametricity claim or claim about arbitrary hostile Core clients.

The comparison functions in the examples are tiny replaceable implementations
with the proper curried scheme. Ordering laws and balanced-map algorithms are
outside this type-identity proof. Both argument modules realize `t = Int`; their
canonical paths, and hence their map identities, differ.

## Verification policy

Build with `lake --dir formal build`, then run
`GNEISS_REQUIRE_FORMAL=1 cargo test --test formal_parity`. Every exported theorem
is included in `Audit.lean`; permitted dependencies are only `propext`,
`Classical.choice`, and `Quot.sound` (or no axioms). Kernel reduction, rather than
`native_decide`, checks the concrete examples.

The full Rust suite and Clippy are also required by the repository workflow.
No compiler/runtime files or existing test coverage are changed by this slice.
The pre-existing bootstrap, compiler-graph and server tests above the two-second
debug review signal retain their existing distinct coverage owners; the formal
slice introduces no new runtime benchmark or Rust test cost.
