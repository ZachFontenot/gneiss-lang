import GneissCore.ModuleExamples
import GneissCore.Concurrency
import GneissCore.ConcurrencyExamples
import GneissCore.Perceus
import GneissCore.BytesView
import GneissCore.HeapSpec
import GneissCore.SoundnessExamples
import GneissCore.SubstitutionExamples
import GneissCore.Soundness
import GneissCore.PrimitiveTyping
import GneissCore.RuntimeFootprint
import GneissCore.OperationalExamples

-- Audit every exported theorem in the proof modules. Private helper dependencies
-- are included transitively in the exported theorem audits.

-- Syntax
#print axioms GneissCore.substTy_var
#print axioms GneissCore.substTy_prim
#print axioms GneissCore.substTy_id
#print axioms GneissCore.substTy_closed

-- Verify
#print axioms GneissCore.instantiate_sem
#print axioms GneissCore.ctorScheme_sem
#print axioms GneissCore.armLocals_sem
#print axioms GneissCore.optionExcept_ok
#print axioms GneissCore.verifyExpr_sound

-- Erasure
#print axioms GneissCore.erase_substExpr
#print axioms GneissCore.erase_substBinding
#print axioms GneissCore.erase_substArm

-- SemanticTyping
#print axioms GneissCore.list_forM_ok_iff
#print axioms GneissCore.checkTy_subst
#print axioms GneissCore.checkTy_closed
#print axioms GneissCore.substTy_congr
#print axioms GneissCore.substTy_comp
#print axioms GneissCore.substTy_of_closed
#print axioms GneissCore.substOfList_zip_map
#print axioms GneissCore.instantiateType_subst
#print axioms GneissCore.semInstantiate_closed_subst
#print axioms GneissCore.substOfList_zip_absent
#print axioms GneissCore.instantiateType_disjoint
#print axioms GneissCore.instantiateLocalType_subst
#print axioms GneissCore.lookup_substLocals
#print axioms GneissCore.semInstantiate_spec
#print axioms GneissCore.semInstantiate_local_subst
#print axioms GneissCore.checkTy_weaken
#print axioms GneissCore.substScheme_mono
#print axioms GneissCore.bindLocal_subst
#print axioms GneissCore.primSignature_closed
#print axioms GneissCore.TyClosedIn_arrows
#print axioms GneissCore.semCtorScheme_closed
#print axioms GneissCore.foldlM_map_state
#print axioms GneissCore.semArmLocals_subst
#print axioms GneissCore.exhaustive_substArms
#print axioms GneissCore.exhaustive_subst
#print axioms GneissCore.recLocalStep_subst
#print axioms GneissCore.recLocals_spec
#print axioms GneissCore.recLocals_subst
#print axioms GneissCore.SafeSubst.shadow
#print axioms GneissCore.instantiateLocalType_safe_subst
#print axioms GneissCore.semInstantiate_safe_subst
#print axioms GneissCore.extendVars_cons
#print axioms GneissCore.extendVars_scope
#print axioms GneissCore.extendVars_fresh
#print axioms GneissCore.extendVars_subset
#print axioms GneissCore.TyClosedIn_weaken
#print axioms GneissCore.LocalsClosed.weaken
#print axioms GneissCore.bindLocal_result
#print axioms GneissCore.LocalsClosed.bind
#print axioms GneissCore.lookup_local_mem
#print axioms GneissCore.LocalsClosed.lookup
#print axioms GneissCore.substLocals_shadow
#print axioms GneissCore.shadowTySubst_images
#print axioms GneissCore.foldlM_invariant
#print axioms GneissCore.recLocalStep_closed
#print axioms GneissCore.recLocals_closed
#print axioms GneissCore.semArmLocals_closed
#print axioms GneissCore.substScheme_empty
#print axioms GneissCore.substExpr_case
#print axioms GneissCore.HasType_subst

-- Footprint
#print axioms GneissCore.checkTy_footprint_transport
#print axioms GneissCore.HasType_def_footprint_transport
#print axioms GneissCore.TypeFootprint_transport
#print axioms GneissCore.substTy_usesType
#print axioms GneissCore.instantiateType_usesType
#print axioms GneissCore.semInstantiate_footprint_transport
#print axioms GneissCore.semCtorScheme_footprint_transport
#print axioms GneissCore.phantom_vector_type_footprint
#print axioms GneissCore.recLocals_footprint_transport
#print axioms GneissCore.exhaustive_footprint_transport
#print axioms GneissCore.semArmLocals_footprint_transport
#print axioms GneissCore.semArmEnv_footprint_transport
#print axioms GneissCore.SourceTypeFootprint_agreement
#print axioms GneissCore.lookup_mem
#print axioms GneissCore.bindLocal_within
#print axioms GneissCore.semInstantiate_result
#print axioms GneissCore.semInstantiate_within
#print axioms GneissCore.recLocals_within
#print axioms GneissCore.TypeFootprint_nominallyClosed
#print axioms GneissCore.arrows_within
#print axioms GneissCore.semCtorScheme_within
#print axioms GneissCore.HasType_resultWithin
#print axioms GneissCore.semArmLocals_within
#print axioms GneissCore.HasType_type_footprint_transport
#print axioms GneissCore.HasType_footprint_transport
#print axioms GneissCore.HasType_result_type_footprint

-- ValueTyping
#print axioms GneissCore.HasTypeEnv_empty
#print axioms GneissCore.HasTypeVal_global_transport

-- PrimitiveTyping
#print axioms GneissCore.checkTy_fun_iff
#print axioms GneissCore.checkTy_arrows_result
#print axioms GneissCore.HasType_result_checked
#print axioms GneissCore.HasTypeVal_result_checked
#print axioms GneissCore.HasTypeVal_int_canonical
#print axioms GneissCore.HasTypeVal_bool_canonical
#print axioms GneissCore.HasTypeVal_unit_canonical
#print axioms GneissCore.HasTypeVal_char_canonical
#print axioms GneissCore.HasTypeVal_string_canonical
#print axioms GneissCore.HasTypeVal_bytes_canonical
#print axioms GneissCore.HasTypeVal_vec_canonical
#print axioms GneissCore.HasTypeVal_intMap_canonical
#print axioms GneissCore.HasTypeVal_strMap_canonical
#print axioms GneissCore.checkTy_adt_spec
#print axioms GneissCore.optionNone_typed
#print axioms GneissCore.optionSome_typed
#print axioms GneissCore.HasTypeVal_option_canonical
#print axioms GneissCore.optionValue_typed
#print axioms GneissCore.resultOk_typed
#print axioms GneissCore.resultError_typed
#print axioms GneissCore.pairValue_typed
#print axioms GneissCore.HasTypeValues_of_zip
#print axioms GneissCore.substTy_arrows
#print axioms GneissCore.arrows_injective_of_length
#print axioms GneissCore.TypedPrimitiveCall_signature

-- RuntimeFootprint
#print axioms GneissCore.erase_usesDef
#print axioms GneissCore.eraseBinding_usesDef
#print axioms GneissCore.HasTypeVal_def_footprint_transport
#print axioms GneissCore.FootprintExample.old_code
#print axioms GneissCore.FootprintExample.no_source_types
#print axioms GneissCore.FootprintExample.new_code
#print axioms GneissCore.FootprintExample.old_value
#print axioms GneissCore.FootprintExample.new_value
#print axioms GneissCore.FootprintExample.unrelated_layout_and_signature_closure_transport

-- Soundness
#print axioms GneissCore.retainedValue_transport
#print axioms GneissCore.closure_application_generation_independent
#print axioms GneissCore.global_application_uses_active_generation

-- OperationalExamples
#print axioms GneissCore.remainder_overflow
#print axioms GneissCore.division_zero
#print axioms GneissCore.shift_count_first
#print axioms GneissCore.shift_invalid
#print axioms GneissCore.empty_utf8_interior_slice_traps
#print axioms GneissCore.invalid_unicode_scalar
#print axioms GneissCore.negative_vector_optional_index
#print axioms GneissCore.constructor_field_binding_order
#print axioms GneissCore.global_conditional_dispatch
#print axioms GneissCore.mutually_recursive_application
#print axioms GneissCore.empty_fold_returns_accumulator
#print axioms GneissCore.nullary_constructor_evaluation
#print axioms GneissCore.map_callback_order
#print axioms GneissCore.fold_callback_order
#print axioms GneissCore.generation_callback_indices

-- ValueSubstitution (Milestone 2B)
#print axioms GneissCore.shadow_images
#print axioms GneissCore.LocalsClosed.subst
#print axioms GneissCore.substBinding_id
#print axioms GneissCore.substBinding_ty
#print axioms GneissCore.substBinding_rhs
#print axioms GneissCore.subst_groupLocals
#print axioms GneissCore.groupLocals_closed
#print axioms GneissCore.HasTypeVal_subst_closed
#print axioms GneissCore.HasTypeEnv_subst_closed
#print axioms GneissCore.SafeSubst.of_closed_bindings
#print axioms GneissCore.substOfList_zip_checked
#print axioms GneissCore.HasTypeEnv_lookup_closed
#print axioms GneissCore.unscoped_capture_rejected
#print axioms GneissCore.unscoped_capture_locals_rejected

-- TypeRenaming (Milestone 2B)
#print axioms GneissCore.substOfList_rename_keys
#print axioms GneissCore.renameTy_instantiate
#print axioms GneissCore.checkTy_rename
#print axioms GneissCore.semInstantiate_rename
#print axioms GneissCore.extendVars_rename
#print axioms GneissCore.erase_renameExpr
#print axioms GneissCore.erase_renameBinding
#print axioms GneissCore.erase_renameArm
#print axioms GneissCore.lookup_renameLocals
#print axioms GneissCore.bindLocal_rename
#print axioms GneissCore.renameScheme_mono
#print axioms GneissCore.recLocalStep_rename
#print axioms GneissCore.recLocals_rename
#print axioms GneissCore.semArmLocals_rename
#print axioms GneissCore.exhaustive_renameArms
#print axioms GneissCore.exhaustive_rename
#print axioms GneissCore.HasType_rename

-- OpenSubstitution (Milestone 2B)
#print axioms GneissCore.BoundedSubst.shadow
#print axioms GneissCore.instantiateLocalType_bounded_subst
#print axioms GneissCore.semInstantiate_bounded_subst
#print axioms GneissCore.extendVars_bounded
#print axioms GneissCore.LocalsAbove.bind
#print axioms GneissCore.recLocalStep_above
#print axioms GneissCore.recLocals_above
#print axioms GneissCore.semArmLocals_above
#print axioms GneissCore.HasType_bounded_subst
#print axioms GneissCore.renameBinding_rhs
#print axioms GneissCore.renameBinding_ty
#print axioms GneissCore.renameBinding_id
#print axioms GneissCore.renameArm_body
#print axioms GneissCore.renameExpr_above
#print axioms GneissCore.LocalsClosed.rename
#print axioms GneissCore.renameLocals_above
#print axioms GneissCore.scopeCutoff_above
#print axioms GneissCore.freshSubst_bounded
#print axioms GneissCore.freshSubst_shift
#print axioms GneissCore.freshSubst_rename
#print axioms GneissCore.erase_freshenExpr
#print axioms GneissCore.HasType_fresh_subst
#print axioms GneissCore.freshenScheme_body
#print axioms GneissCore.captureSubst_images
#print axioms GneissCore.lookup_freshenLocals
#print axioms GneissCore.LocalsClosed.freshen
#print axioms GneissCore.freshenBinding_id
#print axioms GneissCore.freshenBinding_rhs
#print axioms GneissCore.freshenBinding_ty
#print axioms GneissCore.erase_freshenBinding
#print axioms GneissCore.rename_groupLocals
#print axioms GneissCore.freshen_groupLocals
#print axioms GneissCore.HasTypeVal_subst
#print axioms GneissCore.HasTypeVal_weaken
#print axioms GneissCore.HasTypeEnv_weaken
#print axioms GneissCore.HasTypeEnv_lookup
#print axioms GneissCore.HasTypeEnv_subst

-- StateTyping (Milestone 2B)
#print axioms GneissCore.init_state_typed
#print axioms GneissCore.terminal_value_typed

-- MachineProgress (Milestone 2B)
#print axioms GneissCore.lookup_mapped_schemes
#print axioms GneissCore.semCtorScheme_layout
#print axioms GneissCore.arrows_function_prefix_lt
#print axioms GneissCore.arrows_nominal_length
#print axioms GneissCore.typed_constructor_partial_arity
#print axioms GneissCore.typed_constructor_full_arity
#print axioms GneissCore.typed_recursive_body
#print axioms GneissCore.apply_progress
#print axioms GneissCore.eval_progress

-- PrimitiveSoundness (Milestone 2B)
#print axioms GneissCore.primStep_preservation
#print axioms GneissCore.primStep_progress

-- CaseProgress (Milestone 2B)
#print axioms GneissCore.case_select_progress
#print axioms GneissCore.case_frame_progress

-- AdministrativePreservation (Milestone 2B)
#print axioms GneissCore.preservation_functionReady
#print axioms GneissCore.preservation_argumentReady
#print axioms GneissCore.preservation_globalReady
#print axioms GneissCore.preservation_ifTrue
#print axioms GneissCore.preservation_ifFalse
#print axioms GneissCore.preservation_vectorDone
#print axioms GneissCore.preservation_vectorNext
#print axioms GneissCore.preservation_vectorReady
#print axioms GneissCore.preservation_mapDone
#print axioms GneissCore.preservation_mapNext
#print axioms GneissCore.preservation_mapReady
#print axioms GneissCore.preservation_scanStart
#print axioms GneissCore.preservation_scanNext
#print axioms GneissCore.preservation_scanDone
#print axioms GneissCore.preservation_scanReady
#print axioms GneissCore.progress_scanReady
#print axioms GneissCore.preservation_foldDone
#print axioms GneissCore.preservation_foldNext
#print axioms GneissCore.preservation_foldFunctionReady
#print axioms GneissCore.preservation_foldReady
#print axioms GneissCore.preservation_generateDone
#print axioms GneissCore.preservation_generateNext
#print axioms GneissCore.preservation_generateReady
#print axioms GneissCore.erase_caseExpr
#print axioms GneissCore.HasTypeEnv.total
#print axioms GneissCore.HasTypeEnv.capture
#print axioms GneissCore.preservation_literal
#print axioms GneissCore.preservation_lambda
#print axioms GneissCore.preservation_application
#print axioms GneissCore.preservation_conditional
#print axioms GneissCore.preservation_vectorLiteral
#print axioms GneissCore.preservation_caseExpr
#print axioms GneissCore.progress_vector
#print axioms GneissCore.progress_scanValues
#print axioms GneissCore.progress_mapValues
#print axioms GneissCore.progress_foldValues
#print axioms GneissCore.progress_generateValues
#print axioms GneissCore.preservation_mapStart
#print axioms GneissCore.preservation_foldStart
#print axioms GneissCore.preservation_generateStart
#print axioms GneissCore.preservation_primitiveValue

-- ApplicationPreservation (Milestone 2B)
#print axioms GneissCore.WellFormedTypes.wellScoped
#print axioms GneissCore.WellTypedGeneration.globals_closed
#print axioms GneissCore.HasTypeEnv.cons
#print axioms GneissCore.preservation_applyClosure
#print axioms GneissCore.arrows_append
#print axioms GneissCore.typed_zip_snoc
#print axioms GneissCore.arrowArity_subst_le
#print axioms GneissCore.arrowArity_arrows
#print axioms GneissCore.fun_of_arrowArity_pos
#print axioms GneissCore.preservation_applyPrimitiveFull
#print axioms GneissCore.preservation_applyPrimitivePartial
#print axioms GneissCore.substOfList_zip_self
#print axioms GneissCore.semCtorScheme_instantiated
#print axioms GneissCore.preservation_applyConstructorPartial
#print axioms GneissCore.preservation_applyConstructorFull
#print axioms GneissCore.HasTypeCode.constructor
#print axioms GneissCore.HasTypeCode.primitive
#print axioms GneissCore.preservation_constructorNullary
#print axioms GneissCore.preservation_constructorFunction
#print axioms GneissCore.preservation_primitiveNullary
#print axioms GneissCore.preservation_primitiveFunction
#print axioms GneissCore.GenTable.lookup_schemes
#print axioms GneissCore.HasTypeCode.global
#print axioms GneissCore.preservation_globalFunction

-- GlobalPreservation (Milestone 2B)
#print axioms GneissCore.global_entry_code
#print axioms GneissCore.preservation_applyGlobal
#print axioms GneissCore.preservation_globalConstant
#print axioms GneissCore.preservation_localVar

-- RecursivePreservation (Milestone 2B)
#print axioms GneissCore.HasTypeEnv.group
#print axioms GneissCore.LocalsClosed.group
#print axioms GneissCore.recursiveEnv_source
#print axioms GneissCore.recursiveBody_source
#print axioms GneissCore.recursive_group_values
#print axioms GneissCore.preservation_applyRecursive

-- LetPreservation (Milestone 2B)
#print axioms GneissCore.bindLocal_fresh
#print axioms GneissCore.lookup_cons_none
#print axioms GneissCore.recLocalStep_shape
#print axioms GneissCore.recLocalFold_shape
#print axioms GneissCore.HasTypeEnv.polyGroup
#print axioms GneissCore.extendVars_outer_subset
#print axioms GneissCore.extendVars_reorder
#print axioms GneissCore.preservation_letExpr
#print axioms GneissCore.preservation_letReady
#print axioms GneissCore.preservation_letRec

-- CasePreservation (Milestone 2B)
#print axioms GneissCore.preservation_caseSelected
#print axioms GneissCore.preservation_caseDefault

-- RuntimeFootprint (Milestone 2B)
#print axioms GneissCore.FootprintedValue.transport
#print axioms GneissCore.live_update_preservation
#print axioms GneissCore.CompatibleUpdate.type_agreement
#print axioms GneissCore.CompatibleUpdate.def_agreement
#print axioms GneissCore.FootprintExample.unrelated_update_compatible
#print axioms GneissCore.FootprintExample.simultaneous_layout_and_global_update
#print axioms GneissCore.FootprintExample.retained_constructor_typed
#print axioms GneissCore.FootprintExample.referenced_constructor_field_change_rejected
#print axioms GneissCore.FootprintExample.retained_global_typed
#print axioms GneissCore.FootprintExample.referenced_global_scheme_change_rejected
#print axioms GneissCore.FootprintExample.retained_empty_vector_typed
#print axioms GneissCore.FootprintExample.retained_empty_map_typed
#print axioms GneissCore.FootprintExample.empty_vector_element_layout_change_rejected
#print axioms GneissCore.FootprintExample.empty_map_element_layout_change_rejected
#print axioms GneissCore.HasTypeVal.footprinted_all
#print axioms GneissCore.CompatibleUpdate.refl

-- Soundness (Milestone 2B)
#print axioms GneissCore.progress
#print axioms GneissCore.preservation
#print axioms GneissCore.preservation_steps
#print axioms GneissCore.type_safety
#print axioms GneissCore.verified_expression_type_safety

-- SoundnessExamples (Milestone 2B)
#print axioms GneissCore.fallback_example_typed
#print axioms GneissCore.fallback_case_execution
#print axioms GneissCore.selected_arm_with_fallback

-- SubstitutionExamples (Milestone 2B)
#print axioms GneissCore.SubstitutionExample.identity_source_typed
#print axioms GneissCore.SubstitutionExample.identity_value_generic
#print axioms GneissCore.SubstitutionExample.retained_identity_two_instances
#print axioms GneissCore.SubstitutionExample.open_instance_avoids_nested_capture

-- Slab accounting, free-list integrity and reachable handle stability
#print axioms GneissCore.HeapSpec.empty_wf
#print axioms GneissCore.HeapSpec.empty_accounted
#print axioms GneissCore.HeapSpec.alloc_wf
#print axioms GneissCore.HeapSpec.alloc_accounted
#print axioms GneissCore.HeapSpec.trimTrailing_wf
#print axioms GneissCore.HeapSpec.trimTrailing_accounted
#print axioms GneissCore.HeapSpec.collect_wf
#print axioms GneissCore.HeapSpec.collect_accounted
#print axioms GneissCore.HeapSpec.collect_preserves_reachable

-- Binary construction accepts exactly unsigned byte values.
#print axioms GneissCore.bytes_singleton_in_range
#print axioms GneissCore.bytes_singleton_out_of_range

-- Byte views preserve their contents and release oversized backing buffers.
#print axioms GneissCore.bytes_slice_refinement
#print axioms GneissCore.bytes_compact_refinement
#print axioms GneissCore.BytesView.compact_wf
#print axioms GneissCore.BytesView.compact_viewBytes
#print axioms GneissCore.BytesView.compact_tight
#print axioms GneissCore.BytesView.slice_wf
#print axioms GneissCore.BytesView.slice_viewBytes
#print axioms GneissCore.BytesView.slice_small_tight
#print axioms GneissCore.BytesView.slice_shared

-- Value restriction preserves non-expansiveness across substitution and rejects
-- polymorphic bindings of expansive primitive applications.
#print axioms GneissCore.isNonExpansive_substExpr
#print axioms GneissCore.polymorphic_expansive_prim_app_rejected

-- Static ML modules
#print axioms GneissCore.Modules.canonicalPath_alias
#print axioms GneissCore.Modules.applicative_alias_eq
#print axioms GneissCore.Modules.applicative_canonical_eq
#print axioms GneissCore.Modules.applicative_distinct_args_ne
#print axioms GneissCore.Modules.nominal_layout_change_ne
#print axioms GneissCore.Modules.sigSub_refl
#print axioms GneissCore.Modules.sigSub_trans
#print axioms GneissCore.Modules.opaque_sealing_hides_rep
#print axioms GneissCore.Modules.transparent_ascription_preserves_eq
#print axioms GneissCore.Modules.where_refinement_preserves_eq
#print axioms GneissCore.Modules.where_refinement_other_type
#print axioms GneissCore.Modules.typeConstructor_wrong_arity
#print axioms GneissCore.Modules.componentSub_hides_rep
#print axioms GneissCore.Modules.sigSub_structure
#print axioms GneissCore.Modules.opaque_signature_hides_rep
#print axioms GneissCore.Modules.transparentSignature_type_names
#print axioms GneissCore.Modules.transparentSignature_value_exports
#print axioms GneissCore.Modules.dependencyRefs_type_exact
#print axioms GneissCore.Modules.dependencyRefs_def_exact
#print axioms GneissCore.Modules.elaborate_definition_dependencies
#print axioms GneissCore.Modules.applicative_alias_elaboration_eq
#print axioms GneissCore.Modules.sealing_erases
#print axioms GneissCore.Modules.elaborate_globals
#print axioms GneissCore.Modules.elaborate_sound
#print axioms GneissCore.Modules.value_body_edit_compatible
#print axioms GneissCore.Modules.functor_argument_body_edit_preservation
#print axioms GneissCore.Modules.functor_instance_live_update_preservation
#print axioms GneissCore.Modules.functor_layout_change_rejected
#print axioms GneissCore.Modules.Examples.makeMap_alias_identity
#print axioms GneissCore.Modules.Examples.makeMap_distinct_orderings
#print axioms GneissCore.Modules.Examples.ord_where_int
#print axioms GneissCore.Modules.Examples.sealed_map_hides_constructors
#print axioms GneissCore.Modules.Examples.bind_option_refinement
#print axioms GneissCore.Modules.Examples.option_component_applied
#print axioms GneissCore.Modules.Examples.option_component_rejects_zero_arguments
#print axioms GneissCore.Modules.Examples.retained_map_typed
#print axioms GneissCore.Modules.Examples.map_types_well_formed
#print axioms GneissCore.Modules.Examples.comparator_body_typed
#print axioms GneissCore.Modules.Examples.comparator_generation_well_typed
#print axioms GneissCore.Modules.Examples.comparator_edit_compatible
#print axioms GneissCore.Modules.Examples.comparator_edit_preserves_map
#print axioms GneissCore.Modules.Examples.map_layout_change_rejected
#print axioms GneissCore.Modules.Examples.map_reallocation_requires_repair
#print axioms GneissCore.Modules.Examples.elaborated_map_types
#print axioms GneissCore.Modules.Examples.elaborated_compare_schemes
#print axioms GneissCore.Modules.Examples.elaborated_body_edit_preserves_map
#print axioms GneissCore.Modules.Examples.elaborated_alias_instance_same
#print axioms GneissCore.Modules.Examples.intOrd_matches_ord
#print axioms GneissCore.Modules.Examples.module_program_well_typed
#print axioms GneissCore.Modules.Examples.elaborated_generation_well_typed
#print axioms GneissCore.Modules.Examples.initial_module_program_verifies
#print axioms GneissCore.Modules.Examples.edited_module_program_verifies
#print axioms GneissCore.Modules.Examples.sealed_expression_hides_map

-- Structured concurrency and worker isolation
#print axioms GneissCore.Concurrency.forest_acyclic
#print axioms GneissCore.Concurrency.step_preserves_wf
#print axioms GneissCore.Concurrency.steps_preserves_wf
#print axioms GneissCore.Concurrency.allocation_monotone
#print axioms GneissCore.Concurrency.cancel_monotone
#print axioms GneissCore.Concurrency.done_fiber_irreversible
#print axioms GneissCore.Concurrency.closed_switch_cannot_fork
#print axioms GneissCore.Concurrency.open_switch_fork_step
#print axioms GneissCore.Concurrency.cancel_propagates_to_subtree
#print axioms GneissCore.Concurrency.root_cancel_terminates_blocked_waiters
#print axioms GneissCore.Concurrency.close_switch_no_orphans
#print axioms GneissCore.Concurrency.trap_isolated_to_switch
#print axioms GneissCore.Concurrency.live_fiber_values_reachable
#print axioms GneissCore.Concurrency.channel_values_reachable
#print axioms GneissCore.Concurrency.hook_values_reachable
#print axioms GneissCore.Concurrency.copy_rejects_local_switch
#print axioms GneissCore.Concurrency.relocated_slot
#print axioms GneissCore.Concurrency.copy_pure_value_preserves_typing_and_disjoint_heap
#print axioms GneissCore.Concurrency.Examples.producer_consumer
#print axioms GneissCore.Concurrency.Examples.trap_cleanup
#print axioms GneissCore.Concurrency.Examples.escaped_fork_rejected
#print axioms GneissCore.Concurrency.Examples.bytes_copy

-- Perceus ownership, reuse, trap landing and lifted recursive groups
#print axioms GneissCore.Perceus.live_positive
#print axioms GneissCore.Perceus.reuse_unique_sound
#print axioms GneissCore.Perceus.borrowCheck_sound
#print axioms GneissCore.Perceus.storeWF_preserved
#print axioms GneissCore.Perceus.rc_erasure_equivalence
#print axioms GneissCore.Perceus.eval_no_leaks
#print axioms GneissCore.Perceus.letRec_acyclic
#print axioms GneissCore.Perceus.letRec_preserves_semantics
#print axioms GneissCore.Perceus.example_unique_reuse
#print axioms GneissCore.Perceus.example_trap_no_leak
#print axioms GneissCore.Perceus.example_shared_immortal_not_reused
