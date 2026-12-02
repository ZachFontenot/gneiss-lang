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
#print axioms GneissCore.HasTypeVal_vec_canonical
#print axioms GneissCore.HasTypeVal_intMap_canonical
#print axioms GneissCore.HasTypeVal_strMap_canonical
#print axioms GneissCore.checkTy_adt_spec
#print axioms GneissCore.optionNone_typed
#print axioms GneissCore.optionSome_typed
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
