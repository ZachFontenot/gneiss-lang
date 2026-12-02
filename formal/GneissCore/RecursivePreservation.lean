import GneissCore.ApplicationPreservation

namespace GneissCore

/-- Folding a recursive group adds matching monomorphic local/value entries. -/
theorem HasTypeEnv.group {group : List ErasedRecBinding}
    (environmentTyped : HasTypeEnv T G vs environment locals)
    (each : ∀ binding ∈ bindings,
      HasTypeVal T G vs (.recClosure binding.id group captures) binding.ty) :
    HasTypeEnv T G vs
      (bindings.foldl (fun env binding =>
        (binding.id, .recClosure binding.id group captures) :: env) environment)
      (groupLocals bindings locals) := by
  induction bindings generalizing environment locals with
  | nil => exact environmentTyped
  | cons binding bindings ih =>
    apply ih
    · exact environmentTyped.cons (scheme := .mono _) (each binding (by simp))
    · intro member mem
      exact each member (by simp [mem])

theorem LocalsClosed.group (closed : LocalsClosed vs locals)
    (each : ∀ binding ∈ bindings, TyClosedIn vs binding.ty) :
    LocalsClosed vs (groupLocals bindings locals) :=
  groupLocals_closed closed each

/-- Reconstructing the erased group preserves source binding order. -/
theorem recursiveEnv_source (bindings : List CoreRecBinding) (captures : RuntimeEnv) :
    recursiveEnv (bindings.map eraseBinding) captures =
      bindings.foldl (fun env binding =>
        (binding.id, .recClosure binding.id (bindings.map eraseBinding) captures) :: env) captures := by
  simp only [recursiveEnv, List.foldl_map]
  congr 1
  funext environment binding
  cases binding
  simp [eraseBinding, CoreRecBinding.id]

/-- Unique recursive identities make the selected source witness agree exactly
    with the runtime group lookup, including its lambda binder and body. -/
theorem recursiveBody_source (bindings : List CoreRecBinding)
    (unique : (bindings.map CoreRecBinding.id).Nodup)
    (member : binding ∈ bindings) :
    recursiveBody (bindings.map eraseBinding) binding.id = some (erase binding.rhs) := by
  induction bindings with
  | nil => simp at member
  | cons first rest ih =>
    simp only [List.map_cons, List.nodup_cons] at unique
    rcases List.mem_cons.mp member with rfl | member
    · cases binding
      simp [recursiveBody, eraseBinding, CoreRecBinding.id, CoreRecBinding.rhs]
    · have different : first.id ≠ binding.id := by
        intro same
        exact unique.1 (same ▸ List.mem_map.mpr ⟨binding, member, rfl⟩)
      have tail := ih unique.2 member
      cases first with
      | mk firstId firstType firstBody =>
        have neg : (firstId == binding.id) = false := beq_eq_false_iff_ne.mpr different
        simpa only [recursiveBody, List.map_cons, eraseBinding, List.find?_cons, neg,
          Bool.false_eq_true, ↓reduceIte] using tail

/-- The finite source group provides a generic type witness for every sibling
    closure; this does not construct a cyclic inductive runtime value. -/
theorem recursive_group_values
    (scopeValid : LocalsClosed vs locals)
    (code : ∀ binding ∈ bindings,
      HasType T G (groupLocals bindings locals) vs binding.rhs binding.ty)
    (lambdas : ∀ binding ∈ bindings, ∃ param a body, binding.rhs = .lam param a body)
    (unique : (bindings.map CoreRecBinding.id).Nodup)
    (fresh : ∀ binding ∈ bindings, lookup binding.id locals = none)
    (total : ∀ localId scheme, lookup localId locals = some scheme →
      ∃ value, lookup localId captures = some value)
    (captureTyped : ∀ localId scheme value, lookup localId locals = some scheme →
      lookup localId captures = some value → HasTypeVal T G (scheme.vars ++ vs) value scheme.body)
    (member : binding ∈ bindings) :
    HasTypeVal T G vs (.recClosure binding.id (bindings.map eraseBinding) captures) binding.ty := by
  obtain ⟨param, a, body, rhsEqual⟩ := lambdas binding member
  have typed := code binding member
  rw [rhsEqual] at typed
  have lambdaShape (ty : CoreType)
      (h : HasType T G (groupLocals bindings locals) vs (.lam param a body) ty) :
      ∃ b, ty = .fun a b := by cases h; exact ⟨_, rfl⟩
  have shape := lambdaShape binding.ty typed
  obtain ⟨b, shape⟩ := shape
  rw [shape]
  exact .recClosure scopeValid code lambdas unique fresh total captureTyped member rfl shape

/-- Recursive application reconstructs siblings with their checked source
    signatures before binding the already evaluated argument. -/
theorem preservation_applyRecursive
    (typed : HasTypeState T generation (.apply (.recClosure selected group captures) argument k) result)
    (selectedBody : recursiveBody group selected = some (.lam param body)) :
    HasTypeState T generation (.eval body ((param, argument) :: recursiveEnv group captures) k) result := by
  cases typed with
  | apply function argumentTyped continuation =>
    rename_i vs a b
    cases function with
    | recClosure scopeValid code lambdas unique fresh total captureTyped member ident typeEqual =>
      rename_i locals bindings binding
      have envTyped : HasTypeEnv T generation.schemes vs captures locals := by
        intro localId scheme found
        obtain ⟨value, valueFound⟩ := total localId scheme found
        exact ⟨value, valueFound, captureTyped localId scheme value found valueFound⟩
      have siblingTyped : ∀ sibling ∈ bindings,
          HasTypeVal T generation.schemes vs
            (.recClosure sibling.id (bindings.map eraseBinding) captures) sibling.ty :=
        fun sibling mem => recursive_group_values scopeValid code lambdas unique fresh total captureTyped mem
      have groupTyped := envTyped.group siblingTyped
      rw [← recursiveEnv_source] at groupTyped
      have groupClosed := scopeValid.group (fun binding mem => checkTy_closed _ (HasType_result_checked (code binding mem)))
      have sourceFound := recursiveBody_source bindings unique member
      rw [ident, selectedBody] at sourceFound
      obtain ⟨sourceParam, input, sourceBody, rhsEqual⟩ := lambdas binding member
      rw [rhsEqual] at sourceFound
      simp only [erase, Option.some.injEq, ErasedExpr.lam.injEq] at sourceFound
      obtain ⟨rfl, rfl⟩ := sourceFound
      have sourceTyped := code binding member
      rw [rhsEqual, typeEqual] at sourceTyped
      cases sourceTyped with
      | lam checked bound bodyTyped =>
        apply HasTypeState.eval (a := _) (vs := _)
        · refine ⟨_, _, groupClosed.bind (checkTy_closed _ checked) bound, ?_, bodyTyped, rfl⟩
          rw [bindLocal_result bound]
          exact groupTyped.cons (scheme := .mono _) argumentTyped
        · exact continuation

end GneissCore
