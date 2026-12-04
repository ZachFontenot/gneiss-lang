import GneissCore.PrimitiveTyping

namespace GneissCore

/-- Shadowing retains the local scheme's generic parameters. -/
theorem shadow_images (images : ∀ v ∈ src, checkTy T dst (σ v) = .ok ())
    (params : List Nat) :
    ∀ v ∈ params ++ src, checkTy T (params ++ dst) (shadowTySubst params σ v) = .ok () := by
  intro v member
  by_cases bound : v ∈ params
  · simp [shadowTySubst, bound, checkTy, require]
  · simp only [shadowTySubst, ite_eq_right bound]
    apply checkTy_weaken (fun x hx => List.mem_append_right _ hx) _
    exact images v ((List.mem_append.mp member).resolve_left bound)

theorem LocalsClosed.subst (closed : LocalsClosed src locals)
    (images : ∀ v ∈ src, TyClosedIn dst (σ v)) :
    LocalsClosed dst (substLocals σ locals) := by
  intro entry member
  simp only [substLocals, List.mem_map] at member
  obtain ⟨⟨id, scheme⟩, member, rfl⟩ := member
  apply substTy_closed (shadowTySubst scheme.vars σ) (scheme.vars ++ src)
    (scheme.vars ++ dst) _ scheme.body (closed (id, scheme) member)
  intro v hv
  by_cases bound : v ∈ scheme.vars
  · simp [shadowTySubst, bound, TyClosedIn]
  · simp only [shadowTySubst, ite_eq_right bound]
    exact TyClosedIn_weaken (fun x hx => List.mem_append_right _ hx)
      (images v ((List.mem_append.mp hv).resolve_left bound))

@[simp] theorem substBinding_id (σ : Nat → CoreType) (b : CoreRecBinding) :
    (substBinding σ b).id = b.id := by cases b; simp [substBinding, CoreRecBinding.id]

@[simp] theorem substBinding_ty (σ : Nat → CoreType) (b : CoreRecBinding) :
    (substBinding σ b).ty = substTy σ b.ty := by cases b; simp [substBinding, CoreRecBinding.ty]

@[simp] theorem substBinding_rhs (σ : Nat → CoreType) (b : CoreRecBinding) :
    (substBinding σ b).rhs = substExpr σ b.rhs := by cases b; simp [substBinding, CoreRecBinding.rhs]

theorem subst_groupLocals (bindings : List CoreRecBinding) (locals : Locals) :
    substLocals σ (groupLocals bindings locals) =
      groupLocals (bindings.map (substBinding σ)) (substLocals σ locals) := by
  unfold groupLocals
  induction bindings generalizing locals with
  | nil => rfl
  | cons binding bindings ih =>
    cases binding
    simpa only [List.foldl_cons, List.map_cons, substBinding,
      substLocals, List.map_cons, substScheme_mono, CoreRecBinding.id, CoreRecBinding.ty]
      using ih ((_, .mono _) :: locals)

theorem groupLocals_closed (outer : LocalsClosed vs locals)
    (fields : ∀ binding ∈ bindings, TyClosedIn vs binding.ty) :
    LocalsClosed vs (groupLocals bindings locals) := by
  unfold groupLocals
  induction bindings generalizing locals with
  | nil => exact outer
  | cons binding bindings ih =>
    apply ih
    · intro entry member
      rcases List.mem_cons.mp member with rfl | member
      · exact fields binding (by simp)
      · exact outer entry member
    · intro b hb
      exact fields b (by simp [hb])

/-- Erasure permits every closed type instance to retain exactly the same value.
    Identity images under quantifiers preserve nested polymorphism. -/
theorem HasTypeVal_subst_closed (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasTypeVal T G src value ty)
    (safe : SafeSubst σ) (subset : ∀ v ∈ dst, v ∈ src)
    (images : ∀ v ∈ src, checkTy T dst (σ v) = .ok ()) :
    HasTypeVal T G dst value (substTy σ ty) := by
  induction typed generalizing σ dst with
  | bytes => rw [substTy_prim]; exact .bytes
  | scope => rw [substTy_prim]; exact .scope
  | chan checked => simpa only [substTy] using HasTypeVal.chan (checkTy_subst σ _ _ images _ checked)
  | task checked => simpa only [substTy] using HasTypeVal.task (checkTy_subst σ _ _ images _ checked)
  | selectArm checked =>
    simpa only [substTy] using HasTypeVal.selectArm (checkTy_subst σ _ _ images _ checked)
  | @lit vs literal =>
    have unchanged : substTy σ literal.ty = literal.ty := by cases literal <;> simp [Literal.ty]
    rw [unchanged]
    exact .lit
  | globalVal found inst =>
    simp only [substTy]
    apply HasTypeVal.globalVal found
    simpa only [substTy] using (semInstantiate_closed_subst σ _ _ images (globals _ _ found) inst)
  | @closure vs locals a body b captures id localsClosed code total capturesTyped ih =>
    simp only [substTy]
    have code' := HasType_subst valid globals code safe localsClosed subset images
    simp only [substExpr, substTy] at code'
    rw [← erase_substExpr σ body]
    refine .closure (localsClosed.subst (fun v hv => checkTy_closed _ (images v hv))) code' ?_ ?_
    · intro localId scheme found
      rw [lookup_substLocals] at found
      obtain ⟨original, originalFound, rfl⟩ := Option.map_eq_some_iff.mp found
      exact total localId original originalFound
    · intro localId scheme value found valueFound
      rw [lookup_substLocals] at found
      obtain ⟨original, originalFound, rfl⟩ := Option.map_eq_some_iff.mp found
      apply ih localId original value originalFound valueFound (safe.shadow original.vars)
        (dst := original.vars ++ dst)
      · intro v hv
        exact (List.mem_append.mp hv).elim (List.mem_append_left _)
          (fun h => List.mem_append_right _ (subset v h))
      · exact shadow_images images original.vars
  | @recClosure vs locals bindings captures binding a b id localsClosed code lambdas unique fresh total capturesTyped member ident tyEq ih =>
    simp only [substTy]
    have bindingChecked : ∀ b ∈ bindings, TyClosedIn vs b.ty := by
      intro b hb
      exact checkTy_closed _ (HasType_result_checked (code b hb))
    have mappedErasure : (bindings.map (substBinding σ)).map eraseBinding = bindings.map eraseBinding := by
      simp only [List.map_map]
      congr 1
      funext b
      exact erase_substBinding σ b
    rw [← mappedErasure]
    refine .recClosure (bindings := bindings.map (substBinding σ))
      (locals := substLocals σ locals) (binding := substBinding σ binding)
      (localsClosed.subst (fun v hv => checkTy_closed _ (images v hv))) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
    · intro b hb
      obtain ⟨original, ho, rfl⟩ := List.mem_map.mp hb
      have h := HasType_subst valid globals (code original ho) safe
        (groupLocals_closed localsClosed bindingChecked) subset images
      rw [subst_groupLocals] at h
      simpa only [substBinding_rhs, substBinding_ty] using h
    · intro b hb
      obtain ⟨original, ho, rfl⟩ := List.mem_map.mp hb
      obtain ⟨param, a, body, eq⟩ := lambdas original ho
      cases original with
      | mk localId ty rhs =>
        simp only [CoreRecBinding.rhs] at eq
        subst rhs
        exact ⟨param, substTy σ a, substExpr σ body, by simp only [substBinding, CoreRecBinding.rhs, substExpr]⟩
    · simpa only [List.map_map, substBinding_id, Function.comp_def] using unique
    · intro b hb
      obtain ⟨original, ho, rfl⟩ := List.mem_map.mp hb
      simp only [substBinding_id, lookup_substLocals, fresh original ho, Option.map_none]
    · intro localId scheme found
      rw [lookup_substLocals] at found
      obtain ⟨original, originalFound, rfl⟩ := Option.map_eq_some_iff.mp found
      exact total localId original originalFound
    · intro localId scheme value found valueFound
      rw [lookup_substLocals] at found
      obtain ⟨original, originalFound, rfl⟩ := Option.map_eq_some_iff.mp found
      apply ih localId original value originalFound valueFound (safe.shadow original.vars)
        (dst := original.vars ++ dst)
      · intro v hv
        exact (List.mem_append.mp hv).elim (List.mem_append_left _)
          (fun h => List.mem_append_right _ (subset v h))
      · exact shadow_images images original.vars
    · exact List.mem_map.mpr ⟨binding, member, rfl⟩
    · simpa only [substBinding_id] using ident
    · simp only [substBinding_ty, tyEq, substTy]
  | ctor scheme inst count fields ih =>
    simp only [substTy]
    apply HasTypeVal.ctor scheme
      (by simpa only [substTy_arrows, substTy] using
        semInstantiate_closed_subst σ _ _ images (semCtorScheme_closed valid scheme) inst)
      (by simpa using count)
    intro pair mem
    rw [List.zip_map_right] at mem
    obtain ⟨original, member, rfl⟩ := List.mem_map.mp mem
    exact ih original member safe subset images
  | prim scheme inst count unsaturated fields ih =>
    simp only [substTy]
    apply HasTypeVal.prim scheme
      (by simpa only [substTy_arrows, substTy] using
        semInstantiate_closed_subst σ _ _ images (primSignature_closed scheme) inst)
      (by simpa using count) unsaturated
    intro pair mem
    rw [List.zip_map_right] at mem
    obtain ⟨original, member, rfl⟩ := List.mem_map.mp mem
    exact ih original member safe subset images
  | adt scheme inst count fields ih =>
    simp only [substTy]
    apply HasTypeVal.adt scheme
      (by simpa only [substTy_arrows, substTy] using
        semInstantiate_closed_subst σ _ _ images (semCtorScheme_closed valid scheme) inst)
      (by simpa using count)
    intro pair mem
    rw [List.zip_map_right] at mem
    obtain ⟨original, member, rfl⟩ := List.mem_map.mp mem
    exact ih original member safe subset images
  | vec checked values ih =>
    simp only [substTy]
    exact .vec (checkTy_subst σ _ _ images _ checked)
      (fun value mem => ih value mem safe subset images)
  | intMap checked values ih =>
    simp only [substTy]
    exact .intMap (checkTy_subst σ _ _ images _ checked)
      (fun entry mem => ih entry mem safe subset images)
  | strMap checked values ih =>
    simp only [substTy]
    exact .strMap (checkTy_subst σ _ _ images _ checked)
      (fun entry mem => ih entry mem safe subset images)

/-- Generic captures remain generic after a closed substitution of outer variables. -/
theorem HasTypeEnv_subst_closed (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasTypeEnv T G src environment locals)
    (safe : SafeSubst σ) (subset : ∀ v ∈ dst, v ∈ src)
    (images : ∀ v ∈ src, checkTy T dst (σ v) = .ok ()) :
    HasTypeEnv T G dst environment (substLocals σ locals) := by
  intro id scheme found
  rw [lookup_substLocals] at found
  obtain ⟨original, originalFound, rfl⟩ := Option.map_eq_some_iff.mp found
  obtain ⟨value, valueFound, valueTyped⟩ := typed id original originalFound
  refine ⟨value, valueFound, ?_⟩
  apply HasTypeVal_subst_closed valid globals valueTyped (safe.shadow original.vars)
    (dst := original.vars ++ dst)
  · intro v hv
    exact (List.mem_append.mp hv).elim (List.mem_append_left _)
      (fun h => List.mem_append_right _ (subset v h))
  · exact shadow_images images original.vars

/-- A finite list of closed replacements is capture-free. -/
theorem SafeSubst.of_closed_bindings
    (closed : ∀ entry ∈ bindings, TyClosedIn [] entry.2) :
    SafeSubst (substOfList bindings) := by
  intro v
  induction bindings with
  | nil => exact .inl rfl
  | cons entry bindings ih =>
    by_cases same : v = entry.1
    · subst v
      exact .inr (by simpa [substOfList, List.lookup] using closed entry (by simp))
    · have different : (v == entry.1) = false := beq_eq_false_iff_ne.mpr same
      simpa only [substOfList, List.lookup, different] using
        ih (fun entry member => closed entry (List.mem_cons_of_mem _ member))

theorem substOfList_zip_checked {params : List Nat} {args : List CoreType}
    (arity : params.length = args.length)
    (checked : ∀ arg ∈ args, checkTy T dst arg = .ok ()) :
    ∀ v ∈ params, checkTy T dst (substOfList (params.zip args) v) = .ok () := by
  intro v member
  induction params generalizing args with
  | nil => simp at member
  | cons param params ih =>
    cases args with
    | nil => simp at arity
    | cons arg args =>
      by_cases same : v = param
      · subst v
        simpa [substOfList] using checked arg (by simp)
      · have different : (v == param) = false := beq_eq_false_iff_ne.mpr same
        simpa only [List.zip_cons_cons, substOfList, List.lookup, different] using
          ih (by simpa using arity) (fun arg h => checked arg (List.mem_cons_of_mem _ h))
            ((List.mem_cons.mp member).resolve_left same)

/-- A closed local occurrence obtains the selected instance of its generic capture. -/
theorem HasTypeEnv_lookup_closed {id : LocalId} (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasTypeEnv T G [] environment locals)
    (found : lookup id locals = some scheme)
    (instantiated : semInstantiate T [] scheme args = .ok ty) :
    ∃ value, lookup id environment = some value ∧ HasTypeVal T G [] value ty := by
  obtain ⟨value, valueFound, generic⟩ := typed id scheme found
  have spec := semInstantiate_spec.mp instantiated
  refine ⟨value, valueFound, ?_⟩
  rw [spec.2.2.2]
  apply HasTypeVal_subst_closed valid globals generic
  · apply SafeSubst.of_closed_bindings
    intro entry member
    exact checkTy_closed _ (spec.2.1 entry.2 (List.of_mem_zip member).2)
  · simp
  · simpa only [List.append_nil] using substOfList_zip_checked spec.1 spec.2.1

/-- An out-of-scope monomorphic capture cannot exploit vacuous instantiation.
    The old instance-only environment premise admitted this Bool at an unbound
    type variable, which a nested generic let could later make accessible. -/
theorem unscoped_capture_rejected :
    ¬ HasTypeEnv [] [] [] [(7, .lit (.bool true))] [(7, .mono (.var 0))] := by
  intro typed
  obtain ⟨value, found, generic⟩ := typed 7 (.mono (.var 0)) rfl
  have equal : value = .lit (.bool true) := Option.some.inj found.symm
  subst value
  cases generic

theorem unscoped_capture_locals_rejected :
    ¬ LocalsClosed [] [(7, .mono (.var 0))] := by
  intro closed
  have h := closed (7, .mono (.var 0)) (by simp)
  simp [TypeScheme.mono, TyClosedIn] at h

end GneissCore
