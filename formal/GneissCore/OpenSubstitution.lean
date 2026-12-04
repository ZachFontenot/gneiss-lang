import GneissCore.TypeRenaming

namespace GneissCore

private theorem binding_rhs_size (b : CoreRecBinding) : sizeOf b.rhs < sizeOf b := by
  cases b <;> simp [CoreRecBinding.rhs] <;> omega

private theorem arm_body_size (a : CoreCaseArm) : sizeOf (armBody a) < sizeOf a := by
  cases a <;> simp [armBody] <;> omega

/-- Nonidentity images use only variables below the fresh-binder cutoff. -/
def BoundedSubst (cutoff : Nat) (σ : Nat → CoreType) : Prop :=
  ∀ v, σ v = .var v ∨ TyClosedIn (List.range cutoff) (σ v)

def SchemeAbove (cutoff : Nat) (scheme : TypeScheme) : Prop :=
  ∀ v ∈ scheme.vars, cutoff ≤ v

def LocalsAbove (cutoff : Nat) (locals : Locals) : Prop :=
  ∀ entry ∈ locals, SchemeAbove cutoff entry.2

def CoreExpr.BindersAbove (cutoff : Nat) : CoreExpr → Prop
  | .lit _ | .localVar _ _ | .globalVar _ _ | .ctor _ _ | .prim _ _ => True
  | .lam _ _ body => body.BindersAbove cutoff
  | .app f x => f.BindersAbove cutoff ∧ x.BindersAbove cutoff
  | .letExpr _ params _ rhs body =>
      (∀ p ∈ params, cutoff ≤ p) ∧ rhs.BindersAbove cutoff ∧ body.BindersAbove cutoff
  | .letRec params bindings body => (∀ p ∈ params, cutoff ≤ p) ∧
      (∀ b : {b // b ∈ bindings}, b.val.rhs.BindersAbove cutoff) ∧ body.BindersAbove cutoff
  | .ifExpr c t e => c.BindersAbove cutoff ∧ t.BindersAbove cutoff ∧ e.BindersAbove cutoff
  | .caseExpr s _ _ arms default => s.BindersAbove cutoff ∧
      (∀ arm : {arm // arm ∈ arms}, (armBody arm.val).BindersAbove cutoff) ∧
      (∀ body : {body // default = some body}, body.val.BindersAbove cutoff)
  | .vecLit _ elems => ∀ e : {e // e ∈ elems}, e.val.BindersAbove cutoff
termination_by e => sizeOf e
decreasing_by
  all_goals simp_wf
  all_goals first
    | omega
    | (have h := List.sizeOf_lt_of_mem b.property; have h' := binding_rhs_size b.val; omega)
    | (have h := List.sizeOf_lt_of_mem arm.property; have h' := arm_body_size arm.val; omega)
    | (have h := List.sizeOf_lt_of_mem e.property; omega)
    | (have h := congrArg sizeOf body.property; simp at h; omega)

theorem BoundedSubst.shadow (bounded : BoundedSubst cutoff σ) (params : List Nat) :
    BoundedSubst cutoff (shadowTySubst params σ) := by
  intro v
  by_cases hv : v ∈ params
  · exact Or.inl (by simp [shadowTySubst, hv])
  · simpa [shadowTySubst, hv] using bounded v

theorem instantiateLocalType_bounded_subst (bounded : BoundedSubst cutoff σ)
    (above : SchemeAbove cutoff scheme) (arity : scheme.vars.length = args.length) :
    substTy σ (substTy (substOfList (scheme.vars.zip args)) scheme.body) =
      substTy (substOfList (scheme.vars.zip (args.map (substTy σ))))
        (substScheme σ scheme).body := by
  simp only [substScheme, substTy_comp]
  congr 1
  funext v
  by_cases hb : v ∈ scheme.vars
  · simp only [shadowTySubst, ite_eq_left hb, substTy_var]
    exact substOfList_zip_map σ scheme.vars args arity v hb
  · simp only [shadowTySubst, ite_eq_right hb]
    rw [substOfList_zip_absent scheme.vars args v hb, substTy_var]
    rcases bounded v with hi | hc
    · rw [hi, substTy_var, substOfList_zip_absent scheme.vars _ v hb]
    · symm
      apply instantiateType_disjoint _ _ _ hc
      intro x hx member
      have lower : x < cutoff := List.mem_range.mp hx
      have upper := above x member
      omega

theorem semInstantiate_bounded_subst (bounded : BoundedSubst cutoff σ)
    (above : SchemeAbove cutoff scheme)
    (hσ : ∀ v ∈ src, checkTy T dst (σ v) = .ok ())
    (h : semInstantiate T src scheme args = .ok ty) :
    semInstantiate T dst (substScheme σ scheme) (args.map (substTy σ)) = .ok (substTy σ ty) := by
  obtain ⟨arity, argsChecked, resultChecked, resultEq⟩ := semInstantiate_spec.mp h
  apply semInstantiate_spec.mpr
  refine ⟨by simpa [substScheme] using arity, ?_, checkTy_subst σ src dst hσ ty resultChecked, ?_⟩
  · intro arg ha
    obtain ⟨original, ho, equal⟩ := List.mem_map.mp ha
    rw [← equal]
    exact checkTy_subst σ src dst hσ original (argsChecked original ho)
  · rw [resultEq]
    exact instantiateLocalType_bounded_subst bounded above arity

theorem extendVars_bounded (h : extendVars src params = .ok inner)
    (above : ∀ p ∈ params, cutoff ≤ p)
    (subset : ∀ v ∈ dst, v ∈ src ∨ v < cutoff) :
    extendVars dst params = .ok (params.reverse ++ dst) := by
  induction params generalizing src dst with
  | nil => rfl
  | cons p ps ih =>
    rw [extendVars_cons] at h ⊢
    simp only [bind, Except.bind] at h ⊢
    cases hp : require (!src.contains p) "duplicate or shadowed Core type binder" with
    | error e => simp only [hp] at h; contradiction
    | ok u =>
      have fresh : p ∉ src := by simpa [require] using hp
      have fresh' : p ∉ dst := by
        intro hv
        rcases subset p hv with member | lower
        · exact fresh member
        · have upper := above p (by simp)
          omega
      have hp' : require (!dst.contains p) "duplicate or shadowed Core type binder" = .ok () :=
        by simp [require, fresh']
      rw [hp']
      simp only [hp] at h
      have next := ih h (dst := p :: dst) (fun v hv => above v (List.mem_cons_of_mem _ hv))
      apply (show (∀ v ∈ p :: dst, v ∈ p :: src ∨ v < cutoff) → _ from by
        intro scope; simpa using next scope)
      intro v hv
      rcases List.mem_cons.mp hv with equal | member
      · exact .inl (by simp [equal])
      · exact (subset v member).imp (List.mem_cons_of_mem _) _root_.id

theorem LocalsAbove.bind {id : LocalId} (above : LocalsAbove cutoff L)
    (schemeAbove : SchemeAbove cutoff scheme)
    (bound : bindLocal L id scheme = .ok inner) : LocalsAbove cutoff inner := by
  rw [bindLocal_result bound]
  intro entry member
  rcases List.mem_cons.mp member with rfl | member
  · exact schemeAbove
  · exact above entry member

theorem recLocalStep_above
    (paramsAbove : ∀ v ∈ params, cutoff ≤ v)
    (initial : LocalsAbove cutoff envs.1 ∧ LocalsAbove cutoff envs.2)
    (h : recLocalStep T innerVars params envs binding = .ok result) :
    LocalsAbove cutoff result.1 ∧ LocalsAbove cutoff result.2 := by
  cases binding with
  | mk localId ty rhs =>
    cases ty <;> cases rhs <;> simp only [recLocalStep, bind, Except.bind,
      pure, Except.pure, throw] at h
    all_goals try contradiction
    rename_i input output param paramTy body
    cases ht : checkTy T innerVars (.fun input output) with
    | error e => simp only [ht] at h; contradiction
    | ok u =>
      cases u
      simp only [ht] at h
      cases hm : bindLocal envs.1 localId ⟨[], .fun input output⟩ with
      | error e => simp only [hm] at h; contradiction
      | ok mono =>
        simp only [hm] at h
        cases hp : bindLocal envs.2 localId ⟨params, .fun input output⟩ with
        | error e => simp only [hp] at h; contradiction
        | ok poly =>
          simp only [hp, Except.ok.injEq] at h
          cases h
          exact ⟨initial.1.bind (scheme := ⟨[], .fun input output⟩) (by simp [SchemeAbove]) hm,
            initial.2.bind (scheme := ⟨params, .fun input output⟩) paramsAbove hp⟩

theorem recLocals_above (paramsAbove : ∀ v ∈ params, cutoff ≤ v) (initial : LocalsAbove cutoff L)
    (h : recLocals T src L params bindings = .ok (innerVars, mono, poly)) :
    LocalsAbove cutoff mono ∧ LocalsAbove cutoff poly := by
  obtain ⟨_, extended, folded⟩ := recLocals_spec.mp h
  apply foldlM_invariant (fun envs => LocalsAbove cutoff envs.1 ∧ LocalsAbove cutoff envs.2)
    bindings _ _ folded
  · intro binding _ envs result closed checked
    exact recLocalStep_above paramsAbove closed checked
  · exact ⟨initial, initial⟩

theorem semArmLocals_above (initial : LocalsAbove cutoff L)
    (h : semArmLocals T vs L a arm = .ok inner) : LocalsAbove cutoff inner := by
  cases arm with
  | lit lit body =>
    simp only [semArmLocals, bind, Except.bind] at h
    split at h <;> try contradiction
    simp only [pure, Except.pure, Except.ok.injEq] at h
    exact h ▸ initial
  | ctor ctor binders body =>
    cases a <;> simp only [semArmLocals] at h
    all_goals try contradiction
    simp only [bind, Except.bind] at h
    split at h <;> try contradiction
    split at h <;> try contradiction
    split at h <;> try contradiction
    split at h <;> try contradiction
    apply foldlM_invariant (LocalsAbove cutoff) _ _ initial h
    intro pair _ acc result closed checked
    rcases pair with ⟨⟨localId, ty⟩, field⟩
    cases ht : checkTy T vs ty with
    | error e => simp only [ht] at checked; contradiction
    | ok u =>
      cases u
      simp only [ht] at checked
      split at checked <;> try contradiction
      exact closed.bind (by simp [SchemeAbove]) checked

theorem HasType_bounded_subst (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasType T G L src expr ty)
    (bounded : BoundedSubst cutoff σ) (locals : LocalsClosed src L)
    (localsAbove : LocalsAbove cutoff L) (bindersAbove : expr.BindersAbove cutoff)
    (subset : ∀ v ∈ dst, v ∈ src ∨ v < cutoff)
    (images : ∀ v ∈ src, checkTy T dst (σ v) = .ok ()) :
    HasType T G (substLocals σ L) dst (substExpr σ expr) (substTy σ ty) := by
  induction typed generalizing σ dst with
  | @lit L vs literal =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    simp only [substExpr]
    have unchanged : substTy σ literal.ty = literal.ty := by cases literal <;> simp [Literal.ty]
    rw [unchanged]
    exact .lit
  | localVar found inst =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    simp only [substExpr]
    exact .localVar (by rw [lookup_substLocals, found]; rfl)
      (semInstantiate_bounded_subst bounded (localsAbove _ (lookup_local_mem found)) images inst)
  | globalVar found inst =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    simp only [substExpr]
    exact .globalVar found (semInstantiate_closed_subst σ _ _ images (globals _ _ found) inst)
  | ctor scheme inst =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    simp only [substExpr]
    exact .ctor scheme (semInstantiate_closed_subst σ _ _ images (semCtorScheme_closed valid scheme) inst)
  | prim scheme inst =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    simp only [substExpr]
    exact .prim scheme (semInstantiate_closed_subst σ _ _ images (primSignature_closed scheme) inst)
  | lam checked bound body ih =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    simp only [substExpr, substTy]
    apply HasType.lam (checkTy_subst σ _ _ images _ checked)
    · simpa only [substScheme_empty] using bindLocal_subst σ bound
    · apply ih bounded (locals.bind (checkTy_closed _ checked) bound)
        (localsAbove.bind (by simp [SchemeAbove]) bound) bindersAbove subset images
  | app func arg ihFunc ihArg =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    simp only [substExpr]
    exact .app (by simpa only [substTy] using ihFunc bounded locals localsAbove bindersAbove.1 subset images)
      (ihArg bounded locals localsAbove bindersAbove.2 subset images)
  | @letExpr vs params innerVars a L rhs inner body b localId extended checked rhsTyped bound bodyTyped resultChecked vr ihRhs ihBody =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    simp only [substExpr]
    have scope := extendVars_scope extended
    have images' := shadowTySubst_images extended images
    have outer := substLocals_shadow σ locals (extendVars_fresh extended)
    apply HasType.letExpr (extendVars_bounded extended bindersAbove.1 subset)
      (checkTy_subst (shadowTySubst params σ) _ _ images' a checked)
    · rw [← outer]
      apply ihRhs (bounded.shadow params) (locals.weaken (by intro v hv; simp [scope, hv])) localsAbove bindersAbove.2.1 _ images'
      intro v hv
      rcases List.mem_append.mp hv with hm | hm
      · exact .inl (by simp [scope, hm])
      · exact (subset v hm).imp (fun h => by simp [scope, h]) _root_.id
    · exact bindLocal_subst σ bound
    · apply ihBody bounded _ (localsAbove.bind (scheme := ⟨params, a⟩) bindersAbove.1 bound) bindersAbove.2.2 subset images
      apply locals.bind (h := bound)
      exact TyClosedIn_weaken (by intro v hv; simpa [scope] using hv) (checkTy_closed a checked)
    · exact checkTy_subst σ _ _ images b resultChecked
    · simpa using vr
  | @letRec vs L params bindings innerVars mono poly body b grouped bindingsTyped bodyTyped checked ihBindings ihBody =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    simp only [substExpr]
    have extended := (recLocals_spec.mp grouped).2.1
    have scope := extendVars_scope extended
    have images' := shadowTySubst_images extended images
    have outer := substLocals_shadow σ locals (extendVars_fresh extended)
    have contexts := recLocals_closed locals grouped
    have aboveContexts := recLocals_above bindersAbove.1 localsAbove grouped
    have target := recLocals_subst σ vs dst params grouped (extendVars_bounded extended bindersAbove.1 subset) images' outer
    apply HasType.letRec target
    · intro binding hb
      obtain ⟨original, ho, rfl⟩ := List.mem_map.mp hb
      have typed := ihBindings original ho (bounded.shadow params) contexts.1 aboveContexts.1 (bindersAbove.2.1 ⟨original, ho⟩)
        (dst := params.reverse ++ dst) (by
          intro v hv
          rcases List.mem_append.mp hv with hm | hm
          · exact .inl (by simp [scope, hm])
          · exact (subset v hm).imp (fun h => by simp [scope, h]) _root_.id) images'
      cases original with
      | mk id ty rhs => simpa only [substBinding, CoreRecBinding.rhs, CoreRecBinding.ty] using typed
    · exact ihBody bounded contexts.2 aboveContexts.2 bindersAbove.2.2 subset images
    · exact checkTy_subst σ _ _ images b checked
  | ifExpr cond yes no ihCond ihYes ihNo =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    simp only [substExpr]
    exact .ifExpr (by simpa only [substTy] using ihCond bounded locals localsAbove bindersAbove.1 subset images)
      (ihYes bounded locals localsAbove bindersAbove.2.1 subset images) (ihNo bounded locals localsAbove bindersAbove.2.2 subset images)
  | @caseExpr vs a b L scrutinee arms default checked resultChecked scrutineeTyped covered armEnvs armsTyped defaultTyped ihScrutinee ihArms ihDefault =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    have envEq : ∀ arm ∈ arms,
        semArmEnv T dst (substLocals σ L) (substTy σ a) (substArm σ arm) =
          substLocals σ (semArmEnv T vs L a arm) := by
      intro arm ha
      simp only [semArmEnv, semArmLocals_subst σ vs dst valid images checked (armEnvs arm ha)]
    rw [substExpr_case]
    apply HasType.caseExpr (checkTy_subst σ _ _ images a checked)
      (checkTy_subst σ _ _ images b resultChecked) (ihScrutinee bounded locals localsAbove bindersAbove.1 subset images)
      (exhaustive_subst σ covered)
    · intro arm ha
      obtain ⟨original, ho, rfl⟩ := List.mem_map.mp ha
      rw [envEq original ho]
      exact semArmLocals_subst σ vs dst valid images checked (armEnvs original ho)
    · intro arm ha
      obtain ⟨original, ho, rfl⟩ := List.mem_map.mp ha
      rw [envEq original ho]
      have typed := ihArms original ho bounded (semArmLocals_closed locals (armEnvs original ho))
        (semArmLocals_above localsAbove (armEnvs original ho)) (bindersAbove.2.1 ⟨original, ho⟩) subset images
      cases original <;> simpa only [substArm, armBody] using typed
    · intro body hb
      obtain ⟨original, ho, he⟩ := Option.map_eq_some_iff.mp hb
      cases he
      exact ihDefault original ho bounded locals localsAbove (bindersAbove.2.2 ⟨original, ho⟩) subset images
  | vecLit checked elements ih =>
    simp only [CoreExpr.BindersAbove] at bindersAbove
    simp only [substExpr, substTy]
    apply HasType.vecLit (checkTy_subst σ _ _ images _ checked)
    intro element he
    obtain ⟨original, ho, rfl⟩ := List.mem_map.mp he
    exact ih original ho bounded locals localsAbove (bindersAbove ⟨original, ho⟩) subset images

@[simp] theorem renameBinding_rhs (ρ : Nat → Nat) (binding : CoreRecBinding) :
    (renameBinding ρ binding).rhs = renameExpr ρ binding.rhs := by
  cases binding; simp [renameBinding, CoreRecBinding.rhs]

@[simp] theorem renameBinding_ty (ρ : Nat → Nat) (binding : CoreRecBinding) :
    (renameBinding ρ binding).ty = renameTy ρ binding.ty := by
  cases binding; simp [renameBinding, CoreRecBinding.ty]

@[simp] theorem renameBinding_id (ρ : Nat → Nat) (binding : CoreRecBinding) :
    (renameBinding ρ binding).id = binding.id := by
  cases binding; simp [renameBinding, CoreRecBinding.id]

@[simp] theorem renameArm_body (ρ : Nat → Nat) (arm : CoreCaseArm) :
    armBody (renameArm ρ arm) = renameExpr ρ (armBody arm) := by
  cases arm <;> simp [renameArm, armBody]

theorem renameExpr_above (ρ : Nat → Nat) (above : ∀ v, cutoff ≤ ρ v) (expr : CoreExpr) :
    (renameExpr ρ expr).BindersAbove cutoff := by
  cases expr with
  | lit | localVar | globalVar | ctor | prim => simp [renameExpr, CoreExpr.BindersAbove]
  | lam param a body => simpa only [renameExpr, CoreExpr.BindersAbove] using renameExpr_above ρ above body
  | app f x =>
    simp only [renameExpr, CoreExpr.BindersAbove]
    exact ⟨renameExpr_above ρ above f, renameExpr_above ρ above x⟩
  | letExpr localId params a rhs body =>
    simp only [renameExpr, CoreExpr.BindersAbove]
    refine ⟨?_, renameExpr_above ρ above rhs, renameExpr_above ρ above body⟩
    intro p member
    obtain ⟨v, _, equal⟩ := List.mem_map.mp member
    rw [← equal]
    exact above v
  | letRec params bindings body =>
    simp only [renameExpr, CoreExpr.BindersAbove]
    refine ⟨?_, ?_, renameExpr_above ρ above body⟩
    · intro p member
      obtain ⟨v, _, equal⟩ := List.mem_map.mp member
      rw [← equal]
      exact above v
    · intro binding
      obtain ⟨original, member, equal⟩ := List.mem_map.mp binding.property
      rw [← equal, renameBinding_rhs]
      exact renameExpr_above ρ above original.rhs
  | ifExpr c t e =>
    simp only [renameExpr, CoreExpr.BindersAbove]
    exact ⟨renameExpr_above ρ above c, renameExpr_above ρ above t, renameExpr_above ρ above e⟩
  | caseExpr scrut a b arms default =>
    have armsAbove : ∀ arm : {arm // arm ∈ arms.map (renameArm ρ)},
        (armBody arm.val).BindersAbove cutoff := by
      intro arm
      obtain ⟨original, member, equal⟩ := List.mem_map.mp arm.property
      rw [← equal, renameArm_body]
      exact renameExpr_above ρ above (armBody original)
    cases default with
    | none =>
      simp only [renameExpr, CoreExpr.BindersAbove]
      exact ⟨renameExpr_above ρ above scrut, armsAbove, by simp⟩
    | some body =>
      simp only [renameExpr, CoreExpr.BindersAbove]
      refine ⟨renameExpr_above ρ above scrut, armsAbove, ?_⟩
      intro target
      have equal : renameExpr ρ body = target.val := Option.some.inj target.property
      rw [← equal]
      exact renameExpr_above ρ above body
  | vecLit a values =>
    simp only [renameExpr, CoreExpr.BindersAbove]
    intro value
    obtain ⟨original, member, equal⟩ := List.mem_map.mp value.property
    rw [← equal]
    exact renameExpr_above ρ above original
termination_by sizeOf expr
decreasing_by
  all_goals simp_wf
  all_goals first
    | omega
    | (have h := List.sizeOf_lt_of_mem member; have h' := binding_rhs_size original; omega)
    | (have h := List.sizeOf_lt_of_mem member; have h' := arm_body_size original; omega)
    | (have h := List.sizeOf_lt_of_mem member; omega)

theorem LocalsClosed.rename (ρ : Nat → Nat) (closed : LocalsClosed vs locals) :
    LocalsClosed (vs.map ρ) (renameLocals ρ locals) := by
  intro entry member
  simp only [renameLocals, List.mem_map] at member
  obtain ⟨⟨localId, scheme⟩, member, rfl⟩ := member
  apply substTy_closed (fun v => .var (ρ v)) (scheme.vars ++ vs)
    (scheme.vars.map ρ ++ vs.map ρ) _ scheme.body (closed _ member)
  intro v hv
  simp only [TyClosedIn]
  rcases List.mem_append.mp hv with hv | hv
  · exact List.mem_append_left _ (List.mem_map_of_mem hv)
  · exact List.mem_append_right _ (List.mem_map_of_mem hv)

theorem renameLocals_above (ρ : Nat → Nat) (above : ∀ v, cutoff ≤ ρ v) (locals : Locals) :
    LocalsAbove cutoff (renameLocals ρ locals) := by
  intro entry member v hv
  simp only [renameLocals, List.mem_map] at member
  obtain ⟨⟨localId, scheme⟩, _, rfl⟩ := member
  obtain ⟨original, _, equal⟩ := List.mem_map.mp hv
  rw [← equal]
  exact above original

def scopeCutoff : List Nat → Nat
  | [] => 0
  | v :: vs => max (v + 1) (scopeCutoff vs)

theorem scopeCutoff_above (member : v ∈ vs) : v < scopeCutoff vs := by
  induction vs with
  | nil => simp at member
  | cons x xs ih =>
    simp only [scopeCutoff]
    rcases List.mem_cons.mp member with rfl | member
    · omega
    · have h := ih member
      omega

def freshSubst (src : List Nat) (cutoff : Nat) (σ : Nat → CoreType) (v : Nat) : CoreType :=
  if cutoff ≤ v ∧ v - cutoff ∈ src then σ (v - cutoff) else .var v

theorem freshSubst_bounded (images : ∀ v ∈ src, checkTy T dst (σ v) = .ok ()) :
    BoundedSubst (scopeCutoff dst) (freshSubst src (scopeCutoff dst) σ) := by
  intro v
  unfold freshSubst
  split
  · rename_i present
    apply Or.inr
    apply TyClosedIn_weaken (closed := checkTy_closed _ (images _ present.2))
    intro x member
    exact List.mem_range.mpr (scopeCutoff_above member)
  · exact Or.inl rfl

theorem freshSubst_shift (member : v ∈ src) : freshSubst src cutoff σ (v + cutoff) = σ v := by
  simp [freshSubst, member]

theorem freshSubst_rename (closed : TyClosedIn src ty) :
    substTy (freshSubst src cutoff σ) (renameTy (fun v => v + cutoff) ty) = substTy σ ty := by
  simp only [renameTy, substTy_comp]
  apply substTy_congr _ _ src ty closed
  intro v member
  simpa only [substTy_var] using freshSubst_shift (σ := σ) (cutoff := cutoff) member

def freshenScheme (src dst : List Nat) (σ : Nat → CoreType) (scheme : TypeScheme) : TypeScheme :=
  substScheme (freshSubst src (scopeCutoff dst) σ)
    (renameScheme (fun v => v + scopeCutoff dst) scheme)

def freshenLocals (src dst : List Nat) (σ : Nat → CoreType) (locals : Locals) : Locals :=
  substLocals (freshSubst src (scopeCutoff dst) σ)
    (renameLocals (fun v => v + scopeCutoff dst) locals)

def freshenExpr (src dst : List Nat) (σ : Nat → CoreType) (expr : CoreExpr) : CoreExpr :=
  substExpr (freshSubst src (scopeCutoff dst) σ)
    (renameExpr (fun v => v + scopeCutoff dst) expr)

@[simp] theorem erase_freshenExpr (src dst : List Nat) (σ : Nat → CoreType) (expr : CoreExpr) :
    erase (freshenExpr src dst σ expr) = erase expr := by
  simp [freshenExpr]

theorem HasType_fresh_subst (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasType T G L src expr ty) (closed : LocalsClosed src L)
    (images : ∀ v ∈ src, checkTy T dst (σ v) = .ok ()) :
    HasType T G (freshenLocals src dst σ L) dst (freshenExpr src dst σ expr) (substTy σ ty) := by
  have renamed := HasType_rename valid globals typed (fun v => v + scopeCutoff dst)
    (fun _ _ equal => Nat.add_right_cancel equal)
  have checked := HasType_bounded_subst valid globals renamed (freshSubst_bounded images)
    (closed.rename _) (renameLocals_above _ (by intro v; omega) _)
    (renameExpr_above _ (by intro v; omega) _) (dst := dst)
    (fun v member => .inr (scopeCutoff_above member)) (by
      intro v member
      obtain ⟨original, sourceMember, equal⟩ := List.mem_map.mp member
      rw [← equal, freshSubst_shift sourceMember]
      exact images original sourceMember)
  rw [freshSubst_rename (checkTy_closed _ (HasType_result_checked typed))] at checked
  exact checked

def captureSubst (params : List Nat) (cutoff : Nat) (σ : Nat → CoreType) (v : Nat) : CoreType :=
  if v ∈ params then .var (v + cutoff) else σ v

theorem freshenScheme_body (closed : TyClosedIn (scheme.vars ++ src) scheme.body) :
    (freshenScheme src dst σ scheme).body =
      substTy (captureSubst scheme.vars (scopeCutoff dst) σ) scheme.body := by
  simp only [freshenScheme, substScheme, renameScheme, renameTy, substTy_comp]
  apply substTy_congr _ _ (scheme.vars ++ src) _ closed
  intro v member
  by_cases bound : v ∈ scheme.vars
  · simp [captureSubst, bound, shadowTySubst, List.mem_map_of_mem bound]
  · have notMapped : v + scopeCutoff dst ∉ scheme.vars.map (fun v => v + scopeCutoff dst) := by
      simpa using bound
    simp only [substTy_var, shadowTySubst, ite_eq_right notMapped, captureSubst, ite_eq_right bound]
    exact freshSubst_shift ((List.mem_append.mp member).resolve_left bound)

theorem captureSubst_images (images : ∀ v ∈ src, checkTy T dst (σ v) = .ok ()) :
    ∀ v ∈ params ++ src,
      checkTy T (params.map (fun v => v + scopeCutoff dst) ++ dst)
        (captureSubst params (scopeCutoff dst) σ v) = .ok () := by
  intro v member
  by_cases bound : v ∈ params
  · simp [captureSubst, bound, checkTy, require, List.mem_map_of_mem bound]
  · simp only [captureSubst, ite_eq_right bound]
    apply checkTy_weaken (fun x hx => List.mem_append_right _ hx) _
    exact images v ((List.mem_append.mp member).resolve_left bound)

theorem lookup_freshenLocals {id : LocalId} :
    lookup id (freshenLocals src dst σ locals) = (lookup id locals).map (freshenScheme src dst σ) := by
  simp only [freshenLocals, lookup_substLocals, lookup_renameLocals, Option.map_map]
  rfl

theorem LocalsClosed.freshen (closed : LocalsClosed src locals)
    (images : ∀ v ∈ src, checkTy T dst (σ v) = .ok ()) :
    LocalsClosed dst (freshenLocals src dst σ locals) := by
  intro entry member
  simp only [freshenLocals, substLocals, renameLocals, List.map_map, List.mem_map] at member
  obtain ⟨⟨localId, scheme⟩, sourceMember, equal⟩ := member
  rw [← equal]
  change TyClosedIn ((freshenScheme src dst σ scheme).vars ++ dst) (freshenScheme src dst σ scheme).body
  rw [freshenScheme_body (closed _ sourceMember)]
  apply substTy_closed _ (scheme.vars ++ src) _ _ _ (closed _ sourceMember)
  intro v hv
  exact checkTy_closed _ (captureSubst_images images v hv)

def freshenBinding (src dst : List Nat) (σ : Nat → CoreType) (binding : CoreRecBinding) : CoreRecBinding :=
  substBinding (freshSubst src (scopeCutoff dst) σ)
    (renameBinding (fun v => v + scopeCutoff dst) binding)

@[simp] theorem freshenBinding_id (src dst : List Nat) (σ : Nat → CoreType) (binding : CoreRecBinding) :
    (freshenBinding src dst σ binding).id = binding.id := by
  simp [freshenBinding]

@[simp] theorem freshenBinding_rhs (src dst : List Nat) (σ : Nat → CoreType) (binding : CoreRecBinding) :
    (freshenBinding src dst σ binding).rhs = freshenExpr src dst σ binding.rhs := by
  simp [freshenBinding, freshenExpr]

theorem freshenBinding_ty (closed : TyClosedIn src binding.ty) :
    (freshenBinding src dst σ binding).ty = substTy σ binding.ty := by
  simp only [freshenBinding, substBinding_ty, renameBinding_ty]
  exact freshSubst_rename closed

@[simp] theorem erase_freshenBinding (src dst : List Nat) (σ : Nat → CoreType) (binding : CoreRecBinding) :
    eraseBinding (freshenBinding src dst σ binding) = eraseBinding binding := by
  simp [freshenBinding]

theorem rename_groupLocals (bindings : List CoreRecBinding) (locals : Locals) :
    renameLocals ρ (groupLocals bindings locals) =
      groupLocals (bindings.map (renameBinding ρ)) (renameLocals ρ locals) := by
  unfold groupLocals
  induction bindings generalizing locals with
  | nil => rfl
  | cons binding bindings ih =>
    cases binding
    simpa only [List.foldl_cons, List.map_cons, renameBinding,
      renameLocals, List.map_cons, renameScheme_mono, CoreRecBinding.id, CoreRecBinding.ty]
      using ih ((_, .mono _) :: locals)

theorem freshen_groupLocals (bindings : List CoreRecBinding) (locals : Locals) :
    freshenLocals src dst σ (groupLocals bindings locals) =
      groupLocals (bindings.map (freshenBinding src dst σ)) (freshenLocals src dst σ locals) := by
  simp only [freshenLocals, rename_groupLocals, subst_groupLocals, List.map_map]
  rfl

/-- Arbitrary well-formed substitution of erased values. Source binders are
    freshly renamed before substitution, so open images cannot be captured. -/
theorem HasTypeVal_subst (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasTypeVal T G src value ty)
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
    have typesClosed := checkTy_closed _ (HasType_result_checked code)
    simp only [TyClosedIn] at typesClosed
    have code' := HasType_fresh_subst valid globals code localsClosed images
    simp only [freshenExpr, renameExpr, substExpr, renameTy, substTy] at code'
    rw [freshSubst_rename typesClosed.1] at code'
    simp only [substTy]
    rw [← erase_freshenExpr vs dst σ body]
    refine .closure (localsClosed.freshen images) code' ?_ ?_
    · intro localId scheme found
      rw [lookup_freshenLocals] at found
      obtain ⟨original, originalFound, rfl⟩ := Option.map_eq_some_iff.mp found
      exact total localId original originalFound
    · intro localId scheme value found valueFound
      rw [lookup_freshenLocals] at found
      obtain ⟨original, originalFound, rfl⟩ := Option.map_eq_some_iff.mp found
      rw [freshenScheme_body (localsClosed.lookup originalFound)]
      apply ih localId original value originalFound valueFound
      exact captureSubst_images images
  | @recClosure vs locals bindings captures binding a b id localsClosed code lambdas unique fresh total capturesTyped member ident tyEq ih =>
    have bindingClosed : ∀ b ∈ bindings, TyClosedIn vs b.ty := by
      intro b hb
      exact checkTy_closed _ (HasType_result_checked (code b hb))
    have mappedErasure : (bindings.map (freshenBinding vs dst σ)).map eraseBinding = bindings.map eraseBinding := by
      simp only [List.map_map]
      congr 1
      funext b
      exact erase_freshenBinding vs dst σ b
    simp only [substTy]
    rw [← mappedErasure]
    refine .recClosure (bindings := bindings.map (freshenBinding vs dst σ))
      (locals := freshenLocals vs dst σ locals) (binding := freshenBinding vs dst σ binding)
      (localsClosed.freshen images) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
    · intro b hb
      obtain ⟨original, sourceMember, equal⟩ := List.mem_map.mp hb
      rw [← equal, freshenBinding_rhs, freshenBinding_ty (bindingClosed original sourceMember)]
      have h := HasType_fresh_subst valid globals (code original sourceMember)
        (groupLocals_closed localsClosed bindingClosed) images
      rw [freshen_groupLocals] at h
      exact h
    · intro b hb
      obtain ⟨original, sourceMember, equal⟩ := List.mem_map.mp hb
      rw [← equal, freshenBinding_rhs]
      obtain ⟨param, a, body, eq⟩ := lambdas original sourceMember
      rw [eq]
      simp only [freshenExpr, renameExpr, substExpr]
      exact ⟨_, _, _, rfl⟩
    · simpa only [List.map_map, Function.comp_def, freshenBinding_id] using unique
    · intro b hb
      obtain ⟨original, sourceMember, equal⟩ := List.mem_map.mp hb
      rw [← equal, freshenBinding_id, lookup_freshenLocals, fresh original sourceMember]
      rfl
    · intro localId scheme found
      rw [lookup_freshenLocals] at found
      obtain ⟨original, originalFound, rfl⟩ := Option.map_eq_some_iff.mp found
      exact total localId original originalFound
    · intro localId scheme value found valueFound
      rw [lookup_freshenLocals] at found
      obtain ⟨original, originalFound, rfl⟩ := Option.map_eq_some_iff.mp found
      rw [freshenScheme_body (localsClosed.lookup originalFound)]
      apply ih localId original value originalFound valueFound
      exact captureSubst_images images
    · exact List.mem_map.mpr ⟨binding, member, rfl⟩
    · simpa only [freshenBinding_id] using ident
    · rw [freshenBinding_ty (bindingClosed binding member), tyEq, substTy]
  | ctor scheme inst count fields ih =>
    simp only [substTy]
    apply HasTypeVal.ctor scheme
      (by simpa only [substTy_arrows, substTy] using
        semInstantiate_closed_subst σ _ _ images (semCtorScheme_closed valid scheme) inst)
      (by simpa using count)
    intro pair mem
    rw [List.zip_map_right] at mem
    obtain ⟨original, member, rfl⟩ := List.mem_map.mp mem
    exact ih original member images
  | prim scheme inst count unsaturated fields ih =>
    simp only [substTy]
    apply HasTypeVal.prim scheme
      (by simpa only [substTy_arrows, substTy] using
        semInstantiate_closed_subst σ _ _ images (primSignature_closed scheme) inst)
      (by simpa using count) unsaturated
    intro pair mem
    rw [List.zip_map_right] at mem
    obtain ⟨original, member, rfl⟩ := List.mem_map.mp mem
    exact ih original member images
  | adt scheme inst count fields ih =>
    simp only [substTy]
    apply HasTypeVal.adt scheme
      (by simpa only [substTy_arrows, substTy] using
        semInstantiate_closed_subst σ _ _ images (semCtorScheme_closed valid scheme) inst)
      (by simpa using count)
    intro pair mem
    rw [List.zip_map_right] at mem
    obtain ⟨original, member, rfl⟩ := List.mem_map.mp mem
    exact ih original member images
  | vec checked values ih =>
    simp only [substTy]
    exact .vec (checkTy_subst σ _ _ images _ checked) (fun value mem => ih value mem images)
  | intMap checked values ih =>
    simp only [substTy]
    exact .intMap (checkTy_subst σ _ _ images _ checked) (fun entry mem => ih entry mem images)
  | strMap checked values ih =>
    simp only [substTy]
    exact .strMap (checkTy_subst σ _ _ images _ checked) (fun entry mem => ih entry mem images)

/-- Widening a scope may require fresh source binders but never changes runtime code. -/
theorem HasTypeVal_weaken (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasTypeVal T G src value ty) (subset : ∀ v ∈ src, v ∈ dst) :
    HasTypeVal T G dst value ty := by
  have transported := HasTypeVal_subst valid globals typed (σ := CoreType.var)
    (dst := dst) (by intro v member; simp [checkTy, require, subset v member])
  simpa only [substTy_id] using transported

theorem HasTypeEnv_weaken (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasTypeEnv T G src environment locals) (subset : ∀ v ∈ src, v ∈ dst) :
    HasTypeEnv T G dst environment locals := by
  intro localId scheme found
  obtain ⟨value, valueFound, valueTyped⟩ := typed localId scheme found
  refine ⟨value, valueFound, HasTypeVal_weaken valid globals valueTyped ?_⟩
  intro v member
  exact (List.mem_append.mp member).elim (List.mem_append_left _)
    (fun member => List.mem_append_right _ (subset v member))

/-- Local occurrence instantiation, including open type arguments in a generic RHS. -/
theorem HasTypeEnv_lookup (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasTypeEnv T G vs environment locals) {id : LocalId}
    (found : lookup id locals = some scheme)
    (instantiated : semInstantiate T vs scheme args = .ok ty) :
    ∃ value, lookup id environment = some value ∧ HasTypeVal T G vs value ty := by
  obtain ⟨value, valueFound, generic⟩ := typed id scheme found
  have spec := semInstantiate_spec.mp instantiated
  refine ⟨value, valueFound, ?_⟩
  rw [spec.2.2.2]
  apply HasTypeVal_subst valid globals generic
  intro v member
  by_cases bound : v ∈ scheme.vars
  · exact substOfList_zip_checked spec.1 spec.2.1 v bound
  · rw [substOfList_zip_absent _ _ _ bound]
    have inScope := (List.mem_append.mp member).resolve_left bound
    simp [checkTy, require, inScope]

/-- Open substitution of an environment uses freshly renamed local scheme binders. -/
theorem HasTypeEnv_subst (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasTypeEnv T G src environment locals) (closed : LocalsClosed src locals)
    (images : ∀ v ∈ src, checkTy T dst (σ v) = .ok ()) :
    HasTypeEnv T G dst environment (freshenLocals src dst σ locals) := by
  intro localId scheme found
  rw [lookup_freshenLocals] at found
  obtain ⟨original, originalFound, rfl⟩ := Option.map_eq_some_iff.mp found
  obtain ⟨value, valueFound, generic⟩ := typed localId original originalFound
  refine ⟨value, valueFound, ?_⟩
  rw [freshenScheme_body (closed.lookup originalFound)]
  apply HasTypeVal_subst valid globals generic
  exact captureSubst_images images

end GneissCore
