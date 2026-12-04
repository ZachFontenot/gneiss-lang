import GneissCore.ValueSubstitution

namespace GneissCore

abbrev renameTy (ρ : Nat → Nat) : CoreType → CoreType := substTy (fun v => .var (ρ v))

def renameScheme (ρ : Nat → Nat) (scheme : TypeScheme) : TypeScheme :=
  ⟨scheme.vars.map ρ, renameTy ρ scheme.body⟩

/-- Renaming quantified variables preserves positional type application. -/
theorem substOfList_rename_keys (ρ : Nat → Nat) (injective : Function.Injective ρ)
    (bindings : List (Nat × CoreType)) (v : Nat) :
    substOfList (bindings.map (fun entry => (ρ entry.1, renameTy ρ entry.2))) (ρ v) =
      renameTy ρ (substOfList bindings v) := by
  induction bindings with
  | nil => simp [substOfList, renameTy]
  | cons entry bindings ih =>
    by_cases same : v = entry.1
    · subst v
      cases entry
      simp [substOfList]
    · have targetDifferent : ρ v ≠ ρ entry.1 := fun h => same (injective h)
      simp only [List.map_cons, substOfList, List.lookup,
        beq_eq_false_iff_ne.mpr same, beq_eq_false_iff_ne.mpr targetDifferent]
      exact ih

theorem renameTy_instantiate (ρ : Nat → Nat) (injective : Function.Injective ρ)
    (params : List Nat) (args : List CoreType) (ty : CoreType) :
    renameTy ρ (substTy (substOfList (params.zip args)) ty) =
      substTy (substOfList ((params.map ρ).zip (args.map (renameTy ρ)))) (renameTy ρ ty) := by
  simp only [renameTy, substTy_comp, List.zip_map]
  apply congrArg (fun σ => substTy σ ty)
  funext v
  have mapped : (Prod.map ρ (renameTy ρ)) =
      (fun entry : Nat × CoreType => (ρ entry.1, renameTy ρ entry.2)) := by
    funext entry
    cases entry
    rfl
  rw [mapped]
  simpa only [substTy_var] using (substOfList_rename_keys ρ injective (params.zip args) v).symm

theorem checkTy_rename (ρ : Nat → Nat) (checked : checkTy T vs ty = .ok ()) :
    checkTy T (vs.map ρ) (renameTy ρ ty) = .ok () := by
  apply checkTy_subst _ _ _ _ _ checked
  intro v member
  simp [checkTy, require, List.mem_map_of_mem member]

theorem semInstantiate_rename (ρ : Nat → Nat) (injective : Function.Injective ρ)
    (instantiated : semInstantiate T vs scheme args = .ok ty) :
    semInstantiate T (vs.map ρ) (renameScheme ρ scheme) (args.map (renameTy ρ)) =
      .ok (renameTy ρ ty) := by
  have spec := semInstantiate_spec.mp instantiated
  apply semInstantiate_spec.mpr
  refine ⟨by simpa [renameScheme] using spec.1, ?_, checkTy_rename ρ spec.2.2.1, ?_⟩
  · intro arg member
    obtain ⟨original, sourceMember, equal⟩ := List.mem_map.mp member
    rw [← equal]
    exact checkTy_rename ρ (spec.2.1 original sourceMember)
  · rw [spec.2.2.2]
    exact renameTy_instantiate ρ injective scheme.vars args scheme.body

theorem extendVars_rename (ρ : Nat → Nat) (injective : Function.Injective ρ)
    (extended : extendVars vs params = .ok inner) :
    extendVars (vs.map ρ) (params.map ρ) = .ok (inner.map ρ) := by
  induction params generalizing vs inner with
  | nil =>
    have equal : vs = inner := by simpa [extendVars, pure, Except.pure] using extended
    subst inner
    rfl
  | cons p params ih =>
    rw [extendVars_cons] at extended
    have absent : p ∉ vs := by
      intro member
      simp [require, member, bind, Except.bind] at extended
    have targetAbsent : ρ p ∉ vs.map ρ := by
      intro member
      obtain ⟨v, member, equal⟩ := List.mem_map.mp member
      exact absent (injective equal ▸ member)
    have rest : extendVars (p :: vs) params = .ok inner := by
      simpa [require, absent, bind, Except.bind] using extended
    simpa [extendVars_cons, require, targetAbsent, bind, Except.bind] using ih rest

mutual
/-- Rename type variables, including local quantifier binders. -/
def renameExpr (ρ : Nat → Nat) : CoreExpr → CoreExpr
  | .lit value => .lit value
  | .localVar id args => .localVar id (args.map (renameTy ρ))
  | .globalVar id args => .globalVar id (args.map (renameTy ρ))
  | .ctor id args => .ctor id (args.map (renameTy ρ))
  | .prim op args => .prim op (args.map (renameTy ρ))
  | .lam id ty body => .lam id (renameTy ρ ty) (renameExpr ρ body)
  | .app func arg => .app (renameExpr ρ func) (renameExpr ρ arg)
  | .letExpr id params ty rhs body =>
    .letExpr id (params.map ρ) (renameTy ρ ty)
      (renameExpr ρ rhs) (renameExpr ρ body)
  | .letRec params bindings body =>
    .letRec (params.map ρ) (bindings.map (renameBinding ρ)) (renameExpr ρ body)
  | .ifExpr cond yes no => .ifExpr (renameExpr ρ cond) (renameExpr ρ yes) (renameExpr ρ no)
  | .caseExpr scrutinee a b arms default =>
    .caseExpr (renameExpr ρ scrutinee) (renameTy ρ a) (renameTy ρ b)
      (arms.map (renameArm ρ)) (match default with | none => none | some body => some (renameExpr ρ body))
  | .vecLit ty elements => .vecLit (renameTy ρ ty) (elements.map (renameExpr ρ))
termination_by expr => sizeOf expr
def renameBinding (ρ : Nat → Nat) : CoreRecBinding → CoreRecBinding
  | .mk id ty rhs => .mk id (renameTy ρ ty) (renameExpr ρ rhs)
termination_by binding => sizeOf binding
def renameArm (ρ : Nat → Nat) : CoreCaseArm → CoreCaseArm
  | .ctor id binders body =>
    .ctor id (binders.map (fun (localId, ty) => (localId, renameTy ρ ty))) (renameExpr ρ body)
  | .lit value body => .lit value (renameExpr ρ body)
termination_by arm => sizeOf arm
end

mutual
@[simp] theorem erase_renameExpr (ρ : Nat → Nat) (expr : CoreExpr) :
    erase (renameExpr ρ expr) = erase expr := by
  cases expr with
  | lit | localVar | globalVar | ctor | prim => simp [renameExpr, erase]
  | lam id ty body => simp [renameExpr, erase, erase_renameExpr ρ body]
  | app func arg => simp [renameExpr, erase, erase_renameExpr ρ func, erase_renameExpr ρ arg]
  | letExpr id params ty rhs body =>
    simp [renameExpr, erase, erase_renameExpr ρ rhs, erase_renameExpr ρ body]
  | letRec params bindings body =>
    simp only [renameExpr, erase, List.map_map, ErasedExpr.letRec.injEq]
    constructor
    · apply List.map_congr_left
      intro binding hb
      exact erase_renameBinding ρ binding
    · exact erase_renameExpr ρ body
  | ifExpr cond yes no =>
    simp [renameExpr, erase, erase_renameExpr ρ cond, erase_renameExpr ρ yes, erase_renameExpr ρ no]
  | caseExpr scrutinee a b arms default =>
    cases default with
    | none =>
      simp only [renameExpr, erase, List.map_map, ErasedExpr.caseExpr.injEq]
      refine ⟨erase_renameExpr ρ scrutinee, ?_, trivial⟩
      apply List.map_congr_left
      intro arm ha
      exact erase_renameArm ρ arm
    | some body =>
      simp only [renameExpr, erase, List.map_map, ErasedExpr.caseExpr.injEq, Option.some.injEq]
      refine ⟨erase_renameExpr ρ scrutinee, ?_, erase_renameExpr ρ body⟩
      apply List.map_congr_left
      intro arm ha
      exact erase_renameArm ρ arm
  | vecLit ty elements =>
    simp only [renameExpr, erase, List.map_map, ErasedExpr.vecLit.injEq]
    apply List.map_congr_left
    intro element he
    exact erase_renameExpr ρ element
termination_by sizeOf expr
@[simp] theorem erase_renameBinding (ρ : Nat → Nat) (binding : CoreRecBinding) :
    eraseBinding (renameBinding ρ binding) = eraseBinding binding := by
  cases binding with
  | mk id ty rhs => simp [renameBinding, eraseBinding, erase_renameExpr ρ rhs]
termination_by sizeOf binding
@[simp] theorem erase_renameArm (ρ : Nat → Nat) (arm : CoreCaseArm) :
    eraseArm (renameArm ρ arm) = eraseArm arm := by
  cases arm with
  | ctor id binders body => simp [renameArm, eraseArm, List.map_map, erase_renameExpr ρ body]
  | lit value body => simp [renameArm, eraseArm, erase_renameExpr ρ body]
termination_by sizeOf arm
end

def renameLocals (ρ : Nat → Nat) (locals : Locals) : Locals :=
  locals.map (fun (id, scheme) => (id, renameScheme ρ scheme))

theorem lookup_renameLocals (ρ : Nat → Nat) (locals : Locals) (id : LocalId) :
    lookup id (renameLocals ρ locals) = (lookup id locals).map (renameScheme ρ) := by
  induction locals with
  | nil => rfl
  | cons entry locals ih =>
    rcases entry with ⟨localId, scheme⟩
    simp only [renameLocals, List.map_cons, lookup, List.find?_cons]
    by_cases he : localId == id
    · simp [he]
    · simp only [he]
      exact ih

theorem bindLocal_rename {id : LocalId} (ρ : Nat → Nat)
    (h : bindLocal L id scheme = .ok inner) :
    bindLocal (renameLocals ρ L) id (renameScheme ρ scheme) = .ok (renameLocals ρ inner) := by
  simp only [bindLocal, bind, Except.bind] at h ⊢
  rw [lookup_renameLocals]
  cases hl : lookup id L with
  | none =>
    simp [hl, require, pure, Except.pure] at h ⊢
    rw [← h]
    rfl
  | some value => simp [hl, require] at h


@[simp] theorem renameScheme_mono (ρ : Nat → Nat) (ty : CoreType) :
    renameScheme ρ (.mono ty) = .mono (renameTy ρ ty) := rfl

def renameRecEnvs (ρ : Nat → Nat) (envs : Locals × Locals) : Locals × Locals :=
  (renameLocals ρ envs.1, renameLocals ρ envs.2)

theorem recLocalStep_rename (ρ : Nat → Nat) (src params : List Nat)
    (binding : CoreRecBinding) (envs result : Locals × Locals)
    (h : recLocalStep T src params envs binding = .ok result) :
    recLocalStep T (src.map ρ) (params.map ρ) (renameRecEnvs ρ envs)
      (renameBinding ρ binding) = .ok (renameRecEnvs ρ result) := by
  cases binding with
  | mk localId ty rhs =>
    cases ty <;> cases rhs <;> simp only [recLocalStep, bind, Except.bind,
      pure, Except.pure, throw] at h
    all_goals try contradiction
    rename_i input output param paramTy body
    simp only [renameBinding, renameExpr, renameTy, substTy, recLocalStep, bind, Except.bind,
      pure, Except.pure]
    cases ht : checkTy T src (.fun input output) with
    | error e => simp [ht] at h
    | ok u =>
      cases u
      have ht' := checkTy_rename ρ ht
      simp only [renameTy, substTy] at ht'
      rw [ht']
      simp only [ht] at h
      cases hm : bindLocal envs.1 localId ⟨[], .fun input output⟩ with
      | error e => simp [hm] at h
      | ok mono =>
        have hm' := bindLocal_rename ρ hm
        simp only [show TypeScheme.mk [] (.fun input output) = .mono (.fun input output) from rfl,
          renameScheme_mono, substTy] at hm'
        simp only [TypeScheme.mono] at hm'
        simp only [renameRecEnvs]
        rw [hm']
        simp only [hm] at h
        cases hp : bindLocal envs.2 localId ⟨params, .fun input output⟩ with
        | error e => simp [hp] at h
        | ok poly =>
          have hp' := bindLocal_rename ρ hp
          simp only [renameScheme, renameTy, substTy] at hp'
          rw [hp']
          simp only [hp, Except.ok.injEq] at h
          cases h
          rfl

theorem recLocals_rename (ρ : Nat → Nat) (injective : Function.Injective ρ)
    (h : recLocals T vs L params bindings = .ok (innerVars, mono, poly)) :
    recLocals T (vs.map ρ) (renameLocals ρ L) (params.map ρ)
      (bindings.map (renameBinding ρ)) =
      .ok (innerVars.map ρ, renameLocals ρ mono, renameLocals ρ poly) := by
  obtain ⟨nonempty, extended, folded⟩ := recLocals_spec.mp h
  apply recLocals_spec.mpr
  refine ⟨by simpa using nonempty, extendVars_rename ρ injective extended, ?_⟩
  exact foldlM_map_state (renameRecEnvs ρ) (renameBinding ρ) bindings
    (fun binding _ envs result checked => recLocalStep_rename ρ innerVars params
      binding envs result checked) (L, L) (mono, poly) folded

theorem semArmLocals_rename (ρ : Nat → Nat) (src : List Nat)
    (valid : WellScopedTypeEnv T)
    (scrutineeChecked : checkTy T src a = .ok ())
    (h : semArmLocals T src L a arm = .ok inner) :
    semArmLocals T (src.map ρ) (renameLocals ρ L) (renameTy ρ a) (renameArm ρ arm) =
      .ok (renameLocals ρ inner) := by
  cases arm with
  | lit literal body =>
    simp only [semArmLocals, bind, Except.bind] at h
    have ha : a = literal.ty := by
      by_cases hn : a = literal.ty
      · exact hn
      have hf : (literal.ty == a) = false := beq_eq_false_iff_ne.mpr (Ne.symm hn)
      simp [hf, require] at h
    subst a
    have hl : renameTy ρ literal.ty = literal.ty := by cases literal <;> simp [Literal.ty, renameTy]
    simp [require, pure, Except.pure] at h
    subst inner
    simp [renameArm, semArmLocals, hl, require, pure, Except.pure, bind, Except.bind]
  | ctor ctor binders body =>
    cases a <;> simp only [semArmLocals] at h
    all_goals try contradiction
    rename_i id args
    simp only [bind, Except.bind] at h
    cases hi : require (id == ctor.ty) "wrong Core constructor arm" with
    | error e => simp [hi] at h
    | ok u =>
      simp only [hi] at h
      cases hd : (typeDecl T id).toExcept "unknown Core TypeId" with
      | error e => simp [hd] at h
      | ok decl =>
        simp only [hd] at h
        cases hc : (decl.ctors.find? (fun c => c.id == ctor)).toExcept "unknown Core case constructor" with
        | error e => simp [hc] at h
        | ok c =>
          simp only [hc] at h
          cases hn : require (binders.length == c.fields.length) "Core case field count mismatch" with
          | error e => simp [hn] at h
          | ok u =>
            simp only [hn] at h
            simp only [renameArm, renameTy, substTy, semArmLocals, bind, Except.bind, hi, hd, hc,
              List.length_map, hn]
            rw [List.zip_map_left]
            apply foldlM_map_state (renameLocals ρ)
              (Prod.map (fun (binder : LocalId × CoreType) => (binder.1, renameTy ρ binder.2)) _root_.id) (binders.zip c.fields) _ L inner h
            intro pair hp acc result hstep
            rcases pair with ⟨⟨localId, ty⟩, field⟩
            dsimp only [Prod.map, _root_.id]
            cases ht : checkTy T src ty with
            | error e => simp [ht] at hstep
            | ok u =>
              cases u
              rw [checkTy_rename ρ ht]
              simp only [ht] at hstep
              cases he : require (ty == substTy (substOfList (decl.params.zip args)) field)
                  "Core type mismatch" with
              | error e => simp [he] at hstep
              | ok u =>
                have eq : ty = substTy (substOfList (decl.params.zip args)) field := by
                  simpa [require] using he
                have fieldClosed : TyClosedIn decl.params field :=
                  valid id decl (optionExcept_ok hd) c
                    (List.mem_of_find?_eq_some (optionExcept_ok hc)) field
                    (List.of_mem_zip hp).2
                have comm : renameTy ρ ty =
                    substTy (substOfList (decl.params.zip (args.map (renameTy ρ)))) field := by
                  rw [eq]
                  apply instantiateType_subst (fun v => .var (ρ v)) ⟨decl.params, field⟩ args _ fieldClosed
                  simp only [checkTy, bind, Except.bind, hd] at scrutineeChecked
                  cases harity : require (args.length == decl.params.length)
                      "Core type constructor arity mismatch" with
                  | error e => simp [harity] at scrutineeChecked
                  | ok u =>
                    have hl : args.length = decl.params.length := by simpa [require] using harity
                    exact hl.symm
                rw [comm]
                simp only [beq_self_eq_true, require, ↓reduceIte]
                rw [← comm]
                change bindLocal (renameLocals ρ acc) localId (.mono (renameTy ρ ty)) = _
                rw [← renameScheme_mono]
                exact bindLocal_rename ρ (by simpa [he, TypeScheme.mono] using hstep)


theorem exhaustive_renameArms {default : Option CoreExpr} (ρ : Nat → Nat) :
    exhaustive T a (arms.map (renameArm ρ)) default = exhaustive T a arms default := by
  simp only [exhaustive, List.forIn_map]
  congr 2
  funext arm state
  cases arm <;> simp only [renameArm]

theorem exhaustive_rename {default : Option CoreExpr} (ρ : Nat → Nat)
    (h : exhaustive T a arms default = .ok ()) :
    exhaustive T (renameTy ρ a) (arms.map (renameArm ρ))
      (default.map (renameExpr ρ)) = .ok () := by
  rw [exhaustive_renameArms]
  cases a with
  | prim p => simpa only [exhaustive, substTy, Option.isSome_map] using h
  | adt id args => simpa only [exhaustive, substTy, Option.isSome_map] using h
  | var v | «fun» input output | vec elem | intMap elem | strMap elem
  | chan elem | task elem | selectArm elem =>
    simp only [exhaustive, bind, Except.bind] at h
    split at h <;> contradiction

/-- Injective type-variable renaming preserves source typing and all binders. -/
theorem HasType_rename (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasType T G L vs expr ty) (ρ : Nat → Nat) (injective : Function.Injective ρ) :
    HasType T G (renameLocals ρ L) (vs.map ρ) (renameExpr ρ expr) (renameTy ρ ty) := by
  have images : ∀ (vs : List Nat) v, v ∈ vs → checkTy T (vs.map ρ) (.var (ρ v)) = .ok () := by
    intro vs v member
    simp [checkTy, require, List.mem_map_of_mem member]
  induction typed with
  | @lit L vs literal =>
    simp only [renameExpr]
    have unchanged : renameTy ρ literal.ty = literal.ty := by cases literal <;> simp [Literal.ty]
    rw [unchanged]
    exact .lit
  | localVar found inst =>
    simp only [renameExpr]
    exact .localVar (by rw [lookup_renameLocals, found]; rfl) (semInstantiate_rename ρ injective inst)
  | globalVar found inst =>
    simp only [renameExpr]
    exact .globalVar found (semInstantiate_closed_subst _ _ _ (images _) (globals _ _ found) inst)
  | ctor scheme inst =>
    simp only [renameExpr]
    exact .ctor scheme (semInstantiate_closed_subst _ _ _ (images _) (semCtorScheme_closed valid scheme) inst)
  | prim scheme inst =>
    simp only [renameExpr]
    exact .prim scheme (semInstantiate_closed_subst _ _ _ (images _) (primSignature_closed scheme) inst)
  | lam checked bound body ih =>
    simp only [renameExpr, renameTy, substTy]
    apply HasType.lam (checkTy_rename ρ checked)
    · exact bindLocal_rename ρ bound
    · exact ih
  | app func arg ihFunc ihArg =>
    simp only [renameExpr]
    exact .app (by simpa only [renameTy, substTy] using ihFunc) ihArg
  | letExpr extended checked rhsTyped bound bodyTyped resultChecked vr ihRhs ihBody =>
    simp only [renameExpr]
    exact .letExpr (extendVars_rename ρ injective extended) (checkTy_rename ρ checked)
      ihRhs (bindLocal_rename ρ bound) ihBody (checkTy_rename ρ resultChecked)
      (by simpa [valueRestricted, List.isEmpty_map, isNonExpansive_of_erase_eq (erase_renameExpr ρ _)] using vr)
  | letRec grouped bindingsTyped bodyTyped checked ihBindings ihBody =>
    simp only [renameExpr]
    apply HasType.letRec (recLocals_rename ρ injective grouped)
    · intro binding member
      obtain ⟨original, sourceMember, equal⟩ := List.mem_map.mp member
      rw [← equal]
      have h := ihBindings original sourceMember
      cases original
      simpa only [renameBinding, CoreRecBinding.rhs, CoreRecBinding.ty] using h
    · exact ihBody
    · exact checkTy_rename ρ checked
  | ifExpr cond yes no ihCond ihYes ihNo =>
    simp only [renameExpr]
    exact .ifExpr (by simpa only [renameTy, substTy] using ihCond) ihYes ihNo
  | @caseExpr vs a b L scrutinee arms default checked resultChecked scrutineeTyped covered armEnvs armsTyped defaultTyped ihScrutinee ihArms ihDefault =>
    have envEq : ∀ arm ∈ arms,
        semArmEnv T (vs.map ρ) (renameLocals ρ L) (renameTy ρ a) (renameArm ρ arm) =
          renameLocals ρ (semArmEnv T vs L a arm) := by
      intro arm member
      simp only [semArmEnv, semArmLocals_rename ρ vs valid checked (armEnvs arm member)]
    have expressionEq : renameExpr ρ (.caseExpr scrutinee a b arms default) =
        .caseExpr (renameExpr ρ scrutinee) (renameTy ρ a) (renameTy ρ b)
          (arms.map (renameArm ρ)) (default.map (renameExpr ρ)) := by
      cases default <;> simp only [renameExpr, Option.map]
    rw [expressionEq]
    apply HasType.caseExpr (checkTy_rename ρ checked) (checkTy_rename ρ resultChecked)
      ihScrutinee (exhaustive_rename ρ covered)
    · intro arm member
      obtain ⟨original, sourceMember, equal⟩ := List.mem_map.mp member
      rw [← equal, envEq original sourceMember]
      exact semArmLocals_rename ρ vs valid checked (armEnvs original sourceMember)
    · intro arm member
      obtain ⟨original, sourceMember, equal⟩ := List.mem_map.mp member
      rw [← equal, envEq original sourceMember]
      have h := ihArms original sourceMember
      cases original <;> simpa only [renameArm, armBody] using h
    · intro body member
      obtain ⟨original, sourceMember, equal⟩ := Option.map_eq_some_iff.mp member
      rw [← equal]
      exact ihDefault original sourceMember
  | vecLit checked elements ih =>
    simp only [renameExpr, renameTy, substTy]
    apply HasType.vecLit (checkTy_rename ρ checked)
    intro element member
    obtain ⟨original, sourceMember, equal⟩ := List.mem_map.mp member
    rw [← equal]
    exact ih original sourceMember

end GneissCore
