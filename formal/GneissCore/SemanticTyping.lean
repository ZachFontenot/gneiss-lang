import GneissCore.Verify
import GneissCore.Erasure

namespace GneissCore

/-- Successful monadic traversal is exactly pointwise successful checking. -/
theorem list_forM_ok_iff (xs : List α) (f : α → Except String Unit) :
    xs.forM f = .ok () ↔ ∀ x ∈ xs, f x = .ok () := by
  change forM xs f = .ok () ↔ _
  induction xs with
  | nil => simp [List.forM_nil, pure, Except.pure]
  | cons x xs ih =>
    simp only [List.forM_cons, bind, Except.bind]
    cases hx : f x with
    | error message => simp [hx]
    | ok value => cases value; simp [hx, ih]

/-- Substitution changes variables, never nominal constructor identities or arities. -/
theorem checkTy_subst (σ : Nat → CoreType) (src dst : List Nat)
    (hσ : ∀ v ∈ src, checkTy T dst (σ v) = .ok ()) (ty : CoreType)
    (ht : checkTy T src ty = .ok ()) : checkTy T dst (substTy σ ty) = .ok () := by
  cases ty with
  | prim p => simp [checkTy]
  | var v =>
    simp only [substTy]
    apply hσ v
    simpa [checkTy, require] using ht
  | «fun» a b =>
    simp only [checkTy, substTy, bind, Except.bind] at ht ⊢
    cases ha : checkTy T src a with
    | error e => simp [ha] at ht
    | ok u =>
      cases u
      rw [checkTy_subst σ src dst hσ a ha]
      exact checkTy_subst σ src dst hσ b (by simpa [ha] using ht)
  | vec a => simpa [checkTy, substTy] using checkTy_subst σ src dst hσ a (by simpa [checkTy] using ht)
  | intMap a => simpa [checkTy, substTy] using checkTy_subst σ src dst hσ a (by simpa [checkTy] using ht)
  | fiber a | chan a | strMap a => simpa [checkTy, substTy] using checkTy_subst σ src dst hσ a (by simpa [checkTy] using ht)
  | adt id args =>
    simp only [checkTy, substTy, bind, Except.bind] at ht ⊢
    cases hd : (typeDecl T id).toExcept "unknown Core TypeId" with
    | error e => simp [hd] at ht
    | ok decl =>
      simp only [hd, List.length_map] at ht ⊢
      cases hl : require (args.length == decl.params.length) "Core type constructor arity mismatch" with
      | error e => simp [hl] at ht
      | ok u =>
        simp only [hl] at ht ⊢
        apply (list_forM_ok_iff _ _).mpr
        intro value hv
        obtain ⟨original, ho, he⟩ := List.mem_map.mp value.property
        rw [← he]
        apply checkTy_subst σ src dst hσ original
        exact (list_forM_ok_iff _ _).mp ht ⟨original, ho⟩ (List.mem_attach _ _)
termination_by sizeOf ty

/-- The executable well-formedness check implies lexical type-variable closure. -/
theorem checkTy_closed (ty : CoreType) (ht : checkTy T vs ty = .ok ()) :
    TyClosedIn vs ty := by
  cases ty with
  | prim p =>
    simp only [TyClosedIn]
  | var v => simpa [checkTy, require, TyClosedIn] using ht
  | «fun» a b =>
    simp only [TyClosedIn] at *
    simp only [checkTy, bind, Except.bind] at ht
    cases ha : checkTy T vs a with
    | error e => simp [ha] at ht
    | ok u =>
      cases u
      exact ⟨checkTy_closed a ha, checkTy_closed b (by simpa [ha] using ht)⟩
  | vec a =>
    simp only [TyClosedIn] at *
    exact checkTy_closed a (by simpa [checkTy] using ht)
  | intMap a =>
    simp only [TyClosedIn] at *
    exact checkTy_closed a (by simpa [checkTy] using ht)
  | fiber a | chan a | strMap a =>
    simp only [TyClosedIn] at *
    exact checkTy_closed a (by simpa [checkTy] using ht)
  | adt id args =>
    simp only [TyClosedIn] at *
    simp only [checkTy, bind, Except.bind] at ht
    split at ht <;> try contradiction
    split at ht <;> try contradiction
    intro arg ha
    exact checkTy_closed arg ((list_forM_ok_iff _ _).mp ht ⟨arg, ha⟩ (List.mem_attach _ _))
termination_by sizeOf ty

/-- A type observes only substitutions on variables in its lexical scope. -/
theorem substTy_congr (σ ρ : Nat → CoreType) (vs : List Nat) (ty : CoreType)
    (closed : TyClosedIn vs ty) (agree : ∀ v ∈ vs, σ v = ρ v) :
    substTy σ ty = substTy ρ ty := by
  cases ty with
  | prim p =>
    simp only [TyClosedIn] at *
    simp
  | var v =>
    simp only [TyClosedIn] at *
    simpa only [substTy] using agree v closed
  | «fun» a b =>
    simp only [TyClosedIn] at *
    simp only [substTy]
    rw [substTy_congr σ ρ vs a closed.1 agree, substTy_congr σ ρ vs b closed.2 agree]
  | vec a =>
    simp only [TyClosedIn] at *
    simp only [substTy]; rw [substTy_congr σ ρ vs a closed agree]
  | intMap a =>
    simp only [TyClosedIn] at *
    simp only [substTy]; rw [substTy_congr σ ρ vs a closed agree]
  | fiber a | chan a | strMap a =>
    simp only [TyClosedIn] at *
    simp only [substTy]; rw [substTy_congr σ ρ vs a closed agree]
  | adt id args =>
    simp only [TyClosedIn] at *
    simp only [substTy, CoreType.adt.injEq, true_and]
    exact List.map_congr_left (fun arg ha => substTy_congr σ ρ vs arg (closed arg ha) agree)
termination_by sizeOf ty

/-- Composition is simultaneous: replacements are traversed by the outer map. -/
theorem substTy_comp (σ ρ : Nat → CoreType) (ty : CoreType) :
    substTy σ (substTy ρ ty) = substTy (fun v => substTy σ (ρ v)) ty := by
  cases ty with
  | prim p => simp
  | var v => simp
  | «fun» a b => simp [substTy, substTy_comp σ ρ a, substTy_comp σ ρ b]
  | vec a => simp [substTy, substTy_comp σ ρ a]
  | intMap a => simp [substTy, substTy_comp σ ρ a]
  | fiber a | chan a | strMap a => simp [substTy, substTy_comp σ ρ a]
  | adt id args =>
    simp only [substTy, List.map_map, CoreType.adt.injEq, true_and]
    exact List.map_congr_left (fun arg _ => substTy_comp σ ρ arg)
termination_by sizeOf ty

/-- Closed types do not change under any substitution. -/
theorem substTy_of_closed (σ : Nat → CoreType) (ty : CoreType)
    (closed : TyClosedIn [] ty) : substTy σ ty = ty := by
  rw [substTy_congr σ CoreType.var [] ty closed (by simp), substTy_id]

/-- Instantiation commutes with an outer substitution on all quantified variables. -/
theorem substOfList_zip_map (σ : Nat → CoreType) (params : List Nat) (args : List CoreType)
    (arity : params.length = args.length) (v : Nat) (hv : v ∈ params) :
    substTy σ (substOfList (params.zip args) v) =
      substOfList (params.zip (args.map (substTy σ))) v := by
  induction params generalizing args with
  | nil => simp at hv
  | cons param params ih =>
    cases args with
    | nil => simp at arity
    | cons arg args =>
      by_cases he : v = param
      · subst v; simp [substOfList]
      · simp only [List.mem_cons] at hv
        have hv' : v ∈ params := hv.resolve_left he
        have ha : params.length = args.length := by simpa using arity
        simpa [substOfList, List.lookup, show (v == param) = false from beq_eq_false_iff_ne.mpr he] using ih args ha hv'

theorem instantiateType_subst (σ : Nat → CoreType) (scheme : TypeScheme)
    (args : List CoreType) (arity : scheme.vars.length = args.length)
    (closed : TyClosedIn scheme.vars scheme.body) :
    substTy σ (substTy (substOfList (scheme.vars.zip args)) scheme.body) =
      substTy (substOfList (scheme.vars.zip (args.map (substTy σ)))) scheme.body := by
  rw [substTy_comp]
  exact substTy_congr _ _ scheme.vars scheme.body closed
    (fun v hv => substOfList_zip_map σ scheme.vars args arity v hv)

/-- A closed scheme can be instantiated after substituting its supplied arguments. -/
theorem semInstantiate_closed_subst (σ : Nat → CoreType) (src dst : List Nat)
    (hσ : ∀ v ∈ src, checkTy T dst (σ v) = .ok ())
    (closed : TyClosedIn scheme.vars scheme.body)
    (h : semInstantiate T src scheme args = .ok ty) :
    semInstantiate T dst scheme (args.map (substTy σ)) = .ok (substTy σ ty) := by
  simp only [semInstantiate, bind, Except.bind] at h ⊢
  cases ha : require (scheme.vars.length == args.length) "Core type application arity mismatch" with
  | error e => simp [ha] at h
  | ok u =>
    have arity : scheme.vars.length = args.length := by
      simpa [require] using ha
    simp only [ha, List.length_map] at h ⊢
    cases hargs : args.forM (checkTy T src) with
    | error e => simp [hargs] at h
    | ok u =>
      have hargs' : (args.map (substTy σ)).forM (checkTy T dst) = .ok () := by
        apply (list_forM_ok_iff _ _).mpr
        intro value hv
        obtain ⟨original, ho, rfl⟩ := List.mem_map.mp hv
        apply checkTy_subst σ src dst hσ original
        cases u
        exact (list_forM_ok_iff _ _).mp hargs original ho
      rw [hargs']
      simp only [hargs] at h
      cases hty : checkTy T src (substTy (substOfList (scheme.vars.zip args)) scheme.body) with
      | error e => simp [hty] at h
      | ok u =>
        cases u
        have hresult := checkTy_subst σ src dst hσ _ hty
        rw [instantiateType_subst σ scheme args arity closed] at hresult
        rw [hresult]
        simp only [hty, pure, Except.pure, Except.ok.injEq] at h
        subst ty
        rw [instantiateType_subst σ scheme args arity closed]
        rfl

/-- Quantifier binders shield the scheme body from an outer substitution. -/
def substScheme (σ : Nat → CoreType) (scheme : TypeScheme) : TypeScheme :=
  ⟨scheme.vars, substTy (shadowTySubst scheme.vars σ) scheme.body⟩

def substLocals (σ : Nat → CoreType) (locals : Locals) : Locals :=
  locals.map (fun (id, scheme) => (id, substScheme σ scheme))

theorem substOfList_zip_absent (params : List Nat) (args : List CoreType)
    (v : Nat) (hv : v ∉ params) : substOfList (params.zip args) v = .var v := by
  induction params generalizing args with
  | nil => simp [substOfList]
  | cons param params ih =>
    cases args with
    | nil => simp [substOfList]
    | cons arg args =>
      have he : v ≠ param := fun h => hv (by simp [h])
      have hs : v ∉ params := fun h => hv (by simp [h])
      simpa [substOfList, List.lookup, show (v == param) = false from beq_eq_false_iff_ne.mpr he]
        using ih args hs

/-- Instantiating quantified variables leaves a disjoint scope unchanged. -/
theorem instantiateType_disjoint (params : List Nat) (args : List CoreType)
    (ty : CoreType) (closed : TyClosedIn vs ty)
    (fresh : ∀ v ∈ vs, v ∉ params) :
    substTy (substOfList (params.zip args)) ty = ty := by
  rw [substTy_congr _ CoreType.var vs ty closed
    (fun v hv => substOfList_zip_absent params args v (fresh v hv)), substTy_id]

/-- Substitution commutes with local polymorphic instantiation when the target
    scope is fresh for the local scheme's quantifiers. -/
theorem instantiateLocalType_subst (σ : Nat → CoreType) (src dst : List Nat)
    (images : ∀ v ∈ src, TyClosedIn dst (σ v))
    (scheme : TypeScheme) (args : List CoreType) (arity : scheme.vars.length = args.length)
    (closed : TyClosedIn (scheme.vars ++ src) scheme.body)
    (fresh : ∀ v ∈ dst, v ∉ scheme.vars) :
    substTy σ (substTy (substOfList (scheme.vars.zip args)) scheme.body) =
      substTy (substOfList (scheme.vars.zip (args.map (substTy σ))))
        (substScheme σ scheme).body := by
  simp only [substScheme, substTy_comp]
  apply substTy_congr _ _ (scheme.vars ++ src) scheme.body closed
  intro v hv
  by_cases hb : v ∈ scheme.vars
  · simp only [shadowTySubst, ite_eq_left hb, substTy_var]
    exact substOfList_zip_map σ scheme.vars args arity v hb
  · simp only [shadowTySubst, ite_eq_right hb]
    rw [substOfList_zip_absent scheme.vars args v hb, substTy_var]
    exact (instantiateType_disjoint scheme.vars (args.map (substTy σ)) (σ v)
      (images v ((List.mem_append.mp hv).resolve_left hb)) fresh).symm

/-- Local lookup and capture-avoiding type substitution commute. -/
theorem lookup_substLocals (σ : Nat → CoreType) (locals : Locals) (id : LocalId) :
    lookup id (substLocals σ locals) = (lookup id locals).map (substScheme σ) := by
  induction locals with
  | nil => rfl
  | cons entry locals ih =>
    rcases entry with ⟨localId, scheme⟩
    simp only [substLocals, List.map_cons, lookup, List.find?_cons]
    by_cases he : localId == id
    · simp [he]
    · simp only [he]
      exact ih

theorem semInstantiate_spec : semInstantiate T vs scheme args = .ok ty ↔
    scheme.vars.length = args.length ∧
    (∀ arg ∈ args, checkTy T vs arg = .ok ()) ∧
    checkTy T vs ty = .ok () ∧
    ty = substTy (substOfList (scheme.vars.zip args)) scheme.body := by
  simp only [semInstantiate, bind, Except.bind]
  cases ha : require (scheme.vars.length == args.length) "Core type application arity mismatch" with
  | error e =>
    have hn : scheme.vars.length ≠ args.length := by
      intro h; simp [require, h] at ha
    simp [hn]
  | ok u =>
    have arity : scheme.vars.length = args.length := by simpa [require] using ha
    simp only [arity, true_and]
    cases hargs : args.forM (checkTy T vs) with
    | error e =>
      have hn : ¬ ∀ arg ∈ args, checkTy T vs arg = .ok () := by
        intro h; have hh := (list_forM_ok_iff _ _).mpr h; simp [hargs] at hh
      simp [hn]
    | ok u =>
      cases u
      have checked := (list_forM_ok_iff _ _).mp hargs
      cases hr : checkTy T vs (substTy (substOfList (scheme.vars.zip args)) scheme.body) with
      | error e =>
        constructor
        · intro h; contradiction
        · intro ⟨_, ht, he⟩; rw [he, hr] at ht; contradiction
      | ok u =>
        cases u
        simp only [pure, Except.pure, Except.ok.injEq]
        constructor
        · intro he; exact ⟨checked, he ▸ hr, he.symm⟩
        · exact fun h => h.2.2.symm

/-- Capture-avoiding local scheme substitution preserves every valid instance. -/
theorem semInstantiate_local_subst (σ : Nat → CoreType) (src dst : List Nat)
    (hσ : ∀ v ∈ src, checkTy T dst (σ v) = .ok ())
    (closed : TyClosedIn (scheme.vars ++ src) scheme.body)
    (fresh : ∀ v ∈ dst, v ∉ scheme.vars)
    (h : semInstantiate T src scheme args = .ok ty) :
    semInstantiate T dst (substScheme σ scheme) (args.map (substTy σ)) = .ok (substTy σ ty) := by
  obtain ⟨arity, argsChecked, resultChecked, resultEq⟩ := semInstantiate_spec.mp h
  apply semInstantiate_spec.mpr
  refine ⟨by simpa [substScheme] using arity, ?_, checkTy_subst σ src dst hσ ty resultChecked, ?_⟩
  · intro arg ha
    obtain ⟨original, ho, rfl⟩ := List.mem_map.mp ha
    exact checkTy_subst σ src dst hσ original (argsChecked original ho)
  · rw [resultEq]
    exact instantiateLocalType_subst σ src dst
      (fun v hv => checkTy_closed _ (hσ v hv)) scheme args arity closed fresh

/-- Type-variable weakening changes neither nominal validation nor type syntax. -/
theorem checkTy_weaken (scope : ∀ v ∈ src, v ∈ dst) (ty : CoreType)
    (checked : checkTy T src ty = .ok ()) : checkTy T dst ty = .ok () := by
  have h := checkTy_subst CoreType.var src dst (T := T)
    (fun v hv => by simp [checkTy, require, scope v hv]) ty checked
  simpa using h

@[simp] theorem substScheme_mono (σ : Nat → CoreType) (ty : CoreType) :
    substScheme σ (.mono ty) = .mono (substTy σ ty) := by
  have hs : shadowTySubst [] σ = σ := by funext v; simp [shadowTySubst]
  simp [substScheme, TypeScheme.mono, hs]

/-- Local identity freshness is unaffected by substitution of scheme bodies. -/
theorem bindLocal_subst {id : LocalId} (σ : Nat → CoreType)
    (h : bindLocal L id scheme = .ok inner) :
    bindLocal (substLocals σ L) id (substScheme σ scheme) = .ok (substLocals σ inner) := by
  simp only [bindLocal, bind, Except.bind] at h ⊢
  rw [lookup_substLocals]
  cases hl : lookup id L with
  | none =>
    simp [hl, require, pure, Except.pure] at h ⊢
    rw [← h]
    rfl
  | some value => simp [hl, require] at h

/-- Lexical type parameters in primitive ABIs bind every body variable. -/
theorem primSignature_closed (h : primSignature op = some scheme) :
    TyClosedIn scheme.vars scheme.body := by
  unfold primSignature at h
  split at h <;> cases h <;> simp [arrows, TyClosedIn, List.range_succ]

theorem TyClosedIn_arrows (inputs : List CoreType) (result : CoreType)
    (fields : ∀ field ∈ inputs, TyClosedIn vs field) (output : TyClosedIn vs result) :
    TyClosedIn vs (arrows inputs result) := by
  induction inputs with
  | nil => exact output
  | cons input inputs ih =>
    simp only [arrows, List.foldr_cons, TyClosedIn]
    exact ⟨fields input (by simp), ih (fun field hf => fields field (by simp [hf]))⟩

/-- The nominal field-closure part of generation well-formedness. -/
def WellScopedTypeEnv (T : TypeEnv) : Prop :=
  ∀ id decl, typeDecl T id = some decl →
    ∀ ctor ∈ decl.ctors, ∀ field ∈ ctor.fields, TyClosedIn decl.params field

/-- A constructor ABI binds all variables in its fields and result. -/
theorem semCtorScheme_closed {id : CtorId} (valid : WellScopedTypeEnv T)
    (found : semCtorScheme T id = .ok scheme) : TyClosedIn scheme.vars scheme.body := by
  simp only [semCtorScheme, bind, Except.bind] at found
  cases hd : (typeDecl T id.ty).toExcept "unknown constructor type" with
  | error e => simp [hd] at found
  | ok decl =>
    simp only [hd] at found
    cases hc : (decl.ctors.find? (fun c => c.id == id)).toExcept "unknown constructor tag" with
    | error e => simp [hc] at found
    | ok ctor =>
      simp only [hc, pure, Except.pure, Except.ok.injEq] at found
      subst scheme
      apply TyClosedIn_arrows
      · exact valid id.ty decl (optionExcept_ok hd) ctor
          (List.mem_of_find?_eq_some (optionExcept_ok hc))
      · simp only [TyClosedIn]
        intro ty ht
        obtain ⟨v, hv, rfl⟩ := List.mem_map.mp ht
        simpa only [TyClosedIn] using hv

/-- A successful fold commutes with pointwise changes to elements and state. -/
theorem foldlM_map_state {f : α → β → Except String α}
    {g : γ → δ → Except String γ} (state : α → γ) (element : β → δ)
    (xs : List β)
    (step : ∀ x ∈ xs, ∀ a b, f a x = .ok b → g (state a) (element x) = .ok (state b))
    (a b : α) (h : xs.foldlM f a = .ok b) :
    (xs.map element).foldlM g (state a) = .ok (state b) := by
  induction xs generalizing a with
  | nil =>
    simp only [List.map_nil, List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h ⊢
    exact congrArg state h
  | cons x xs ih =>
    simp only [List.map_cons, List.foldlM_cons, bind, Except.bind] at h ⊢
    cases hf : f a x with
    | error e => simp [hf] at h
    | ok c =>
      rw [step x (by simp) a c hf]
      apply ih (fun y hy => step y (by simp [hy])) c
      simpa [hf] using h

/-- Substitution preserves the checked environment of a flat constructor arm. -/
theorem semArmLocals_subst (σ : Nat → CoreType) (src dst : List Nat)
    (valid : WellScopedTypeEnv T)
    (hσ : ∀ v ∈ src, checkTy T dst (σ v) = .ok ())
    (scrutineeChecked : checkTy T src a = .ok ())
    (h : semArmLocals T src L a arm = .ok inner) :
    semArmLocals T dst (substLocals σ L) (substTy σ a) (substArm σ arm) =
      .ok (substLocals σ inner) := by
  cases arm with
  | lit literal body =>
    simp only [semArmLocals, bind, Except.bind] at h
    have ha : a = literal.ty := by
      by_cases hn : a = literal.ty
      · exact hn
      have hf : (literal.ty == a) = false := beq_eq_false_iff_ne.mpr (Ne.symm hn)
      simp [hf, require] at h
    subst a
    have hl : substTy σ literal.ty = literal.ty := by cases literal <;> simp [Literal.ty]
    simp [require, pure, Except.pure] at h
    subst inner
    simp [substArm, semArmLocals, hl, require, pure, Except.pure, bind, Except.bind]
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
            simp only [substArm, substTy, semArmLocals, bind, Except.bind, hi, hd, hc,
              List.length_map, hn]
            rw [List.zip_map_left]
            apply foldlM_map_state (substLocals σ)
              (Prod.map (fun (binder : LocalId × CoreType) => (binder.1, substTy σ binder.2)) _root_.id) (binders.zip c.fields) _ L inner h
            intro pair hp acc result hstep
            rcases pair with ⟨⟨localId, ty⟩, field⟩
            dsimp only [Prod.map, _root_.id]
            cases ht : checkTy T src ty with
            | error e => simp [ht] at hstep
            | ok u =>
              cases u
              rw [checkTy_subst σ src dst hσ ty ht]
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
                have comm : substTy σ ty =
                    substTy (substOfList (decl.params.zip (args.map (substTy σ)))) field := by
                  rw [eq]
                  apply instantiateType_subst σ ⟨decl.params, field⟩ args _ fieldClosed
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
                change bindLocal (substLocals σ acc) localId (.mono (substTy σ ty)) = _
                rw [← substScheme_mono]
                exact bindLocal_subst σ (by simpa [he, TypeScheme.mono] using hstep)

/-- Case coverage depends on arm tags and literals, not annotation types or code. -/
theorem exhaustive_substArms {default : Option CoreExpr} (σ : Nat → CoreType) :
    exhaustive T a (arms.map (substArm σ)) default = exhaustive T a arms default := by
  simp only [exhaustive, List.forIn_map]
  congr 2
  funext arm state
  cases arm <;> simp only [substArm]

theorem exhaustive_subst {default : Option CoreExpr} (σ : Nat → CoreType)
    (h : exhaustive T a arms default = .ok ()) :
    exhaustive T (substTy σ a) (arms.map (substArm σ))
      (default.map (substExpr σ)) = .ok () := by
  rw [exhaustive_substArms]
  cases a with
  | prim p => simpa only [exhaustive, substTy, Option.isSome_map] using h
  | adt id args => simpa only [exhaustive, substTy, Option.isSome_map] using h
  | var v | «fun» input output | vec elem | intMap elem | fiber elem | chan elem | strMap elem =>
    simp only [exhaustive, bind, Except.bind] at h
    split at h <;> contradiction

/-- A recursive group uses monomorphic sibling assumptions inside its lambdas
    and quantified sibling assumptions in the enclosing body. -/
def substRecEnvs (σ : Nat → CoreType) (params : List Nat) (envs : Locals × Locals) :
    Locals × Locals :=
  (substLocals (shadowTySubst params σ) envs.1, substLocals σ envs.2)

theorem recLocalStep_subst (σ : Nat → CoreType) (src dst params : List Nat)
    (hσ : ∀ v ∈ src, checkTy T dst (shadowTySubst params σ v) = .ok ())
    (binding : CoreRecBinding) (envs result : Locals × Locals)
    (h : recLocalStep T src params envs binding = .ok result) :
    recLocalStep T dst params (substRecEnvs σ params envs)
      (substBinding (shadowTySubst params σ) binding) = .ok (substRecEnvs σ params result) := by
  cases binding with
  | mk localId ty rhs =>
    cases ty <;> cases rhs <;> simp only [recLocalStep, bind, Except.bind,
      pure, Except.pure, throw] at h
    all_goals try contradiction
    rename_i input output param paramTy body
    simp only [substBinding, substExpr, substTy, recLocalStep, bind, Except.bind,
      pure, Except.pure]
    cases ht : checkTy T src (.fun input output) with
    | error e => simp [ht] at h
    | ok u =>
      cases u
      have ht' := checkTy_subst (shadowTySubst params σ) src dst hσ (.fun input output) ht
      simp only [substTy] at ht'
      rw [ht']
      simp only [ht] at h
      cases hm : bindLocal envs.1 localId ⟨[], .fun input output⟩ with
      | error e => simp [hm] at h
      | ok mono =>
        have hm' := bindLocal_subst (shadowTySubst params σ) hm
        simp only [show TypeScheme.mk [] (.fun input output) = .mono (.fun input output) from rfl,
          substScheme_mono, substTy] at hm'
        simp only [TypeScheme.mono] at hm'
        simp only [substRecEnvs]
        rw [hm']
        simp only [hm] at h
        cases hp : bindLocal envs.2 localId ⟨params, .fun input output⟩ with
        | error e => simp [hp] at h
        | ok poly =>
          have hp' := bindLocal_subst σ hp
          simp only [substScheme, substTy] at hp'
          rw [hp']
          simp only [hp, Except.ok.injEq] at h
          cases h
          rfl

theorem recLocals_spec : recLocals T vs L params bindings = .ok (innerVars, mono, poly) ↔
    bindings ≠ [] ∧ extendVars vs params = .ok innerVars ∧
    bindings.foldlM (recLocalStep T innerVars params) (L, L) = .ok (mono, poly) := by
  simp only [recLocals, bind, Except.bind, pure, Except.pure]
  cases hn : require (!bindings.isEmpty) "empty Core recursive group" with
  | error e =>
    have empty : bindings = [] := by
      cases bindings with
      | nil => rfl
      | cons b bs => simp [require] at hn
    simp [empty]
  | ok u =>
    have nonempty : bindings ≠ [] := by
      intro empty; simp [empty, require] at hn
    cases hv : extendVars vs params with
    | error e => simp
    | ok inner =>
      simp only []
      cases hs : bindings.foldlM (recLocalStep T inner params) (L, L) with
      | error e =>
        constructor
        · intro h; contradiction
        · intro ⟨_, hi, hfold⟩
          cases Except.ok.inj hi
          rw [hs] at hfold
          contradiction
      | ok envs =>
        rcases envs with ⟨m, p⟩
        simp only [Except.ok.injEq, Prod.mk.injEq]
        constructor
        · intro ⟨hi, hm, hp⟩
          cases hi; cases hm; cases hp
          exact ⟨nonempty, rfl, hs⟩
        · intro ⟨_, hi, hf⟩
          cases hi
          rw [hs] at hf
          cases Except.ok.inj hf
          exact ⟨rfl, rfl, rfl⟩

/-- Full recursive-group environment substitution, including all sibling bindings. -/
theorem recLocals_subst (σ : Nat → CoreType) (src dst params : List Nat)
    (h : recLocals T src L params bindings = .ok (innerVars, mono, poly))
    (targetVars : extendVars dst params = .ok targetInner)
    (images : ∀ v ∈ innerVars, checkTy T targetInner (shadowTySubst params σ v) = .ok ())
    (outer : substLocals (shadowTySubst params σ) L = substLocals σ L) :
    recLocals T dst (substLocals σ L) params
      (bindings.map (substBinding (shadowTySubst params σ))) =
      .ok (targetInner, substLocals (shadowTySubst params σ) mono, substLocals σ poly) := by
  obtain ⟨nonempty, _, folded⟩ := recLocals_spec.mp h
  apply recLocals_spec.mpr
  refine ⟨by simpa using nonempty, targetVars, ?_⟩
  have transported := foldlM_map_state (substRecEnvs σ params)
    (substBinding (shadowTySubst params σ)) bindings
    (fun binding _ envs result checked => recLocalStep_subst σ innerVars targetInner params
      images binding envs result checked) (L, L) (mono, poly) folded
  simpa only [substRecEnvs, outer] using transported

/-- Closing substitutions introduce no free variables and cannot capture a
    nested scheme quantifier. Identity images remain useful under binders. -/
def SafeSubst (σ : Nat → CoreType) : Prop :=
  ∀ v, σ v = .var v ∨ TyClosedIn [] (σ v)

theorem SafeSubst.shadow (safe : SafeSubst σ) (params : List Nat) :
    SafeSubst (shadowTySubst params σ) := by
  intro v
  by_cases hv : v ∈ params
  · exact Or.inl (by simp [shadowTySubst, hv])
  · simpa [shadowTySubst, hv] using safe v

theorem instantiateLocalType_safe_subst (safe : SafeSubst σ)
    (arity : scheme.vars.length = args.length) :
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
    rcases safe v with hi | hc
    · rw [hi, substTy_var, substOfList_zip_absent scheme.vars _ v hb]
    · exact (substTy_of_closed _ _ hc).symm

theorem semInstantiate_safe_subst (safe : SafeSubst σ)
    (hσ : ∀ v ∈ src, checkTy T dst (σ v) = .ok ())
    (h : semInstantiate T src scheme args = .ok ty) :
    semInstantiate T dst (substScheme σ scheme) (args.map (substTy σ)) = .ok (substTy σ ty) := by
  obtain ⟨arity, argsChecked, resultChecked, resultEq⟩ := semInstantiate_spec.mp h
  apply semInstantiate_spec.mpr
  refine ⟨by simpa [substScheme] using arity, ?_, checkTy_subst σ src dst hσ ty resultChecked, ?_⟩
  · intro arg ha
    obtain ⟨original, ho, rfl⟩ := List.mem_map.mp ha
    exact checkTy_subst σ src dst hσ original (argsChecked original ho)
  · rw [resultEq]
    exact instantiateLocalType_safe_subst safe arity

theorem extendVars_cons (vs : List Nat) (p : Nat) (ps : List Nat) :
    extendVars vs (p :: ps) = (do
      require (!vs.contains p) "duplicate or shadowed Core type binder"
      extendVars (p :: vs) ps) := by
  simp only [extendVars, List.foldlM_cons, bind, Except.bind]
  cases h : require (!vs.contains p) "duplicate or shadowed Core type binder" <;> simp [pure, Except.pure]

/-- The scope extension adds exactly its new parameters. -/
theorem extendVars_scope (h : extendVars vs params = .ok inner) :
    inner = params.reverse ++ vs := by
  induction params generalizing vs with
  | nil => simpa [extendVars, pure, Except.pure] using h.symm
  | cons p ps ih =>
    rw [extendVars_cons] at h
    simp only [bind, Except.bind] at h
    split at h <;> try contradiction
    simpa using ih h

theorem extendVars_fresh (h : extendVars vs params = .ok inner) :
    ∀ p ∈ params, p ∉ vs := by
  induction params generalizing vs with
  | nil => simp
  | cons p ps ih =>
    rw [extendVars_cons] at h
    simp only [bind, Except.bind] at h
    cases hp : require (!vs.contains p) "duplicate or shadowed Core type binder" with
    | error e => simp only [hp] at h; contradiction
    | ok u =>
      have fresh : p ∉ vs := by simpa [require] using hp
      simp only [hp] at h
      intro q hq
      rcases List.mem_cons.mp hq with he | hm
      · simpa [he] using fresh
      · exact fun hv => ih h q hm (by simp [hv])

theorem extendVars_subset (h : extendVars src params = .ok inner)
    (subset : ∀ v ∈ dst, v ∈ src) :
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
      have fresh' : p ∉ dst := fun hv => fresh (subset p hv)
      have hp' : require (!dst.contains p) "duplicate or shadowed Core type binder" = .ok () :=
        by simp [require, fresh']
      rw [hp']
      simp only [hp] at h
      simpa using ih h (fun v hv => by
        rcases List.mem_cons.mp hv with he | hm
        · simp [he]
        · simp [subset v hm])

theorem TyClosedIn_weaken (subset : ∀ v ∈ src, v ∈ dst)
    (closed : TyClosedIn src ty) : TyClosedIn dst ty := by
  simpa using substTy_closed CoreType.var src dst
    (fun v hv => by simpa only [TyClosedIn] using subset v hv) ty closed

/-- Local schemes may reuse one another's quantifier identities. Their free
    variables, rather than their quantified variables, must be in scope. -/
def LocalsClosed (vs : List Nat) (locals : Locals) : Prop :=
  ∀ entry ∈ locals, TyClosedIn (entry.2.vars ++ vs) entry.2.body

theorem LocalsClosed.weaken (closed : LocalsClosed src locals)
    (subset : ∀ v ∈ src, v ∈ dst) : LocalsClosed dst locals := by
  intro entry he
  apply TyClosedIn_weaken (closed := closed entry he)
  intro v hv
  rcases List.mem_append.mp hv with hm | hm
  · exact List.mem_append_left _ hm
  · exact List.mem_append_right _ (subset v hm)

theorem bindLocal_result {id : LocalId} (h : bindLocal L id scheme = .ok inner) :
    inner = (id, scheme) :: L := by
  simp only [bindLocal, bind, Except.bind] at h
  split at h <;> try contradiction
  simpa only [pure, Except.pure, Except.ok.injEq] using h.symm

theorem LocalsClosed.bind {id : LocalId} (closed : LocalsClosed vs L)
    (schemeClosed : TyClosedIn (scheme.vars ++ vs) scheme.body)
    (h : bindLocal L id scheme = .ok inner) : LocalsClosed vs inner := by
  rw [bindLocal_result h]
  intro entry he
  rcases List.mem_cons.mp he with he | he
  · simpa [he] using schemeClosed
  · exact closed entry he

theorem lookup_local_mem {id : LocalId} (h : lookup id L = some scheme) :
    (id, scheme) ∈ L := by
  induction L with
  | nil => simp [lookup] at h
  | cons entry tail ih =>
    rcases entry with ⟨key, value⟩
    simp only [lookup, List.find?_cons] at h
    by_cases he : key = id
    · subst key
      simp [Option.map] at h
      cases h
      exact List.mem_cons_self
    · have hb : (key == id) = false := beq_eq_false_iff_ne.mpr he
      simp only [hb] at h
      exact List.mem_cons_of_mem _ (ih h)

theorem LocalsClosed.lookup {id : LocalId} (closed : LocalsClosed vs L)
    (h : lookup id L = some scheme) : TyClosedIn (scheme.vars ++ vs) scheme.body :=
  closed (id, scheme) (lookup_local_mem h)

/-- Newly bound RHS parameters cannot change the substitution on outer captures. -/
theorem substLocals_shadow (σ : Nat → CoreType) (closed : LocalsClosed vs L)
    (fresh : ∀ p ∈ params, p ∉ vs) :
    substLocals (shadowTySubst params σ) L = substLocals σ L := by
  unfold substLocals
  apply List.map_congr_left
  intro entry he
  rcases entry with ⟨localId, scheme⟩
  simp only [substScheme, Prod.mk.injEq, true_and, TypeScheme.mk.injEq]
  apply substTy_congr _ _ (scheme.vars ++ vs) scheme.body (closed _ he)
  intro v hv
  by_cases hb : v ∈ scheme.vars
  · simp [shadowTySubst, hb]
  · have hv' := (List.mem_append.mp hv).resolve_left hb
    have hp : v ∉ params := fun hp => fresh v hp hv'
    simp [shadowTySubst, hb, hp]

theorem shadowTySubst_images
    (extended : extendVars src params = .ok innerVars)
    (images : ∀ v ∈ src, checkTy T dst (σ v) = .ok ()) :
    ∀ v ∈ innerVars, checkTy T (params.reverse ++ dst) (shadowTySubst params σ v) = .ok () := by
  rw [extendVars_scope extended]
  intro v hv
  by_cases hp : v ∈ params
  · simp [shadowTySubst, hp, checkTy, require]
  · have hs : v ∈ src := by simpa [hp] using hv
    simp only [shadowTySubst, ite_eq_right hp]
    exact checkTy_weaken (fun v hv => List.mem_append_right _ hv) _ (images v hs)

theorem foldlM_invariant {f : α → β → Except String α} (P : α → Prop)
    (xs : List β) (step : ∀ x ∈ xs, ∀ a b, P a → f a x = .ok b → P b)
    (initial : P a) (h : xs.foldlM f a = .ok b) : P b := by
  induction xs generalizing a with
  | nil =>
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
    exact h ▸ initial
  | cons x xs ih =>
    simp only [List.foldlM_cons, bind, Except.bind] at h
    cases hf : f a x with
    | error e => simp only [hf] at h; contradiction
    | ok c =>
      apply ih (fun y hy => step y (List.mem_cons_of_mem _ hy))
        (step x (List.mem_cons_self) a c initial hf)
      simpa only [hf] using h

theorem recLocalStep_closed
    (scope : ∀ v ∈ innerVars, v ∈ params ++ src)
    (initial : LocalsClosed innerVars envs.1 ∧ LocalsClosed src envs.2)
    (h : recLocalStep T innerVars params envs binding = .ok result) :
    LocalsClosed innerVars result.1 ∧ LocalsClosed src result.2 := by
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
      have tyClosed := checkTy_closed _ ht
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
          exact ⟨initial.1.bind (scheme := ⟨[], .fun input output⟩) tyClosed hm,
            initial.2.bind (scheme := ⟨params, .fun input output⟩) (TyClosedIn_weaken scope tyClosed) hp⟩

theorem recLocals_closed (initial : LocalsClosed src L)
    (h : recLocals T src L params bindings = .ok (innerVars, mono, poly)) :
    LocalsClosed innerVars mono ∧ LocalsClosed src poly := by
  obtain ⟨_, extended, folded⟩ := recLocals_spec.mp h
  have scope := extendVars_scope extended
  apply foldlM_invariant (fun envs => LocalsClosed innerVars envs.1 ∧ LocalsClosed src envs.2)
    bindings _ _ folded
  · intro binding _ envs result closed checked
    exact recLocalStep_closed (by intro v hv; simpa [scope] using hv) closed checked
  · exact ⟨initial.weaken (by intro v hv; simp [scope, hv]), initial⟩

theorem semArmLocals_closed (initial : LocalsClosed vs L)
    (h : semArmLocals T vs L a arm = .ok inner) : LocalsClosed vs inner := by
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
    apply foldlM_invariant (LocalsClosed vs) _ _ initial h
    intro pair _ acc result closed checked
    rcases pair with ⟨⟨localId, ty⟩, field⟩
    cases ht : checkTy T vs ty with
    | error e => simp only [ht] at checked; contradiction
    | ok u =>
      cases u
      simp only [ht] at checked
      split at checked <;> try contradiction
      exact closed.bind (checkTy_closed _ ht) checked

@[simp] theorem substScheme_empty (σ : Nat → CoreType) (ty : CoreType) :
    substScheme σ ⟨[], ty⟩ = ⟨[], substTy σ ty⟩ := by
  simpa only [TypeScheme.mono] using substScheme_mono σ ty

theorem substExpr_case (σ : Nat → CoreType) (scrutinee : CoreExpr) (a b : CoreType)
    (arms : List CoreCaseArm) (fallback : Option CoreExpr) :
    substExpr σ (.caseExpr scrutinee a b arms fallback) =
      .caseExpr (substExpr σ scrutinee) (substTy σ a) (substTy σ b)
        (arms.map (substArm σ)) (fallback.map (substExpr σ)) := by
  cases fallback <;> simp only [substExpr, Option.map]

/-- Capture-free substitution of closed types (with identity images under
    binders) preserves every Core typing rule. The target scope may drop source
    variables; this includes arbitrary closed instantiation into the empty scope. -/
theorem HasType_subst (valid : WellScopedTypeEnv T)
    (globals : ∀ id scheme, lookup id G = some scheme → TyClosedIn scheme.vars scheme.body)
    (typed : HasType T G L src expr ty)
    (safe : SafeSubst σ) (locals : LocalsClosed src L)
    (subset : ∀ v ∈ dst, v ∈ src)
    (images : ∀ v ∈ src, checkTy T dst (σ v) = .ok ()) :
    HasType T G (substLocals σ L) dst (substExpr σ expr) (substTy σ ty) := by
  induction typed generalizing σ dst with
  | @lit L vs literal =>
    simp only [substExpr]
    have unchanged : substTy σ literal.ty = literal.ty := by cases literal <;> simp [Literal.ty]
    rw [unchanged]
    exact .lit
  | localVar found inst =>
    simp only [substExpr]
    exact .localVar (by rw [lookup_substLocals, found]; rfl)
      (semInstantiate_safe_subst safe images inst)
  | globalVar found inst =>
    simp only [substExpr]
    exact .globalVar found (semInstantiate_closed_subst σ _ _ images (globals _ _ found) inst)
  | ctor scheme inst =>
    simp only [substExpr]
    exact .ctor scheme (semInstantiate_closed_subst σ _ _ images (semCtorScheme_closed valid scheme) inst)
  | prim scheme inst =>
    simp only [substExpr]
    exact .prim scheme (semInstantiate_closed_subst σ _ _ images (primSignature_closed scheme) inst)
  | lam checked bound body ih =>
    simp only [substExpr, substTy]
    apply HasType.lam (checkTy_subst σ _ _ images _ checked)
    · simpa only [substScheme_empty] using bindLocal_subst σ bound
    · apply ih safe _ subset images
      exact locals.bind (checkTy_closed _ checked) bound
  | app func arg ihFunc ihArg =>
    simp only [substExpr]
    exact .app (by simpa only [substTy] using ihFunc safe locals subset images)
      (ihArg safe locals subset images)
  | @letExpr vs params innerVars a L rhs inner body b localId extended checked rhsTyped bound bodyTyped resultChecked vr ihRhs ihBody =>
    simp only [substExpr]
    have scope := extendVars_scope extended
    have images' := shadowTySubst_images extended images
    have outer := substLocals_shadow σ locals (extendVars_fresh extended)
    apply HasType.letExpr (extendVars_subset extended subset)
      (checkTy_subst (shadowTySubst params σ) _ _ images' a checked)
    · rw [← outer]
      apply ihRhs (safe.shadow params) (locals.weaken (by intro v hv; simp [scope, hv])) _ images'
      intro v hv
      simpa [scope] using List.mem_append.mp hv |>.elim
        (fun hm => List.mem_append_left _ hm)
        (fun hm => List.mem_append_right _ (subset v hm))
    · exact bindLocal_subst σ bound
    · apply ihBody safe _ subset images
      apply locals.bind (h := bound)
      exact TyClosedIn_weaken (by intro v hv; simpa [scope] using hv) (checkTy_closed a checked)
    · exact checkTy_subst σ _ _ images b resultChecked
    · simpa using vr
  | @letRec vs L params bindings innerVars mono poly body b grouped bindingsTyped bodyTyped checked ihBindings ihBody =>
    simp only [substExpr]
    have extended := (recLocals_spec.mp grouped).2.1
    have scope := extendVars_scope extended
    have images' := shadowTySubst_images extended images
    have outer := substLocals_shadow σ locals (extendVars_fresh extended)
    have contexts := recLocals_closed locals grouped
    have target := recLocals_subst σ vs dst params grouped (extendVars_subset extended subset) images' outer
    apply HasType.letRec target
    · intro binding hb
      obtain ⟨original, ho, rfl⟩ := List.mem_map.mp hb
      have typed := ihBindings original ho (safe.shadow params) contexts.1
        (dst := params.reverse ++ dst) (by
          intro v hv
          rcases List.mem_append.mp hv with hm | hm
          · simp [scope, hm]
          · simp [scope, subset v hm]) images'
      cases original with
      | mk id ty rhs => simpa only [substBinding, CoreRecBinding.rhs, CoreRecBinding.ty] using typed
    · exact ihBody safe contexts.2 subset images
    · exact checkTy_subst σ _ _ images b checked
  | ifExpr cond yes no ihCond ihYes ihNo =>
    simp only [substExpr]
    exact .ifExpr (by simpa only [substTy] using ihCond safe locals subset images)
      (ihYes safe locals subset images) (ihNo safe locals subset images)
  | @caseExpr vs a b L scrutinee arms default checked resultChecked scrutineeTyped covered armEnvs armsTyped defaultTyped ihScrutinee ihArms ihDefault =>
    have envEq : ∀ arm ∈ arms,
        semArmEnv T dst (substLocals σ L) (substTy σ a) (substArm σ arm) =
          substLocals σ (semArmEnv T vs L a arm) := by
      intro arm ha
      simp only [semArmEnv, semArmLocals_subst σ vs dst valid images checked (armEnvs arm ha)]
    rw [substExpr_case]
    apply HasType.caseExpr (checkTy_subst σ _ _ images a checked)
      (checkTy_subst σ _ _ images b resultChecked) (ihScrutinee safe locals subset images)
      (exhaustive_subst σ covered)
    · intro arm ha
      obtain ⟨original, ho, rfl⟩ := List.mem_map.mp ha
      rw [envEq original ho]
      exact semArmLocals_subst σ vs dst valid images checked (armEnvs original ho)
    · intro arm ha
      obtain ⟨original, ho, rfl⟩ := List.mem_map.mp ha
      rw [envEq original ho]
      have typed := ihArms original ho safe (semArmLocals_closed locals (armEnvs original ho)) subset images
      cases original <;> simpa only [substArm, armBody] using typed
    · intro body hb
      obtain ⟨original, ho, he⟩ := Option.map_eq_some_iff.mp hb
      cases he
      exact ihDefault original ho safe locals subset images
  | vecLit checked elements ih =>
    simp only [substExpr, substTy]
    apply HasType.vecLit (checkTy_subst σ _ _ images _ checked)
    intro element he
    obtain ⟨original, ho, rfl⟩ := List.mem_map.mp he
    exact ih original ho safe locals subset images

end GneissCore
