import GneissCore.Verify

namespace GneissCore

private theorem binding_rhs_size (b : CoreRecBinding) : sizeOf b.rhs < sizeOf b := by
  cases b <;> simp [CoreRecBinding.rhs] <;> omega

private theorem arm_body_size (a : CoreCaseArm) : sizeOf (armBody a) < sizeOf a := by
  cases a <;> simp [armBody] <;> omega

/-- Nominal identities occurring in a type, including phantom arguments. -/
def CoreType.UsesType (id : TypeId) : CoreType → Prop
  | .prim _ | .var _ => False
  | .fun a b => a.UsesType id ∨ b.UsesType id
  | .vec a | .intMap a | .fiber a | .chan a | .strMap a => a.UsesType id
  | .adt nominal args => id = nominal ∨ ∃ a : {a // a ∈ args}, a.val.UsesType id

termination_by a => sizeOf a
decreasing_by
  all_goals simp_wf
  all_goals first | omega | (have h := List.sizeOf_lt_of_mem a.property; omega)


/-- Global references are syntactic: code in a retained closure counts even if
    execution has not yet selected the branch containing the reference. -/
def CoreExpr.UsesDef (id : DefId) : CoreExpr → Prop
  | .lit _ | .localVar _ _ | .ctor _ _ | .prim _ _ => False
  | .globalVar target _ => id = target
  | .lam _ _ body => body.UsesDef id
  | .app f x => f.UsesDef id ∨ x.UsesDef id
  | .letExpr _ _ _ rhs body => rhs.UsesDef id ∨ body.UsesDef id
  | .letRec _ bindings body => (∃ b : {b // b ∈ bindings}, b.val.rhs.UsesDef id) ∨ body.UsesDef id
  | .ifExpr c t e => c.UsesDef id ∨ t.UsesDef id ∨ e.UsesDef id
  | .caseExpr s _ _ arms default => s.UsesDef id ∨
      (∃ arm : {arm // arm ∈ arms}, (armBody arm.val).UsesDef id) ∨
      (∃ body : {body // default = some body}, body.val.UsesDef id)
  | .vecLit _ elems => ∃ e : {e // e ∈ elems}, e.val.UsesDef id
termination_by e => sizeOf e
decreasing_by
  all_goals simp_wf
  all_goals first
    | omega
    | (have h := List.sizeOf_lt_of_mem b.property; have h' := binding_rhs_size b.val; omega)
    | (have h := List.sizeOf_lt_of_mem arm.property; have h' := arm_body_size arm.val; omega)
    | (have h := List.sizeOf_lt_of_mem e.property; omega)
    | (have h := congrArg sizeOf body.property; simp at h; omega)


def CoreCaseArm.AnnotationUsesType (id : TypeId) : CoreCaseArm → Prop
  | .ctor ctorId binders _ => id = ctorId.ty ∨ ∃ binder ∈ binders, binder.2.UsesType id
  | .lit _ _ => False

def CoreExpr.UsesType (id : TypeId) : CoreExpr → Prop
  | .lit _ => False
  | .localVar _ args | .globalVar _ args => ∃ a : {a // a ∈ args}, a.val.UsesType id
  | .prim op args => (∃ a : {a // a ∈ args}, a.val.UsesType id) ∨
      ∃ scheme, primSignature op = some scheme ∧ scheme.body.UsesType id
  | .ctor ctorId args => id = ctorId.ty ∨ ∃ a : {a // a ∈ args}, a.val.UsesType id
  | .lam _ a body => a.UsesType id ∨ body.UsesType id
  | .app f x => f.UsesType id ∨ x.UsesType id
  | .letExpr _ _ a rhs body => a.UsesType id ∨ rhs.UsesType id ∨ body.UsesType id
  | .letRec _ bindings body =>
      (∃ b : {b // b ∈ bindings}, b.val.ty.UsesType id ∨ b.val.rhs.UsesType id) ∨ body.UsesType id
  | .ifExpr c t e => c.UsesType id ∨ t.UsesType id ∨ e.UsesType id
  | .caseExpr s a b arms default => s.UsesType id ∨ a.UsesType id ∨ b.UsesType id ∨
      (∃ arm : {arm // arm ∈ arms}, arm.val.AnnotationUsesType id ∨
        (armBody arm.val).UsesType id) ∨
      (∃ body : {body // default = some body}, body.val.UsesType id)
  | .vecLit a elems => a.UsesType id ∨ ∃ e : {e // e ∈ elems}, e.val.UsesType id
termination_by e => sizeOf e
decreasing_by
  all_goals simp_wf
  all_goals first
    | omega
    | (have h := List.sizeOf_lt_of_mem b.property; have h' := binding_rhs_size b.val; omega)
    | (have h := List.sizeOf_lt_of_mem e.property; omega)
    | (have h := congrArg sizeOf body.property; simp at h; omega)
    | (have h := List.sizeOf_lt_of_mem arm.property; have h' := arm_body_size arm.val; omega)

/-- Least closure of a root footprint under nominal constructor fields. Inductive
    reachability handles recursive ADTs without a traversal depth bound. -/
inductive TypeFootprint (T : TypeEnv) (roots : TypeId → Prop) : TypeId → Prop where
  | root {id : TypeId} : roots id → TypeFootprint T roots id
  | field {id : TypeId} : TypeFootprint T roots parent → typeDecl T parent = some decl →
      ctor ∈ decl.ctors → field ∈ ctor.fields → field.UsesType id →
      TypeFootprint T roots id

abbrev DefFootprint (e : CoreExpr) : DefId → Prop := fun id => e.UsesDef id

/-- A nominal environment need only agree on the queried type's footprint. -/
theorem checkTy_footprint_transport (T₁ T₂ : TypeEnv) (vs : List Nat) (a : CoreType)
    (same : ∀ id, a.UsesType id → typeDecl T₁ id = typeDecl T₂ id) :
    checkTy T₁ vs a = checkTy T₂ vs a := by
  cases a <;> simp only [CoreType.UsesType] at same
  case prim p => simp [checkTy]
  case var v => simp [checkTy]
  case «fun» a b =>

    simp only [checkTy]
    rw [checkTy_footprint_transport T₁ T₂ vs a (fun id h => same id (.inl h)),
        checkTy_footprint_transport T₁ T₂ vs b (fun id h => same id (.inr h))]
  case vec a => simpa only [checkTy] using checkTy_footprint_transport T₁ T₂ vs a same
  case intMap a => simpa only [checkTy] using checkTy_footprint_transport T₁ T₂ vs a same
  case fiber a => simpa only [checkTy] using checkTy_footprint_transport T₁ T₂ vs a same
  case chan a => simpa only [checkTy] using checkTy_footprint_transport T₁ T₂ vs a same
  case strMap a => simpa only [checkTy] using checkTy_footprint_transport T₁ T₂ vs a same
  case adt id args =>
    simp only [checkTy]
    rw [same id (.inl rfl)]
    have eq : (fun a : {a // a ∈ args} => checkTy T₁ vs a.val) =
        (fun a : {a // a ∈ args} => checkTy T₂ vs a.val) := by
      funext a
      exact checkTy_footprint_transport T₁ T₂ vs a.val
        (fun ref h => same ref (.inr ⟨a, h⟩))
    rw [eq]
termination_by sizeOf a
decreasing_by
  all_goals simp_wf
  all_goals simp_all
  all_goals first | omega | (have h := List.sizeOf_lt_of_mem a.property; omega)

/-- Pinned code permits unrelated global schemes to change. -/
theorem HasType_def_footprint_transport {T : TypeEnv} {G₁ G₂ : GlobalEnv}
    {L : Locals} {vs : List Nat} {e : CoreExpr} {ty : CoreType}
    (typed : HasType T G₁ L vs e ty)
    (same : ∀ id, e.UsesDef id → lookup id G₁ = lookup id G₂) :
    HasType T G₂ L vs e ty := by
  induction typed <;> simp only [CoreExpr.UsesDef] at same
  case lit => exact .lit
  case localVar found inst => exact .localVar found inst
  case globalVar found inst => exact .globalVar ((same _ rfl).symm.trans found) inst
  case ctor scheme inst => exact .ctor scheme inst
  case prim scheme inst => exact .prim scheme inst
  case lam check bind body ih => exact .lam check bind (ih same)
  case app f x ihf ihx =>
    exact .app (ihf (fun id h => same id (.inl h))) (ihx (fun id h => same id (.inr h)))
  case letExpr extend check rhs bind body result vr ihr ihb =>
    exact .letExpr extend check (ihr (fun id h => same id (.inl h))) bind
      (ihb (fun id h => same id (.inr h))) result vr
  case letRec locals bindings body result ihs ihb =>
    exact .letRec locals
      (fun b hb => ihs b hb (fun id h => same id (.inl ⟨⟨b, hb⟩, h⟩)))
      (ihb (fun id h => same id (.inr h))) result
  case ifExpr c t e ihc iht ihe =>
    exact .ifExpr (ihc (fun id h => same id (.inl h)))
      (iht (fun id h => same id (.inr (.inl h))))
      (ihe (fun id h => same id (.inr (.inr h))))
  case caseExpr checka checkb scrut exhaustive locals arms default ihs ihas ihd =>
    exact .caseExpr checka checkb (ihs (fun id h => same id (.inl h))) exhaustive locals
      (fun arm ha => ihas arm ha (fun id h => same id (.inr (.inl ⟨⟨arm, ha⟩, h⟩))))
      (fun body hd => ihd body hd (fun id h => same id (.inr (.inr ⟨⟨body, hd⟩, h⟩))))
  case vecLit check elems ih =>
    exact .vecLit check (fun e he => ih e he (fun id h => same id ⟨⟨e, he⟩, h⟩))

/-- Agreement on the old transitive footprint also identifies the new footprint;
    following a recursive field never silently expands into unrelated layouts. -/
theorem TypeFootprint_transport {T₁ T₂ : TypeEnv} {roots : TypeId → Prop}
    (same : ∀ id, TypeFootprint T₁ roots id → typeDecl T₁ id = typeDecl T₂ id)
    {id : TypeId} : TypeFootprint T₁ roots id ↔ TypeFootprint T₂ roots id := by
  constructor
  · intro h
    induction h with
    | root h => exact .root h
    | field parent found ctor field uses ih =>
      exact .field ih ((same _ parent).symm.trans found) ctor field uses
  · intro h
    induction h with
    | root h => exact .root h
    | field parent found ctor field uses ih =>
      exact .field ih ((same _ ih).trans found) ctor field uses

private theorem forM_congr_on {α : Type} (xs : List α) (f g : α → Except String Unit)
    (h : ∀ a ∈ xs, f a = g a) : xs.forM f = xs.forM g := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.forM_eq_forM, List.forM_cons]
    rw [h a (by simp)]
    have rest := ih (fun a ha => h a (by simp [ha]))
    simp only [List.forM_eq_forM] at rest
    rw [rest]

/-- Type substitution can introduce only identities in its source type or in a
    replacement; this is independent of the executable depth guard. -/
theorem substTy_usesType (σ : Nat → CoreType) (a : CoreType) (id : TypeId)
    (h : (substTy σ a).UsesType id) :
    a.UsesType id ∨ ∃ v, (σ v).UsesType id := by
  cases a with
  | prim p => simp [CoreType.UsesType] at h
  | var v => exact .inr ⟨v, by simpa only [substTy] using h⟩
  | «fun» a b =>
    simp only [substTy, CoreType.UsesType] at h ⊢
    rcases h with h | h
    · rcases substTy_usesType σ a id h with h | h
      · exact .inl (.inl h)
      · exact .inr h
    · rcases substTy_usesType σ b id h with h | h
      · exact .inl (.inr h)
      · exact .inr h
  | vec a =>
    simpa only [CoreType.UsesType] using substTy_usesType σ a id
      (by simpa only [substTy, CoreType.UsesType] using h)
  | intMap a =>
    simpa only [CoreType.UsesType] using substTy_usesType σ a id
      (by simpa only [substTy, CoreType.UsesType] using h)
  | fiber a | chan a | strMap a =>
    simpa only [CoreType.UsesType] using substTy_usesType σ a id
      (by simpa only [substTy, CoreType.UsesType] using h)
  | adt nominal args =>
    simp only [substTy, CoreType.UsesType] at h ⊢
    rcases h with h | ⟨a, h⟩
    · exact .inl (.inl h)
    · obtain ⟨source, mem, eq⟩ := List.mem_map.mp a.property
      rw [← eq] at h
      rcases substTy_usesType σ source id h with h | h
      · exact .inl (.inr ⟨⟨source, mem⟩, h⟩)
      · exact .inr h
termination_by sizeOf a
decreasing_by
  all_goals simp_wf
  all_goals simp_all
  all_goals first | omega | (have h := List.sizeOf_lt_of_mem mem; omega)

/-- Substituting a finite type application introduces no identities outside the
    scheme and the explicit arguments, including unused (phantom) arguments. -/
theorem instantiateType_usesType (scheme : TypeScheme) (args : List CoreType) (id : TypeId)
    (h : (substTy (substOfList (scheme.vars.zip args)) scheme.body).UsesType id) :
    scheme.body.UsesType id ∨ ∃ a ∈ args, a.UsesType id := by
  rcases substTy_usesType _ _ _ h with h | ⟨v, h⟩
  · exact .inl h
  · unfold substOfList at h
    split at h
    next t found =>
      obtain ⟨left, right, eq, _⟩ := List.lookup_eq_some_iff.mp found
      have mem : (v, t) ∈ scheme.vars.zip args := by rw [eq]; simp
      exact .inr ⟨t, (List.of_mem_zip mem).2, h⟩
    next found => simp [CoreType.UsesType] at h

theorem semInstantiate_footprint_transport {T₁ T₂ : TypeEnv} (vs : List Nat)
    (scheme : TypeScheme) (args : List CoreType)
    (same : ∀ id, scheme.body.UsesType id ∨ (∃ a ∈ args, a.UsesType id) →
      typeDecl T₁ id = typeDecl T₂ id) :
    semInstantiate T₁ vs scheme args = semInstantiate T₂ vs scheme args := by
  unfold semInstantiate
  have argumentEq : args.forM (checkTy T₁ vs) = args.forM (checkTy T₂ vs) :=
    forM_congr_on args _ _ (fun a ha => checkTy_footprint_transport T₁ T₂ vs a
      (fun id h => same id (.inr ⟨a, ha, h⟩)))
  dsimp only
  rw [argumentEq, checkTy_footprint_transport T₁ T₂ vs _
    (fun id h => same id (instantiateType_usesType scheme args id h))]

theorem semCtorScheme_footprint_transport {T₁ T₂ : TypeEnv} (id : CtorId)
    (same : typeDecl T₁ id.ty = typeDecl T₂ id.ty) :
    semCtorScheme T₁ id = semCtorScheme T₂ id := by
  simp only [semCtorScheme, same]

/-- Even an empty vector's element type contributes nominal dependencies. -/
theorem phantom_vector_type_footprint (id : TypeId) :
    (CoreType.vec (.adt id [])).UsesType id := by
  simp [CoreType.UsesType]

private theorem foldlM_congr_on {α β : Type} (xs : List α)
    (f g : β → α → Except String β)
    (h : ∀ a ∈ xs, ∀ acc, f acc a = g acc a) (acc : β) :
    xs.foldlM f acc = xs.foldlM g acc := by
  induction xs generalizing acc with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.foldlM_cons]
    rw [h a (by simp) acc]
    congr 1
    funext next
    exact ih (fun a ha acc => h a (by simp [ha]) acc) next

theorem recLocals_footprint_transport {T₁ T₂ : TypeEnv}
    (vs : List Nat) (locals : Locals) (params : List Nat) (bindings : List CoreRecBinding)
    (same : ∀ id, (∃ b ∈ bindings, b.ty.UsesType id) → typeDecl T₁ id = typeDecl T₂ id) :
    recLocals T₁ vs locals params bindings = recLocals T₂ vs locals params bindings := by
  unfold recLocals
  congr 1
  funext _
  congr 1
  funext innerVars
  have eq : ∀ b ∈ bindings, checkTy T₁ innerVars b.ty = checkTy T₂ innerVars b.ty :=
    fun b hb => checkTy_footprint_transport T₁ T₂ innerVars b.ty
      (fun id h => same id ⟨b, hb, h⟩)
  dsimp only
  congr 1
  apply foldlM_congr_on
  intro b hb acc
  have h := eq b hb
  cases b with
  | mk id ty rhs =>
    dsimp only [CoreRecBinding.ty] at h
    dsimp only [recLocalStep]
    rw [h]

theorem exhaustive_footprint_transport {T₁ T₂ : TypeEnv}
    (a : CoreType) (arms : List CoreCaseArm) (default : Option CoreExpr)
    (same : ∀ id, a.UsesType id → typeDecl T₁ id = typeDecl T₂ id) :
    exhaustive T₁ a arms default = exhaustive T₂ a arms default := by
  unfold exhaustive
  dsimp only
  congr 1
  funext result
  cases a with
  | prim p => cases p <;> rfl
  | var _ => rfl
  | «fun» _ _ => rfl
  | vec _ => rfl
  | intMap _ => rfl
  | fiber _ | chan _ | strMap _ => rfl
  | adt id args =>
    dsimp only
    rw [same id (by simp [CoreType.UsesType])]

theorem semArmLocals_footprint_transport {T₁ T₂ : TypeEnv} (vs : List Nat)
    (locals : Locals) (a : CoreType) (arm : CoreCaseArm)
    (same : ∀ id, a.UsesType id ∨ arm.AnnotationUsesType id →
      typeDecl T₁ id = typeDecl T₂ id) :
    semArmLocals T₁ vs locals a arm = semArmLocals T₂ vs locals a arm := by
  cases arm with
  | lit l body => rfl
  | ctor ctorId binders body =>
    cases a with
    | prim _ | var _ | «fun» _ _ | vec _ | intMap _ | fiber _ | chan _ | strMap _ => rfl
    | adt id args =>
      simp only [semArmLocals]
      rw [same id (by simp [CoreType.UsesType])]
      congr 1
      funext _
      congr 1
      funext decl
      congr 1
      funext ctor
      congr 1
      funext _
      apply foldlM_congr_on
      intro pair hp acc
      rcases pair with ⟨⟨localId, ty⟩, field⟩
      have hb := (List.of_mem_zip hp).1
      have h := checkTy_footprint_transport T₁ T₂ vs ty (fun id h =>
        same id (.inr (.inr ⟨(localId, ty), hb, h⟩)))
      dsimp only
      rw [h]

theorem semArmEnv_footprint_transport {T₁ T₂ : TypeEnv} (vs : List Nat)
    (locals : Locals) (a : CoreType) (arm : CoreCaseArm)
    (same : ∀ id, a.UsesType id ∨ arm.AnnotationUsesType id →
      typeDecl T₁ id = typeDecl T₂ id) :
    semArmEnv T₁ vs locals a arm = semArmEnv T₂ vs locals a arm := by
  simp only [semArmEnv, semArmLocals_footprint_transport vs locals a arm same]

/-- Linked source roots include the schemes a local/global occurrence can
    instantiate, as well as explicit annotations and primitive ABI types.
    Closure captures supply the local environment; unused globals add no roots. -/
def SourceTypeRoots (G : GlobalEnv) (L : Locals) (e : CoreExpr) (id : TypeId) : Prop :=
  e.UsesType id ∨
    (∃ entry ∈ L, entry.2.body.UsesType id) ∨
    (∃ target, e.UsesDef target ∧ ∃ scheme,
      lookup target G = some scheme ∧ scheme.body.UsesType id)

abbrev SourceTypeFootprint (T : TypeEnv) (G : GlobalEnv) (L : Locals) (e : CoreExpr) :=
  TypeFootprint T (SourceTypeRoots G L e)

/-- A declaration can be replaced when it is outside every transitive source
    root, including the layouts hidden behind constructor field types. -/
theorem SourceTypeFootprint_agreement {T₁ T₂ : TypeEnv} {G : GlobalEnv}
    {L : Locals} {e : CoreExpr}
    (same : ∀ id, SourceTypeFootprint T₁ G L e id → typeDecl T₁ id = typeDecl T₂ id)
    {id : TypeId} : SourceTypeFootprint T₁ G L e id ↔ SourceTypeFootprint T₂ G L e id :=
  TypeFootprint_transport same

/-- Every nominal identity in a type lies in the selected footprint. -/
def TypesWithin (P : TypeId → Prop) (a : CoreType) : Prop :=
  ∀ id, a.UsesType id → P id

def LocalsWithin (P : TypeId → Prop) (L : Locals) : Prop :=
  ∀ entry ∈ L, TypesWithin P entry.2.body

theorem lookup_mem {α β : Type} [BEq α] {key : α} {xs : List (α × β)} {v : β}
    (h : lookup key xs = some v) : ∃ entry ∈ xs, entry.2 = v := by
  unfold lookup at h
  cases found : xs.find? (fun p => p.1 == key) with
  | none => simp [found] at h
  | some entry =>
    simp only [found, Option.map_some, Option.some.injEq] at h
    exact ⟨entry, List.mem_of_find?_eq_some found, h⟩

theorem bindLocal_within {P : TypeId → Prop} {L inner : Locals} {id : LocalId}
    {scheme : TypeScheme} (old : LocalsWithin P L) (new : TypesWithin P scheme.body)
    (bound : bindLocal L id scheme = .ok inner) : LocalsWithin P inner := by
  unfold bindLocal at bound
  cases h : require (lookup id L).isNone "duplicate Core local identity" with
  | error err => simp [h, bind, Except.bind] at bound
  | ok value =>
    cases value
    simp [h, bind, Except.bind, pure, Except.pure] at bound
    subst inner
    intro entry mem
    rcases List.mem_cons.mp mem with rfl | mem
    · exact new
    · exact old entry mem

theorem semInstantiate_result {T : TypeEnv} {vs : List Nat} {scheme : TypeScheme}
    {args : List CoreType} {result : CoreType}
    (h : semInstantiate T vs scheme args = .ok result) :
    result = substTy (substOfList (scheme.vars.zip args)) scheme.body := by
  simp only [semInstantiate, bind, Except.bind] at h
  split at h <;> try simp_all
  split at h <;> try simp_all
  split at h <;> try simp_all
  exact (Except.ok.inj h).symm

theorem semInstantiate_within {T : TypeEnv} {vs : List Nat} {scheme : TypeScheme}
    {args : List CoreType} {result : CoreType} {P : TypeId → Prop}
    (schemeWithin : TypesWithin P scheme.body)
    (argsWithin : ∀ a ∈ args, TypesWithin P a)
    (h : semInstantiate T vs scheme args = .ok result) : TypesWithin P result := by
  rw [semInstantiate_result h]
  intro id used
  rcases instantiateType_usesType scheme args id used with h | ⟨a, ha, h⟩
  · exact schemeWithin id h
  · exact argsWithin a ha id h

private theorem foldlM_preserves {α β : Type} (xs : List α) (P : β → Prop)
    (f : β → α → Except String β)
    (step : ∀ a ∈ xs, ∀ acc next, P acc → f acc a = .ok next → P next)
    {acc out : β} (initial : P acc) (run : xs.foldlM f acc = .ok out) : P out := by
  induction xs generalizing acc out with
  | nil => simpa using (Except.ok.inj run ▸ initial)
  | cons a xs ih =>
    simp only [List.foldlM_cons, bind, Except.bind] at run
    cases h : f acc a with
    | error err => simp [h] at run
    | ok next =>
      exact ih (fun a ha acc next => step a (by simp [ha]) acc next)
        (step a (by simp) acc next initial h) (by simpa [h] using run)

theorem recLocals_within {P : TypeId → Prop} {T : TypeEnv} {vs params innerVars : List Nat}
    {locals mono poly : Locals} {bindings : List CoreRecBinding}
    (old : LocalsWithin P locals) (types : ∀ b ∈ bindings, TypesWithin P b.ty)
    (run : recLocals T vs locals params bindings = .ok (innerVars, mono, poly)) :
    LocalsWithin P mono ∧ LocalsWithin P poly := by
  unfold recLocals at run
  simp only [bind, Except.bind] at run
  split at run <;> try simp_all
  split at run <;> try simp_all
  rename_i vars hvars
  split at run <;> try simp_all
  rename_i acc hacc
  have valid : LocalsWithin P acc.1 ∧ LocalsWithin P acc.2 := by
    apply foldlM_preserves bindings (fun pair : Locals × Locals =>
      LocalsWithin P pair.1 ∧ LocalsWithin P pair.2) _ _ ⟨old, old⟩ hacc
    intro binding mem before next beforeWithin step
    have bindingWithin := types binding mem
    cases binding with
    | mk id ty rhs =>
      simp only [CoreRecBinding.ty] at bindingWithin
      dsimp only [recLocalStep] at step
      cases ty <;> cases rhs <;> dsimp only at step
      all_goals try contradiction
      all_goals try { cases step }
      simp only [bind, Except.bind] at step
      split at step <;> try simp_all
      split at step <;> try simp_all
      rename_i left hleft
      split at step <;> try simp_all
      rename_i right hright
      have eq : (left, right) = next := Except.ok.inj step
      subst next
      exact ⟨bindLocal_within beforeWithin.1 bindingWithin hleft,
        bindLocal_within beforeWithin.2 bindingWithin hright⟩
  have eq : (vars, acc.1, acc.2) = (innerVars, mono, poly) := Except.ok.inj run
  cases eq
  exact valid

/-- A footprint includes the layouts of every constructor reachable from it. -/
def NominallyClosed (T : TypeEnv) (P : TypeId → Prop) : Prop :=
  ∀ id, P id → ∀ decl, typeDecl T id = some decl →
    ∀ ctor ∈ decl.ctors, ∀ field ∈ ctor.fields, TypesWithin P field

theorem TypeFootprint_nominallyClosed (T : TypeEnv) (roots : TypeId → Prop) :
    NominallyClosed T (TypeFootprint T roots) := by
  intro id root decl found ctor hc field hf ref used
  exact .field root found hc hf used

theorem arrows_within {P : TypeId → Prop} (inputs : List CoreType) (result : CoreType)
    (each : ∀ a ∈ inputs, TypesWithin P a) (last : TypesWithin P result) :
    TypesWithin P (arrows inputs result) := by
  induction inputs with
  | nil => exact last
  | cons a rest ih =>
    intro id h
    simp only [arrows, List.foldr_cons, CoreType.UsesType] at h
    rcases h with h | h
    · exact each a (by simp) id h
    · exact ih (fun a ha => each a (by simp [ha])) id h

theorem semCtorScheme_within {T : TypeEnv} {P : TypeId → Prop} {id : CtorId}
    {scheme : TypeScheme} (closed : NominallyClosed T P) (root : P id.ty)
    (found : semCtorScheme T id = .ok scheme) : TypesWithin P scheme.body := by
  unfold semCtorScheme at found
  simp only [bind, Except.bind, Option.toExcept] at found
  split at found <;> try simp_all
  rename_i decl hdecl
  split at found <;> try simp_all
  rename_i ctor hctor
  have eq : TypeScheme.mk decl.params
      (ctor.fields.foldr CoreType.fun (.adt id.ty (decl.params.map CoreType.var))) = scheme :=
    Except.ok.inj found
  subst scheme
  change TypesWithin P (arrows ctor.fields (.adt id.ty (decl.params.map CoreType.var)))
  refine arrows_within ctor.fields (.adt id.ty (decl.params.map CoreType.var)) ?_ ?_
  · exact closed id.ty root decl (optionExcept_ok hdecl) ctor
      (List.mem_of_find?_eq_some (optionExcept_ok hctor))
  · intro ref used
    simp only [CoreType.UsesType] at used
    rcases used with rfl | ⟨a, used⟩
    · exact root
    · obtain ⟨v, _, eq⟩ := List.mem_map.mp a.property
      rw [← eq] at used
      simp [CoreType.UsesType] at used

def ExprWithin (P : TypeId → Prop) (e : CoreExpr) : Prop :=
  ∀ id, e.UsesType id → P id

def GlobalsWithin (P : TypeId → Prop) (G : GlobalEnv) (e : CoreExpr) : Prop :=
  ∀ target, e.UsesDef target → ∀ scheme, lookup target G = some scheme →
    TypesWithin P scheme.body

/-- Every inferred intermediate type is supported by source annotations, lexical
    and referenced global schemes, and transitively reachable constructor fields. -/
theorem HasType_resultWithin {T : TypeEnv} {G : GlobalEnv} {P : TypeId → Prop}
    (closed : NominallyClosed T P) {L : Locals} {vs : List Nat}
    {e : CoreExpr} {ty : CoreType} (typed : HasType T G L vs e ty)
    (locals : LocalsWithin P L) (source : ExprWithin P e) (globals : GlobalsWithin P G e) :
    TypesWithin P ty := by
  induction typed <;> simp only [ExprWithin, GlobalsWithin, CoreExpr.UsesType, CoreExpr.UsesDef] at source globals
  case lit =>
    intro id used
    cases ‹Literal› <;> simp [Literal.ty, CoreType.UsesType] at used
  case localVar found inst =>
    obtain ⟨entry, mem, eq⟩ := lookup_mem found
    exact semInstantiate_within (eq ▸ locals entry mem)
      (fun a ha id h => source id ⟨⟨a, ha⟩, h⟩) inst
  case globalVar found inst =>
    exact semInstantiate_within (globals _ rfl _ found)
      (fun a ha id h => source id ⟨⟨a, ha⟩, h⟩) inst
  case ctor scheme inst =>
    exact semInstantiate_within (semCtorScheme_within closed (source _ (.inl rfl)) scheme)
      (fun a ha id h => source id (.inr ⟨⟨a, ha⟩, h⟩)) inst
  case prim scheme inst =>
    exact semInstantiate_within (fun id h => source id (.inr ⟨_, scheme, h⟩))
      (fun a ha id h => source id (.inl ⟨⟨a, ha⟩, h⟩)) inst
  case lam check bind body ih =>
    have input : TypesWithin P _ := fun id h => source id (.inl h)
    have output := ih (bindLocal_within locals input bind)
      (fun id h => source id (.inr h)) globals
    intro id used
    simp only [CoreType.UsesType] at used
    rcases used with h | h
    · exact input id h
    · exact output id h
  case app f x ihf ihx =>
    have function := ihf locals (fun id h => source id (.inl h))
      (fun target h => globals target (.inl h))
    exact fun id h => function id (by simp only [CoreType.UsesType]; exact .inr h)
  case letExpr extend check rhs bind body result _ ihr ihb =>
    exact ihb (bindLocal_within locals (fun id h => source id (.inl h)) bind)
      (fun id h => source id (.inr (.inr h)))
      (fun target h => globals target (.inr h))
  case letRec env bindings body result ihs ihb =>
    have envs := recLocals_within locals
      (fun b hb id h => source id (.inl ⟨⟨b, hb⟩, .inl h⟩)) env
    exact ihb envs.2 (fun id h => source id (.inr h))
      (fun target h => globals target (.inr h))
  case ifExpr c t e ihc iht ihe =>
    exact iht locals (fun id h => source id (.inr (.inl h)))
      (fun target h => globals target (.inr (.inl h)))
  case caseExpr checka checkb scrut exhaustive armLocals arms default ihs iha ihd =>
    exact fun id h => source id (.inr (.inr (.inl h)))
  case vecLit check elems ih => exact fun id h => source id (.inl (by simpa only [CoreType.UsesType] using h))

theorem semArmLocals_within {T : TypeEnv} {P : TypeId → Prop} {vs : List Nat}
    {locals inner : Locals} {a : CoreType} {arm : CoreCaseArm}
    (old : LocalsWithin P locals)
    (annotations : ∀ id, arm.AnnotationUsesType id → P id)
    (run : semArmLocals T vs locals a arm = .ok inner) : LocalsWithin P inner := by
  cases arm with
  | lit l body =>
    simp only [semArmLocals, bind, Except.bind] at run
    split at run <;> try simp_all
    exact Except.ok.inj run ▸ old
  | ctor ctorId binders body =>
    cases a <;> simp only [semArmLocals] at run <;> try cases run
    rename_i nominal args
    simp only [bind, Except.bind] at run
    split at run <;> try simp_all
    split at run <;> try simp_all
    split at run <;> try simp_all
    rename_i ctor hctor
    split at run <;> try simp_all
    apply foldlM_preserves _ (LocalsWithin P) _ _ old run
    intro pair mem before next beforeWithin step
    rcases pair with ⟨⟨localId, ty⟩, field⟩
    have hb := (List.of_mem_zip mem).1
    have within : TypesWithin P ty := fun id h => annotations id (.inr ⟨(localId, ty), hb, h⟩)
    dsimp only at step
    split at step <;> try simp_all
    split at step <;> try simp_all
    exact bindLocal_within beforeWithin within step

/-- Every Core typing rule transports when nominal lookup agrees on a closed
    footprint containing the source and its lexical/referenced global schemes.
    Unrelated declarations may be changed, added, or removed. -/
theorem HasType_type_footprint_transport {T₁ T₂ : TypeEnv} {G : GlobalEnv}
    {P : TypeId → Prop} (closed : NominallyClosed T₁ P)
    (same : ∀ id, P id → typeDecl T₁ id = typeDecl T₂ id)
    {L : Locals} {vs : List Nat} {e : CoreExpr} {ty : CoreType}
    (typed : HasType T₁ G L vs e ty)
    (locals : LocalsWithin P L) (source : ExprWithin P e)
    (globals : GlobalsWithin P G e) : HasType T₂ G L vs e ty := by
  have moveTy (vs : List Nat) (a : CoreType) (within : TypesWithin P a) :
      checkTy T₁ vs a = checkTy T₂ vs a :=
    checkTy_footprint_transport T₁ T₂ vs a (fun id h => same id (within id h))
  have moveInst (vs : List Nat) (scheme : TypeScheme) (args : List CoreType)
      (schemeWithin : TypesWithin P scheme.body)
      (argsWithin : ∀ a ∈ args, TypesWithin P a) :
      semInstantiate T₁ vs scheme args = semInstantiate T₂ vs scheme args :=
    semInstantiate_footprint_transport vs scheme args (fun id h => same id (by
      rcases h with h | ⟨a, ha, h⟩
      · exact schemeWithin id h
      · exact argsWithin a ha id h))
  induction typed <;> simp only [ExprWithin, GlobalsWithin, CoreExpr.UsesType, CoreExpr.UsesDef] at source globals
  case lit => exact .lit
  case localVar found inst =>
    obtain ⟨entry, mem, eq⟩ := lookup_mem found
    exact .localVar found ((moveInst _ _ _ (eq ▸ locals entry mem)
      (fun a ha id h => source id ⟨⟨a, ha⟩, h⟩)).symm.trans inst)
  case globalVar found inst =>
    exact .globalVar found ((moveInst _ _ _ (globals _ rfl _ found)
      (fun a ha id h => source id ⟨⟨a, ha⟩, h⟩)).symm.trans inst)
  case ctor scheme inst =>
    have root := source _ (.inl rfl)
    have schemeWithin := semCtorScheme_within closed root scheme
    exact .ctor ((semCtorScheme_footprint_transport _ (same _ root)).symm.trans scheme)
      ((moveInst _ _ _ schemeWithin
        (fun a ha id h => source id (.inr ⟨⟨a, ha⟩, h⟩))).symm.trans inst)
  case prim scheme inst =>
    exact .prim scheme ((moveInst _ _ _
      (fun id h => source id (.inr ⟨_, scheme, h⟩))
      (fun a ha id h => source id (.inl ⟨⟨a, ha⟩, h⟩))).symm.trans inst)
  case lam check bind body ih =>
    have input : TypesWithin P _ := fun id h => source id (.inl h)
    exact .lam ((moveTy _ _ input).symm.trans check) bind
      (ih (bindLocal_within locals input bind) (fun id h => source id (.inr h)) globals)
  case app f x ihf ihx =>
    exact .app
      (ihf locals (fun id h => source id (.inl h)) (fun target h => globals target (.inl h)))
      (ihx locals (fun id h => source id (.inr h)) (fun target h => globals target (.inr h)))
  case letExpr extend check rhs bind body result vr ihr ihb =>
    have input : TypesWithin P _ := fun id h => source id (.inl h)
    have bodyLocals := bindLocal_within locals input bind
    have bodySource : ExprWithin P _ := fun id h => source id (.inr (.inr h))
    have bodyGlobals : GlobalsWithin P G _ := fun target h => globals target (.inr h)
    have output := HasType_resultWithin closed body bodyLocals bodySource bodyGlobals
    exact .letExpr extend ((moveTy _ _ input).symm.trans check)
      (ihr locals (fun id h => source id (.inr (.inl h))) (fun target h => globals target (.inl h)))
      bind (ihb bodyLocals bodySource bodyGlobals) ((moveTy _ _ output).symm.trans result) vr
  case letRec env bindings body result ihs ihb =>
    rename_i currentVs currentLocals params recs iv mono poly bodyExpr resultTy
    have types : ∀ (b : CoreRecBinding), b ∈ _ → TypesWithin P b.ty :=
      fun b hb id h => source id (.inl ⟨⟨b, hb⟩, .inl h⟩)
    have envs := recLocals_within locals types env
    have bodySource : ExprWithin P _ := fun id h => source id (.inr h)
    have bodyGlobals : GlobalsWithin P G _ := fun target h => globals target (.inr h)
    have output := HasType_resultWithin closed body envs.2 bodySource bodyGlobals
    have envEq := recLocals_footprint_transport (T₁ := T₁) (T₂ := T₂) currentVs currentLocals params recs
      (fun id h => same id (by obtain ⟨b, hb, h⟩ := h; exact types b hb id h))
    exact .letRec (envEq.symm.trans env)
      (fun b hb => ihs b hb envs.1 (fun id h => source id (.inl ⟨⟨b, hb⟩, .inr h⟩))
        (fun target h => globals target (.inl ⟨⟨b, hb⟩, h⟩)))
      (ihb envs.2 bodySource bodyGlobals) ((moveTy _ _ output).symm.trans result)
  case ifExpr c t e ihc iht ihe =>
    exact .ifExpr
      (ihc locals (fun id h => source id (.inl h)) (fun target h => globals target (.inl h)))
      (iht locals (fun id h => source id (.inr (.inl h))) (fun target h => globals target (.inr (.inl h))))
      (ihe locals (fun id h => source id (.inr (.inr h))) (fun target h => globals target (.inr (.inr h))))
  case caseExpr checka checkb scrut exhaustive armLocals arms default ihs iha ihd =>
    rename_i currentVs inputTy outputTy currentLocals scrutExpr armList fallback
    have input : TypesWithin P _ := fun id h => source id (.inr (.inl h))
    have output : TypesWithin P _ := fun id h => source id (.inr (.inr (.inl h)))
    have annotations : ∀ (arm : CoreCaseArm), arm ∈ armList → ∀ id, arm.AnnotationUsesType id → P id :=
      fun arm ha id h => source id (.inr (.inr (.inr (.inl ⟨⟨arm, ha⟩, .inl h⟩))))
    have armSame : ∀ (arm : CoreCaseArm), arm ∈ armList → ∀ id, inputTy.UsesType id ∨ arm.AnnotationUsesType id →
        typeDecl T₁ id = typeDecl T₂ id := by
      intro arm ha id h
      exact same id (h.elim (input id) (annotations arm ha id))
    refine .caseExpr ((moveTy _ _ input).symm.trans checka) ((moveTy _ _ output).symm.trans checkb)
      (ihs locals (fun id h => source id (.inl h)) (fun target h => globals target (.inl h)))
      ((exhaustive_footprint_transport _ _ _ (fun id h => same id (input id h))).symm.trans exhaustive) ?_ ?_ ?_
    · intro arm ha
      have equality := semArmLocals_footprint_transport currentVs currentLocals inputTy arm (armSame arm ha)
      have envEquality := semArmEnv_footprint_transport currentVs currentLocals inputTy arm (armSame arm ha)
      rw [← equality, ← envEquality]
      exact armLocals arm ha
    · intro arm ha
      have oldLocals := semArmLocals_within locals (annotations arm ha) (armLocals arm ha)
      have transported := iha arm ha oldLocals
        (fun id h => source id (.inr (.inr (.inr (.inl ⟨⟨arm, ha⟩, .inr h⟩)))))
        (fun target h => globals target (.inr (.inl ⟨⟨arm, ha⟩, h⟩)))
      rw [← semArmEnv_footprint_transport currentVs currentLocals inputTy arm (armSame arm ha)]
      exact transported
    · intro body hd
      exact ihd body hd locals
        (fun id h => source id (.inr (.inr (.inr (.inr ⟨⟨body, hd⟩, h⟩)))))
        (fun target h => globals target (.inr (.inr ⟨⟨body, hd⟩, h⟩)))
  case vecLit check elems ih =>
    exact .vecLit ((moveTy _ _ (fun id h => source id (.inl h))).symm.trans check)
      (fun e he => ih e he locals (fun id h => source id (.inr ⟨⟨e, he⟩, h⟩))
        (fun target h => globals target ⟨⟨e, he⟩, h⟩))

/-- Simultaneous, footprint-sensitive nominal and global environment transport.
    The root set is computed from syntax and lexical/referenced schemes; it does
    not assume the desired destination typing judgment. -/
theorem HasType_footprint_transport {T₁ T₂ : TypeEnv} {G₁ G₂ : GlobalEnv}
    {L : Locals} {vs : List Nat} {e : CoreExpr} {ty : CoreType}
    (typed : HasType T₁ G₁ L vs e ty)
    (types : ∀ id, SourceTypeFootprint T₁ G₁ L e id → typeDecl T₁ id = typeDecl T₂ id)
    (defs : ∀ id, e.UsesDef id → lookup id G₁ = lookup id G₂) :
    HasType T₂ G₂ L vs e ty := by
  apply HasType_def_footprint_transport (G₁ := G₁) _ defs
  apply HasType_type_footprint_transport
    (P := SourceTypeFootprint T₁ G₁ L e) (TypeFootprint_nominallyClosed _ _) types typed
  · intro entry mem id used
    exact .root (.inr (.inl ⟨entry, mem, used⟩))
  · intro id used
    exact .root (.inl used)
  · intro target used scheme found id typeUsed
    exact .root (.inr (.inr ⟨target, used, scheme, found, typeUsed⟩))

/-- Inferred results, including empty-container element types, are included in
    the explicit linked source footprint. -/
theorem HasType_result_type_footprint {T : TypeEnv} {G : GlobalEnv}
    {L : Locals} {vs : List Nat} {e : CoreExpr} {ty : CoreType}
    (typed : HasType T G L vs e ty) :
    TypesWithin (SourceTypeFootprint T G L e) ty := by
  apply HasType_resultWithin (TypeFootprint_nominallyClosed _ _) typed
  · intro entry mem id used
    exact .root (.inr (.inl ⟨entry, mem, used⟩))
  · intro id used
    exact .root (.inl used)
  · intro target used scheme found id typeUsed
    exact .root (.inr (.inr ⟨target, used, scheme, found, typeUsed⟩))

end GneissCore
