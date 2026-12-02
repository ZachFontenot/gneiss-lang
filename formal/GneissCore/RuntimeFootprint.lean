import GneissCore.ValueTyping
import GneissCore.Footprint

namespace GneissCore

def erasedBindingBody : ErasedRecBinding → ErasedExpr
  | .mk _ rhs => rhs

def erasedArmBody : ErasedCaseArm → ErasedExpr
  | .ctor _ _ body | .lit _ body => body

private theorem erasedBindingBody_size (b : ErasedRecBinding) :
    sizeOf (erasedBindingBody b) < sizeOf b := by
  cases b <;> simp [erasedBindingBody] <;> omega

private theorem erasedArmBody_size (a : ErasedCaseArm) :
    sizeOf (erasedArmBody a) < sizeOf a := by
  cases a <;> simp [erasedArmBody] <;> omega

def ErasedExpr.UsesDef (id : DefId) : ErasedExpr → Prop
  | .lit _ | .localVar _ | .ctor _ | .prim _ => False
  | .globalVar target => id = target
  | .lam _ body => body.UsesDef id
  | .app f x => f.UsesDef id ∨ x.UsesDef id
  | .letExpr _ rhs body => rhs.UsesDef id ∨ body.UsesDef id
  | .letRec bindings body => (∃ b : {b // b ∈ bindings}, (erasedBindingBody b.val).UsesDef id) ∨ body.UsesDef id
  | .ifExpr c t e => c.UsesDef id ∨ t.UsesDef id ∨ e.UsesDef id
  | .caseExpr s arms default => s.UsesDef id ∨
      (∃ arm : {arm // arm ∈ arms}, (erasedArmBody arm.val).UsesDef id) ∨
      (∃ body : {body // default = some body}, body.val.UsesDef id)
  | .vecLit elems => ∃ e : {e // e ∈ elems}, e.val.UsesDef id
termination_by e => sizeOf e
decreasing_by
  all_goals simp_wf
  all_goals first
    | omega
    | (have h := List.sizeOf_lt_of_mem b.property; have h' := erasedBindingBody_size b.val; omega)
    | (have h := List.sizeOf_lt_of_mem arm.property; have h' := erasedArmBody_size arm.val; omega)
    | (have h := List.sizeOf_lt_of_mem e.property; omega)
    | (have h := congrArg sizeOf body.property; (try simp at h); omega)


@[simp] theorem erase_usesDef (e : CoreExpr) (id : DefId) :
    (erase e).UsesDef id ↔ e.UsesDef id := by
  cases e with
  | lit | localVar | globalVar | ctor | prim => simp [erase, ErasedExpr.UsesDef, CoreExpr.UsesDef]
  | lam param a body => simpa [erase, ErasedExpr.UsesDef, CoreExpr.UsesDef] using erase_usesDef body id
  | app f x => simp [erase, ErasedExpr.UsesDef, CoreExpr.UsesDef, erase_usesDef f id, erase_usesDef x id]
  | letExpr param params a rhs body =>
    simp [erase, ErasedExpr.UsesDef, CoreExpr.UsesDef, erase_usesDef rhs id, erase_usesDef body id]
  | ifExpr c t e =>
    simp [erase, ErasedExpr.UsesDef, CoreExpr.UsesDef, erase_usesDef c id, erase_usesDef t id, erase_usesDef e id]
  | letRec params bindings body =>
    have ih : ∀ b ∈ bindings, (erasedBindingBody (eraseBinding b)).UsesDef id ↔ b.rhs.UsesDef id := by
      intro b hb
      cases b with
      | mk name ty rhs => simpa [eraseBinding, erasedBindingBody, CoreRecBinding.rhs] using erase_usesDef rhs id
    simp only [erase, ErasedExpr.UsesDef, CoreExpr.UsesDef, erase_usesDef body id]
    apply or_congr_left
    simp only [Subtype.exists, List.mem_map, exists_prop]
    constructor
    · rintro ⟨b, ⟨source, mem, rfl⟩, used⟩
      exact ⟨source, mem, (ih source mem).mp used⟩
    · rintro ⟨source, mem, used⟩
      exact ⟨eraseBinding source, ⟨source, mem, rfl⟩, (ih source mem).mpr used⟩
  | vecLit a elements =>
    have ih : ∀ e ∈ elements, (erase e).UsesDef id ↔ e.UsesDef id := by
      intro e he; exact erase_usesDef e id
    simp only [erase, ErasedExpr.UsesDef, CoreExpr.UsesDef, Subtype.exists, List.mem_map, exists_prop]
    constructor
    · rintro ⟨e, ⟨source, mem, rfl⟩, used⟩
      exact ⟨source, mem, (ih source mem).mp used⟩
    · rintro ⟨source, mem, used⟩
      exact ⟨erase source, ⟨source, mem, rfl⟩, (ih source mem).mpr used⟩
  | caseExpr scrut a b arms default =>
    have ih : ∀ arm ∈ arms, (erasedArmBody (eraseArm arm)).UsesDef id ↔ (armBody arm).UsesDef id := by
      intro arm ha
      cases arm with
      | ctor ctorId bs body => simpa [eraseArm, erasedArmBody, armBody] using erase_usesDef body id
      | lit lit body => simpa [eraseArm, erasedArmBody, armBody] using erase_usesDef body id
    have armsEq : (∃ arm : {arm // arm ∈ arms.map eraseArm}, (erasedArmBody arm.val).UsesDef id) ↔
        (∃ arm : {arm // arm ∈ arms}, (armBody arm.val).UsesDef id) := by
      simp only [Subtype.exists, List.mem_map, exists_prop]
      constructor
      · rintro ⟨arm, ⟨source, mem, rfl⟩, used⟩
        exact ⟨source, mem, (ih source mem).mp used⟩
      · rintro ⟨source, mem, used⟩
        exact ⟨eraseArm source, ⟨source, mem, rfl⟩, (ih source mem).mpr used⟩
    cases default with
    | none => simp [erase, ErasedExpr.UsesDef, CoreExpr.UsesDef, erase_usesDef scrut id, armsEq]
    | some body => simp [erase, ErasedExpr.UsesDef, CoreExpr.UsesDef, erase_usesDef scrut id, erase_usesDef body id, armsEq]
termination_by sizeOf e
decreasing_by
  all_goals simp_wf
  all_goals first
    | omega
    | (have h := List.sizeOf_lt_of_mem hb; (try simp at h); omega)
    | (have h := List.sizeOf_lt_of_mem he; (try simp at h); omega)
    | (have h := List.sizeOf_lt_of_mem ha; (try simp at h); omega)

def RuntimeValue.UsesDef (id : DefId) : RuntimeValue → Prop
  | .lit _ => False
  | .globalVal target => id = target
  | .closure _ body captures => body.UsesDef id ∨
      ∃ entry : {entry // entry ∈ captures}, entry.val.2.UsesDef id
  | .recClosure _ bindings captures =>
      (∃ b : {b // b ∈ bindings}, (erasedBindingBody b.val).UsesDef id) ∨
      ∃ entry : {entry // entry ∈ captures}, entry.val.2.UsesDef id
  | .ctor _ args | .prim _ args | .adt _ args | .vec args =>
      ∃ arg : {arg // arg ∈ args}, arg.val.UsesDef id
  | .intMap entries => ∃ entry : {entry // entry ∈ entries}, entry.val.2.UsesDef id
  | .strMap entries => ∃ entry : {entry // entry ∈ entries}, entry.val.2.UsesDef id
termination_by value => sizeOf value
decreasing_by
  all_goals simp_wf
  all_goals first
    | (have h := List.sizeOf_lt_of_mem entry.property
       have h' : sizeOf entry.val.2 < sizeOf entry.val := by cases entry.val; simp; omega
       omega)
    | (have h := List.sizeOf_lt_of_mem arg.property; omega)

@[simp] theorem eraseBinding_usesDef (b : CoreRecBinding) (id : DefId) :
    (erasedBindingBody (eraseBinding b)).UsesDef id ↔ b.rhs.UsesDef id := by
  cases b
  simp [eraseBinding, erasedBindingBody, CoreRecBinding.rhs]

/-- Retained values only depend on global schemes referenced in their handles,
    pinned code, recursive groups, and nested captures/collections. -/
theorem HasTypeVal_def_footprint_transport {T : TypeEnv} {G₁ G₂ : GlobalEnv}
    {vs : List Nat} {value : RuntimeValue} {ty : CoreType}
    (typed : HasTypeVal T G₁ vs value ty)
    (same : ∀ id, value.UsesDef id → lookup id G₁ = lookup id G₂) :
    HasTypeVal T G₂ vs value ty := by
  induction typed <;> simp only [RuntimeValue.UsesDef] at same
  case lit => exact .lit
  case globalVal found inst => exact .globalVal ((same _ rfl).symm.trans found) inst
  case closure code total captures ih =>
    refine .closure (HasType_def_footprint_transport code ?_) total ?_
    · intro ref used
      simp only [CoreExpr.UsesDef] at used
      apply same ref
      exact .inl ((erase_usesDef _ _).mpr used)
    · intro localId scheme value localFound valueFound args ty inst
      apply ih localId scheme value localFound valueFound args ty inst
      intro ref used
      obtain ⟨entry, mem, eq⟩ := lookup_mem valueFound
      exact same ref (.inr ⟨⟨entry, mem⟩, eq.symm ▸ used⟩)
  case recClosure code lambdas unique fresh total captures member ident ty ih =>
    refine .recClosure (fun binding hb => HasType_def_footprint_transport (code binding hb) ?_)
      lambdas unique fresh total ?_ member ident ty
    · intro ref used
      exact same ref (.inl ⟨⟨eraseBinding binding, List.mem_map.mpr ⟨binding, hb, rfl⟩⟩,
        (eraseBinding_usesDef _ _).mpr used⟩)
    · intro localId scheme value localFound valueFound args ty inst
      apply ih localId scheme value localFound valueFound args ty inst
      intro ref used
      obtain ⟨entry, mem, eq⟩ := lookup_mem valueFound
      exact same ref (.inr ⟨⟨entry, mem⟩, eq.symm ▸ used⟩)
  case ctor scheme inst count fields ih =>
    exact .ctor scheme inst count (fun pair mem => ih pair mem
      (fun ref used => same ref ⟨⟨pair.1, (List.of_mem_zip mem).1⟩, used⟩))
  case prim scheme inst count unsaturated fields ih =>
    exact .prim scheme inst count unsaturated (fun pair mem => ih pair mem
      (fun ref used => same ref ⟨⟨pair.1, (List.of_mem_zip mem).1⟩, used⟩))
  case adt scheme inst count fields ih =>
    exact .adt scheme inst count (fun pair mem => ih pair mem
      (fun ref used => same ref ⟨⟨pair.1, (List.of_mem_zip mem).1⟩, used⟩))
  case vec wf values ih =>
    exact .vec wf (fun value mem => ih value mem (fun ref used => same ref ⟨⟨value, mem⟩, used⟩))
  case intMap wf values ih =>
    exact .intMap wf (fun entry mem => ih entry mem (fun ref used => same ref ⟨⟨entry, mem⟩, used⟩))
  case strMap wf values ih =>
    exact .strMap wf (fun entry mem => ih entry mem (fun ref used => same ref ⟨⟨entry, mem⟩, used⟩))

namespace FootprintExample

def oldTypes : TypeEnv :=
  [⟨99, "Unrelated", [], [⟨⟨99, 0⟩, "Old", [.prim .int]⟩]⟩]

def newTypes : TypeEnv :=
  [⟨99, "Unrelated", [], [⟨⟨99, 0⟩, "New", [.prim .bool, .prim .string]⟩]⟩]

def oldGlobals : GlobalEnv := [("unrelated", .mono (.prim .int))]
def newGlobals : GlobalEnv := [("unrelated", .mono (.prim .bool))]
def identity : CoreExpr := .lam 0 (.prim .int) (.localVar 0 [])
def retained : RuntimeValue := .closure 0 (.localVar 0) []
def identityType : CoreType := .fun (.prim .int) (.prim .int)

theorem old_code : HasType oldTypes oldGlobals [] [] identity identityType := by
  unfold identity identityType
  refine .lam (inner := [(0, .mono (.prim .int))]) ?_ ?_ ?_
  · simp [checkTy]
  · simp [bindLocal, lookup, require, TypeScheme.mono] <;> rfl
  · refine .localVar (s := .mono (.prim .int)) ?_ ?_
    · simp [lookup]
    · simp [semInstantiate, TypeScheme.mono, require, checkTy] <;> rfl

theorem no_source_types (id : TypeId) : ¬ SourceTypeFootprint oldTypes oldGlobals [] identity id := by
  intro h
  induction h with
  | root h => simp [SourceTypeRoots, identity, CoreExpr.UsesType, CoreExpr.UsesDef,
      CoreType.UsesType] at h
  | field parent found ctor field uses ih => exact ih

theorem new_code : HasType newTypes newGlobals [] [] identity identityType := by
  apply HasType_footprint_transport old_code
  · intro id used
    exact False.elim (no_source_types id used)
  · intro id used
    simp [identity, CoreExpr.UsesDef] at used

theorem old_value : HasTypeVal oldTypes oldGlobals [] retained identityType := by
  apply (show HasTypeVal oldTypes oldGlobals [] (.closure 0 (erase (.localVar 0 [])) []) identityType →
    HasTypeVal oldTypes oldGlobals [] retained identityType from by simp [retained, erase])
  apply HasTypeVal.closure old_code
  · intro id scheme found
    simp [lookup] at found
  · intro id scheme value found
    simp [lookup] at found

theorem new_value : HasTypeVal newTypes newGlobals [] retained identityType := by
  apply (show HasTypeVal newTypes newGlobals [] (.closure 0 (erase (.localVar 0 [])) []) identityType →
    HasTypeVal newTypes newGlobals [] retained identityType from by simp [retained, erase])
  apply HasTypeVal.closure new_code
  · intro id scheme found
    simp [lookup] at found
  · intro id scheme value found
    simp [lookup] at found

/-- Both an unrelated nominal layout and a global signature change while the
    same pinned closure remains typed. The code transport uses the proved full
    source-footprint theorem, rather than re-running the destination checker. -/
theorem unrelated_layout_and_signature_closure_transport :
    HasTypeVal oldTypes oldGlobals [] retained identityType ∧
    HasTypeVal newTypes newGlobals [] retained identityType ∧
    typeDecl oldTypes 99 ≠ typeDecl newTypes 99 ∧
    lookup "unrelated" oldGlobals ≠ lookup "unrelated" newGlobals := by
  refine ⟨old_value, new_value, ?_, ?_⟩
  · intro equal
    have fields := congrArg (fun x => x.map (fun d => d.ctors.map CoreCtorDecl.fields)) equal
    simp [oldTypes, newTypes, typeDecl] at fields
  · simp [lookup, oldGlobals, newGlobals, TypeScheme.mono]

end FootprintExample

end GneissCore
