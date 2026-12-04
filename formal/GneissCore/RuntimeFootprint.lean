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
  | .scope _ | .task _ | .chan _ | .selectArm _ | .lit _ | .bytes _ => False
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
  case bytes => exact .bytes
  case scope => exact .scope
  case chan checked => exact .chan checked
  case task checked => exact .task checked
  case selectArm checked => exact .selectArm checked
  case globalVal found inst => exact .globalVal ((same _ rfl).symm.trans found) inst
  case closure scopeValid code total captures ih =>
    refine .closure scopeValid (HasType_def_footprint_transport code ?_) total ?_
    · intro ref used
      simp only [CoreExpr.UsesDef] at used
      apply same ref
      exact .inl ((erase_usesDef _ _).mpr used)
    · intro localId scheme value localFound valueFound
      apply ih localId scheme value localFound valueFound
      intro ref used
      obtain ⟨entry, mem, eq⟩ := lookup_mem valueFound
      exact same ref (.inr ⟨⟨entry, mem⟩, eq.symm ▸ used⟩)
  case recClosure scopeValid code lambdas unique fresh total captures member ident ty ih =>
    refine .recClosure scopeValid (fun binding hb => HasType_def_footprint_transport (code binding hb) ?_)
      lambdas unique fresh total ?_ member ident ty
    · intro ref used
      exact same ref (.inl ⟨⟨eraseBinding binding, List.mem_map.mpr ⟨binding, hb, rfl⟩⟩,
        (eraseBinding_usesDef _ _).mpr used⟩)
    · intro localId scheme value localFound valueFound
      apply ih localId scheme value localFound valueFound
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
  apply HasTypeVal.closure (by intro entry mem; simp at mem) old_code
  · intro id scheme found
    simp [lookup] at found
  · intro id scheme value found
    simp [lookup] at found

theorem new_value : HasTypeVal newTypes newGlobals [] retained identityType := by
  apply (show HasTypeVal newTypes newGlobals [] (.closure 0 (erase (.localVar 0 [])) []) identityType →
    HasTypeVal newTypes newGlobals [] retained identityType from by simp [retained, erase])
  apply HasTypeVal.closure (by intro entry mem; simp at mem) new_code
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

/-- An old-source annotation certificate records one typing witness for an erased
    value. Its footprint contains that witness's source annotations, lexical
    schemes, explicit type applications (including phantom applications), and
    typed nested values. It mentions only the old environments, never destination
    typing.

    RuntimeValue itself does not retain erased annotation provenance. Consequently
    different source witnesses of the same runtime value may have different
    nominal footprints. A caller preserving the original source's dependencies
    must retain its chosen certificate as metadata; constructing a different
    certificate instead establishes erased-code retyping for that witness. -/
inductive FootprintedValue (T : TypeEnv) (G : GlobalEnv) (P : TypeId → Prop) :
    List Nat → RuntimeValue → CoreType → Prop where
  | lit : FootprintedValue T G P vs (.lit literal) literal.ty
  | bytes : FootprintedValue T G P vs (.bytes contents) (.prim .bytes)
  | scope {id : Nat} : FootprintedValue T G P vs (.scope id) (.prim .scope)
  | chan {id : Nat} : checkTy T vs a = .ok () → TypesWithin P a →
      FootprintedValue T G P vs (.chan id) (.chan a)
  | task {id : Nat} : checkTy T vs a = .ok () → TypesWithin P a →
      FootprintedValue T G P vs (.task id) (.task a)
  | selectArm {id : Nat} : checkTy T vs a = .ok () → TypesWithin P a →
      FootprintedValue T G P vs (.selectArm id) (.selectArm a)
  | globalVal {id : DefId} : lookup id G = some scheme →
      semInstantiate T vs scheme args = .ok (.fun a b) →
      TypesWithin P scheme.body → (∀ a ∈ args, TypesWithin P a) →
      FootprintedValue T G P vs (.globalVal id) (.fun a b)
  | closure {id : LocalId} : LocalsClosed vs locals →
      HasType T G locals vs (.lam id a body) (.fun a b) →
      LocalsWithin P locals → ExprWithin P (.lam id a body) →
      GlobalsWithin P G (.lam id a body) →
      (∀ localId scheme, lookup localId locals = some scheme →
        ∃ value, lookup localId captures = some value) →
      (∀ localId scheme value, lookup localId locals = some scheme →
        lookup localId captures = some value →
          FootprintedValue T G P (scheme.vars ++ vs) value scheme.body) →
      FootprintedValue T G P vs (.closure id (erase body) captures) (.fun a b)
  | recClosure {id : LocalId} : LocalsClosed vs locals →
      (∀ binding ∈ bindings,
        HasType T G (groupLocals bindings locals) vs binding.rhs binding.ty) →
      LocalsWithin P (groupLocals bindings locals) →
      (∀ binding ∈ bindings, ExprWithin P binding.rhs) →
      (∀ binding ∈ bindings, GlobalsWithin P G binding.rhs) →
      (∀ binding ∈ bindings, ∃ param a body, binding.rhs = .lam param a body) →
      (bindings.map CoreRecBinding.id).Nodup →
      (∀ binding ∈ bindings, lookup binding.id locals = none) →
      (∀ localId scheme, lookup localId locals = some scheme →
        ∃ value, lookup localId captures = some value) →
      (∀ localId scheme value, lookup localId locals = some scheme →
        lookup localId captures = some value →
          FootprintedValue T G P (scheme.vars ++ vs) value scheme.body) →
      binding ∈ bindings → binding.id = id → binding.ty = .fun a b →
      FootprintedValue T G P vs (.recClosure id (bindings.map eraseBinding) captures) (.fun a b)
  | ctor {id : CtorId} : semCtorScheme T id = .ok scheme →
      semInstantiate T vs scheme args = .ok (arrows inputTypes (.fun a b)) →
      P id.ty → (∀ a ∈ args, TypesWithin P a) →
      values.length = inputTypes.length →
      (∀ pair ∈ values.zip inputTypes, FootprintedValue T G P vs pair.1 pair.2) →
      FootprintedValue T G P vs (.ctor id values) (.fun a b)
  | prim : primSignature op = some scheme →
      semInstantiate T vs scheme args = .ok (arrows inputTypes (.fun a b)) →
      TypesWithin P scheme.body → (∀ a ∈ args, TypesWithin P a) →
      values.length = inputTypes.length → values.length < (primitiveArity op).getD 0 →
      (∀ pair ∈ values.zip inputTypes, FootprintedValue T G P vs pair.1 pair.2) →
      FootprintedValue T G P vs (.prim op values) (.fun a b)
  | adt {id : CtorId} : semCtorScheme T id = .ok scheme →
      semInstantiate T vs scheme args = .ok (arrows inputTypes (.adt id.ty args)) →
      P id.ty → (∀ a ∈ args, TypesWithin P a) →
      values.length = inputTypes.length →
      (∀ pair ∈ values.zip inputTypes, FootprintedValue T G P vs pair.1 pair.2) →
      FootprintedValue T G P vs (.adt id values) (.adt id.ty args)
  | vec : checkTy T vs a = .ok () → TypesWithin P a →
      (∀ value ∈ values, FootprintedValue T G P vs value a) →
      FootprintedValue T G P vs (.vec values) (.vec a)
  | intMap : checkTy T vs a = .ok () → TypesWithin P a →
      (∀ entry ∈ entries, FootprintedValue T G P vs entry.2 a) →
      FootprintedValue T G P vs (.intMap entries) (.intMap a)
  | strMap : checkTy T vs a = .ok () → TypesWithin P a →
      (∀ entry ∈ entries, FootprintedValue T G P vs entry.2 a) →
      FootprintedValue T G P vs (.strMap entries) (.strMap a)

/-- Simultaneous nominal/global transport of a selected retained annotation
    certificate. Agreement is restricted to its transitively closed footprint. -/
theorem FootprintedValue.transport {T₁ T₂ : TypeEnv} {G₁ G₂ : GlobalEnv}
    {P : TypeId → Prop} (closed : NominallyClosed T₁ P)
    (types : ∀ id, P id → typeDecl T₁ id = typeDecl T₂ id)
    {vs : List Nat} {value : RuntimeValue} {ty : CoreType}
    (certificate : FootprintedValue T₁ G₁ P vs value ty)
    (defs : ∀ id, value.UsesDef id → lookup id G₁ = lookup id G₂) :
    HasTypeVal T₂ G₂ vs value ty := by
  have moveInst (vs : List Nat) (scheme : TypeScheme) (args : List CoreType)
      (schemeWithin : TypesWithin P scheme.body)
      (argsWithin : ∀ a ∈ args, TypesWithin P a) :
      semInstantiate T₁ vs scheme args = semInstantiate T₂ vs scheme args :=
    semInstantiate_footprint_transport vs scheme args (fun id h => types id (by
      rcases h with h | ⟨a, ha, h⟩
      · exact schemeWithin id h
      · exact argsWithin a ha id h))
  induction certificate <;> simp only [RuntimeValue.UsesDef] at defs
  case lit => exact .lit
  case bytes => exact .bytes
  case scope => exact .scope
  case chan checked within =>
    exact .chan ((checkTy_footprint_transport _ _ _ _ (fun id used => types id (within id used))).symm.trans checked)
  case task checked within =>
    exact .task ((checkTy_footprint_transport _ _ _ _ (fun id used => types id (within id used))).symm.trans checked)
  case selectArm checked within =>
    exact .selectArm ((checkTy_footprint_transport _ _ _ _ (fun id used => types id (within id used))).symm.trans checked)
  case globalVal found inst schemeWithin argsWithin =>
    exact .globalVal ((defs _ rfl).symm.trans found)
      ((moveInst _ _ _ schemeWithin argsWithin).symm.trans inst)
  case closure scopeValid code locals source globals total captures ih =>
    refine .closure scopeValid ?_ total ?_
    · apply HasType_def_footprint_transport
        (HasType_type_footprint_transport closed types code locals source globals)
      intro id used
      exact defs id (.inl ((erase_usesDef _ _).mpr (by simpa only [CoreExpr.UsesDef] using used)))
    · intro localId scheme value localFound valueFound
      apply ih localId scheme value localFound valueFound
      intro id used
      obtain ⟨entry, mem, eq⟩ := lookup_mem valueFound
      exact defs id (.inr ⟨⟨entry, mem⟩, eq.symm ▸ used⟩)
  case recClosure scopeValid code locals source globals lambdas unique fresh total captures member ident ty ih =>
    refine .recClosure scopeValid (fun binding hb => ?_) lambdas unique fresh total ?_ member ident ty
    · apply HasType_def_footprint_transport
        (HasType_type_footprint_transport closed types (code binding hb) locals (source binding hb) (globals binding hb))
      intro id used
      exact defs id (.inl ⟨⟨eraseBinding binding, List.mem_map.mpr ⟨binding, hb, rfl⟩⟩,
        (eraseBinding_usesDef _ _).mpr used⟩)
    · intro localId scheme value localFound valueFound
      apply ih localId scheme value localFound valueFound
      intro id used
      obtain ⟨entry, mem, eq⟩ := lookup_mem valueFound
      exact defs id (.inr ⟨⟨entry, mem⟩, eq.symm ▸ used⟩)
  case ctor scheme inst root argsWithin count fields ih =>
    exact .ctor ((semCtorScheme_footprint_transport _ (types _ root)).symm.trans scheme)
      ((moveInst _ _ _ (semCtorScheme_within closed root scheme) argsWithin).symm.trans inst)
      count (fun pair mem => ih pair mem (fun id used => defs id ⟨⟨pair.1, (List.of_mem_zip mem).1⟩, used⟩))
  case prim scheme inst schemeWithin argsWithin count unsaturated fields ih =>
    exact .prim scheme ((moveInst _ _ _ schemeWithin argsWithin).symm.trans inst)
      count unsaturated (fun pair mem => ih pair mem (fun id used => defs id ⟨⟨pair.1, (List.of_mem_zip mem).1⟩, used⟩))
  case adt scheme inst root argsWithin count fields ih =>
    exact .adt ((semCtorScheme_footprint_transport _ (types _ root)).symm.trans scheme)
      ((moveInst _ _ _ (semCtorScheme_within closed root scheme) argsWithin).symm.trans inst)
      count (fun pair mem => ih pair mem (fun id used => defs id ⟨⟨pair.1, (List.of_mem_zip mem).1⟩, used⟩))
  case vec checked within values ih =>
    exact .vec ((checkTy_footprint_transport _ _ _ _ (fun id used => types id (within id used))).symm.trans checked)
      (fun value mem => ih value mem (fun id used => defs id ⟨⟨value, mem⟩, used⟩))
  case intMap checked within values ih =>
    exact .intMap ((checkTy_footprint_transport _ _ _ _ (fun id used => types id (within id used))).symm.trans checked)
      (fun value mem => ih value mem (fun id used => defs id ⟨⟨value, mem⟩, used⟩))
  case strMap checked within values ih =>
    exact .strMap ((checkTy_footprint_transport _ _ _ _ (fun id used => types id (within id used))).symm.trans checked)
      (fun value mem => ih value mem (fun id used => defs id ⟨⟨value, mem⟩, used⟩))

/-- Nominal tags survive erasure in constructor expressions and case arms. -/
def ErasedCaseArm.UsesTag (id : TypeId) : ErasedCaseArm → Prop
  | .ctor tag _ _ => id = tag.ty
  | .lit _ _ => False

def ErasedExpr.UsesNominal (id : TypeId) : ErasedExpr → Prop
  | .lit _ | .localVar _ | .globalVar _ => False
  | .ctor tag => id = tag.ty
  | .prim op => ∃ scheme, primSignature op = some scheme ∧ scheme.body.UsesType id
  | .lam _ body => body.UsesNominal id
  | .app f x => f.UsesNominal id ∨ x.UsesNominal id
  | .letExpr _ rhs body => rhs.UsesNominal id ∨ body.UsesNominal id
  | .letRec bindings body =>
      (∃ b : {b // b ∈ bindings}, (erasedBindingBody b.val).UsesNominal id) ∨ body.UsesNominal id
  | .ifExpr c t e => c.UsesNominal id ∨ t.UsesNominal id ∨ e.UsesNominal id
  | .caseExpr s arms default => s.UsesNominal id ∨
      (∃ arm : {arm // arm ∈ arms}, arm.val.UsesTag id ∨ (erasedArmBody arm.val).UsesNominal id) ∨
      (∃ body : {body // default = some body}, body.val.UsesNominal id)
  | .vecLit elems => ∃ e : {e // e ∈ elems}, e.val.UsesNominal id
termination_by e => sizeOf e
decreasing_by
  all_goals simp_wf
  all_goals first
    | omega
    | (have h := List.sizeOf_lt_of_mem b.property; have h' := erasedBindingBody_size b.val; omega)
    | (have h := List.sizeOf_lt_of_mem arm.property; have h' := erasedArmBody_size arm.val; omega)
    | (have h := List.sizeOf_lt_of_mem e.property; omega)
    | (have h := congrArg sizeOf body.property; (try simp at h); omega)

/-- Physical reachability includes even extra, lexically unused captures. -/
def RuntimeValue.UsesNominal (id : TypeId) : RuntimeValue → Prop
  | .scope _ | .task _ | .chan _ | .selectArm _ | .lit _ | .bytes _ | .globalVal _ => False
  | .closure _ body captures => body.UsesNominal id ∨
      ∃ entry : {entry // entry ∈ captures}, entry.val.2.UsesNominal id
  | .recClosure _ bindings captures =>
      (∃ b : {b // b ∈ bindings}, (erasedBindingBody b.val).UsesNominal id) ∨
      ∃ entry : {entry // entry ∈ captures}, entry.val.2.UsesNominal id
  | .ctor tag args | .adt tag args => id = tag.ty ∨
      ∃ arg : {arg // arg ∈ args}, arg.val.UsesNominal id
  | .prim op args => (∃ scheme, primSignature op = some scheme ∧ scheme.body.UsesType id) ∨
      ∃ arg : {arg // arg ∈ args}, arg.val.UsesNominal id
  | .vec args => ∃ arg : {arg // arg ∈ args}, arg.val.UsesNominal id
  | .intMap entries => ∃ entry : {entry // entry ∈ entries}, entry.val.2.UsesNominal id
  | .strMap entries => ∃ entry : {entry // entry ∈ entries}, entry.val.2.UsesNominal id
termination_by value => sizeOf value
decreasing_by
  all_goals simp_wf
  all_goals first
    | (have h := List.sizeOf_lt_of_mem entry.property
       have h' : sizeOf entry.val.2 < sizeOf entry.val := by cases entry.val; simp; omega
       omega)
    | (have h := List.sizeOf_lt_of_mem arg.property; omega)

def RuntimeTypeRoots (G : GlobalEnv) (value : RuntimeValue) (ty : CoreType) (id : TypeId) : Prop :=
  ty.UsesType id ∨ value.UsesNominal id ∨
    ∃ target, value.UsesDef target ∧ ∃ scheme,
      lookup target G = some scheme ∧ scheme.body.UsesType id

/-- Compatibility preserves the transitive nominal footprint of a selected
    old-source certificate, the observable runtime/result-type roots, and all
    referenced global schemes. Unrelated declarations and schemes may change.

    The existential certificate supports a separate erased-code retyping argument;
    it does not recover which annotations originally produced the erased value.
    For original-source provenance, the caller must supply the certificate retained
    with that source rather than choose a replacement witness. No destination
    typing judgment or whole-environment equality is assumed. -/
def CompatibleUpdate (T₁ T₂ : TypeEnv) (G₁ G₂ : GlobalEnv)
    (value : RuntimeValue) (ty : CoreType) : Prop :=
  ∃ P : TypeId → Prop, NominallyClosed T₁ P ∧
    FootprintedValue T₁ G₁ P [] value ty ∧
    (∀ id, RuntimeTypeRoots G₁ value ty id → P id) ∧
    (∀ id, P id → typeDecl T₁ id = typeDecl T₂ id) ∧
    (∀ id, value.UsesDef id → lookup id G₁ = lookup id G₂)

/-- Retained values survive simultaneous changes outside the compatible update's
    selected source footprint and referenced globals. The proof transports the
    old certificate structurally; it neither assumes destination typing nor
    rechecks code against the destination. The separate typing premise states the
    public API's precondition; the certificate also supplies old-source typing. -/
theorem live_update_preservation {T₁ T₂ : TypeEnv} {G₁ G₂ : GlobalEnv}
    {value : RuntimeValue} {ty : CoreType}
    (_typed : HasTypeVal T₁ G₁ [] value ty)
    (compatible : CompatibleUpdate T₁ T₂ G₁ G₂ value ty) :
    HasTypeVal T₂ G₂ [] value ty := by
  obtain ⟨P, closed, certificate, _, types, defs⟩ := compatible
  exact certificate.transport closed types defs

/-- The selected certificate must preserve the entire observable transitive
    nominal footprint, independently of which source annotations it selects. -/
theorem CompatibleUpdate.type_agreement {id : TypeId}
    (compatible : CompatibleUpdate T₁ T₂ G₁ G₂ value ty)
    (reachable : TypeFootprint T₁ (RuntimeTypeRoots G₁ value ty) id) :
    typeDecl T₁ id = typeDecl T₂ id := by
  obtain ⟨P, closed, _, roots, types, _⟩ := compatible
  apply types
  induction reachable with
  | root used => exact roots _ used
  | field parent found ctor field used ih => exact closed _ ih _ found _ ctor _ field _ used

theorem CompatibleUpdate.def_agreement {id : DefId}
    (compatible : CompatibleUpdate T₁ T₂ G₁ G₂ value ty)
    (used : value.UsesDef id) : lookup id G₁ = lookup id G₂ := by
  obtain ⟨_, _, _, _, _, defs⟩ := compatible
  exact defs id used

namespace FootprintExample

/-- An identity closure has an empty selected nominal certificate. The old and
    new tables differ in both layout and global signature outside its footprint. -/
theorem unrelated_update_compatible :
    CompatibleUpdate oldTypes newTypes oldGlobals newGlobals retained identityType := by
  refine ⟨fun _ => False, ?_, ?_, ?_, ?_, ?_⟩
  · intro id impossible
    exact False.elim impossible
  · apply (show FootprintedValue oldTypes oldGlobals (fun _ => False) []
        (.closure 0 (erase (.localVar 0 [])) []) identityType →
        FootprintedValue oldTypes oldGlobals (fun _ => False) [] retained identityType from by
        simp [retained, erase])
    apply FootprintedValue.closure (locals := [])
      (by intro entry mem; simp at mem) old_code
    · intro entry mem; simp at mem
    · intro id used
      simp [CoreExpr.UsesType, CoreType.UsesType] at used
    · intro target used
      simp [CoreExpr.UsesDef] at used
    · intro localId scheme found; simp [lookup] at found
    · intro localId scheme value found; simp [lookup] at found
  · intro id used
    simp [RuntimeTypeRoots, retained, identityType, RuntimeValue.UsesNominal,
      ErasedExpr.UsesNominal, RuntimeValue.UsesDef, ErasedExpr.UsesDef, CoreType.UsesType] at used
  · intro id impossible; exact False.elim impossible
  · intro id used
    simp [retained, RuntimeValue.UsesDef, ErasedExpr.UsesDef] at used

theorem simultaneous_layout_and_global_update :
    HasTypeVal newTypes newGlobals [] retained identityType ∧
    typeDecl oldTypes 99 ≠ typeDecl newTypes 99 ∧
    lookup "unrelated" oldGlobals ≠ lookup "unrelated" newGlobals := by
  exact ⟨live_update_preservation old_value unrelated_update_compatible,
    unrelated_layout_and_signature_closure_transport.2.2⟩

def nominalType : CoreType := .adt 99 []
def retainedConstructor : RuntimeValue := .adt ⟨99, 0⟩ [.lit (.int 7)]

theorem retained_constructor_typed :
    HasTypeVal oldTypes oldGlobals [] retainedConstructor nominalType := by
  apply HasTypeVal.adt (scheme := .mono (.fun (.prim .int) nominalType))
    (args := []) (inputTypes := [.prim .int])
  · rfl
  · simp [semInstantiate, nominalType, oldTypes, TypeScheme.mono, require,
      checkTy, typeDecl, substTy, arrows] <;> rfl
  · rfl
  · intro pair mem
    simp only [List.zip_cons_cons, List.zip_nil_right, List.mem_singleton] at mem
    subst pair
    exact .lit

def changedFieldTypes : TypeEnv :=
  [⟨99, "Unrelated", [], [⟨⟨99, 0⟩, "Old", [.prim .bool]⟩]⟩]

/-- Changing only the field type of a reachable constructor is incompatible. -/
theorem referenced_constructor_field_change_rejected :
    ¬ CompatibleUpdate oldTypes changedFieldTypes oldGlobals oldGlobals retainedConstructor nominalType := by
  intro compatible
  have same := compatible.type_agreement
    (TypeFootprint.root (Or.inl (show nominalType.UsesType 99 from by simp [nominalType, CoreType.UsesType])))
  have fields := congrArg (fun d => d.map (fun decl => decl.ctors.map CoreCtorDecl.fields)) same
  simp [oldTypes, changedFieldTypes, typeDecl] at fields

def referencedOldGlobals : GlobalEnv := [("active", .mono (.fun (.prim .int) (.prim .int)))]
def referencedNewGlobals : GlobalEnv := [("active", .mono (.fun (.prim .bool) (.prim .bool)))]

theorem retained_global_typed :
    HasTypeVal oldTypes referencedOldGlobals [] (.globalVal "active")
      (.fun (.prim .int) (.prim .int)) := by
  apply HasTypeVal.globalVal (args := []) (scheme := .mono (.fun (.prim .int) (.prim .int)))
  · rfl
  · simp [semInstantiate, TypeScheme.mono, require, checkTy, substTy] <;> rfl

/-- A referenced global cannot change its scheme even when all layouts agree. -/
theorem referenced_global_scheme_change_rejected :
    ¬ CompatibleUpdate oldTypes oldTypes referencedOldGlobals referencedNewGlobals
      (.globalVal "active") (.fun (.prim .int) (.prim .int)) := by
  intro compatible
  have same := compatible.def_agreement (show (RuntimeValue.globalVal "active").UsesDef "active" from by simp [RuntimeValue.UsesDef])
  simp [referencedOldGlobals, referencedNewGlobals, lookup, TypeScheme.mono] at same

theorem retained_empty_vector_typed :
    HasTypeVal oldTypes oldGlobals [] (.vec []) (.vec nominalType) := by
  apply HasTypeVal.vec
  · simp [nominalType, oldTypes, require, checkTy, typeDecl] <;> rfl
  · simp

theorem retained_empty_map_typed :
    HasTypeVal oldTypes oldGlobals [] (.intMap []) (.intMap nominalType) := by
  apply HasTypeVal.intMap
  · simp [nominalType, oldTypes, require, checkTy, typeDecl] <;> rfl
  · simp

/-- Empty storage does not erase a vector's nominal element dependency. -/
theorem empty_vector_element_layout_change_rejected :
    ¬ CompatibleUpdate oldTypes newTypes oldGlobals newGlobals (.vec []) (.vec nominalType) := by
  intro compatible
  have same := compatible.type_agreement
    (TypeFootprint.root (Or.inl (show (CoreType.vec nominalType).UsesType 99 from by
      simp [nominalType, CoreType.UsesType])))
  exact unrelated_layout_and_signature_closure_transport.2.2.1 same

/-- Maps likewise retain the layout dependency of an absent element. -/
theorem empty_map_element_layout_change_rejected :
    ¬ CompatibleUpdate oldTypes newTypes oldGlobals newGlobals (.intMap []) (.intMap nominalType) := by
  intro compatible
  have same := compatible.type_agreement
    (TypeFootprint.root (Or.inl (show (CoreType.intMap nominalType).UsesType 99 from by
      simp [nominalType, CoreType.UsesType])))
  exact unrelated_layout_and_signature_closure_transport.2.2.1 same

end FootprintExample

/-- Annotation certificates cover every value-typing constructor, including
    generic captures and recursive groups. A caller can always select all
    identities; useful live updates instead select a smaller closed footprint. -/
theorem HasTypeVal.footprinted_all
    (typed : HasTypeVal T G vs value ty) :
    FootprintedValue T G (fun _ => True) vs value ty := by
  induction typed with
  | lit => exact .lit
  | bytes => exact .bytes
  | scope => exact .scope
  | chan checked => exact .chan checked (fun _ _ => True.intro)
  | task checked => exact .task checked (fun _ _ => True.intro)
  | selectArm checked => exact .selectArm checked (fun _ _ => True.intro)
  | globalVal found inst => exact .globalVal found inst (fun _ _ => True.intro) (fun _ _ _ _ => True.intro)
  | closure scopeValid code total captures ih =>
    exact .closure scopeValid code (fun _ _ _ _ => True.intro)
      (fun _ _ => True.intro) (fun _ _ _ _ _ _ => True.intro) total ih
  | recClosure scopeValid code lambdas unique fresh total captures member ident ty ih =>
    exact .recClosure scopeValid code (fun _ _ _ _ => True.intro)
      (fun _ _ _ _ => True.intro) (fun _ _ _ _ _ _ _ _ => True.intro)
      lambdas unique fresh total ih member ident ty
  | ctor scheme inst count fields ih =>
    exact .ctor scheme inst True.intro (fun _ _ _ _ => True.intro) count ih
  | prim scheme inst count unsaturated fields ih =>
    exact .prim scheme inst (fun _ _ => True.intro) (fun _ _ _ _ => True.intro) count unsaturated ih
  | adt scheme inst count fields ih =>
    exact .adt scheme inst True.intro (fun _ _ _ _ => True.intro) count ih
  | vec checked values ih => exact .vec checked (fun _ _ => True.intro) ih
  | intMap checked values ih => exact .intMap checked (fun _ _ => True.intro) ih
  | strMap checked values ih => exact .strMap checked (fun _ _ => True.intro) ih

/-- Any typed retained value admits the identity update. -/
theorem CompatibleUpdate.refl (typed : HasTypeVal T G [] value ty) :
    CompatibleUpdate T T G G value ty := by
  exact ⟨fun _ => True, (fun _ _ _ _ _ _ _ _ _ _ => True.intro),
    typed.footprinted_all, (fun _ _ => True.intro), (fun _ _ => rfl), (fun _ _ => rfl)⟩

end GneissCore
