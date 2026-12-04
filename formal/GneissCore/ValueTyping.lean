import GneissCore.Semantics
import GneissCore.Transport
import GneissCore.SemanticTyping

namespace GneissCore

/-- Local schemes for one monomorphic instance of a recursive group. -/
def groupLocals (bindings : List CoreRecBinding) (outer : Locals) : Locals :=
  bindings.foldl (fun locals binding => (binding.id, .mono binding.ty) :: locals) outer

/-- Erased values retain their code and captures, but no type arguments. Typing
    supplies a scoped source-code witness for each closure. Generic capture typing
    remains valid under future type instantiation and nominal-table extensions.
    Recursive groups are finite:
    their typing premises mention the group's source, not recursive value trees. -/
inductive HasTypeVal (T : TypeEnv) (G : GlobalEnv) :
    List Nat → RuntimeValue → CoreType → Prop where
  | lit : HasTypeVal T G vs (.lit literal) literal.ty
  | bytes : HasTypeVal T G vs (.bytes contents) (.prim .bytes)
  | scope {id : Nat} : HasTypeVal T G vs (.scope id) (.prim .scope)
  | chan {id : Nat} : checkTy T vs a = .ok () →
      HasTypeVal T G vs (.chan id) (.chan a)
  | task {id : Nat} : checkTy T vs a = .ok () →
      HasTypeVal T G vs (.task id) (.task a)
  | selectArm {id : Nat} : checkTy T vs a = .ok () →
      HasTypeVal T G vs (.selectArm id) (.selectArm a)
  | globalVal {id : DefId} : lookup id G = some scheme →
      semInstantiate T vs scheme args = .ok (.fun a b) →
      HasTypeVal T G vs (.globalVal id) (.fun a b)
  | closure {id : LocalId} : LocalsClosed vs locals → HasType T G locals vs (.lam id a body) (.fun a b) →
      (∀ localId scheme, lookup localId locals = some scheme →
        ∃ value, lookup localId captures = some value) →
      (∀ localId scheme value, lookup localId locals = some scheme →
        lookup localId captures = some value →
          HasTypeVal T G (scheme.vars ++ vs) value scheme.body) →
      HasTypeVal T G vs (.closure id (erase body) captures) (.fun a b)
  | recClosure {id : LocalId} : LocalsClosed vs locals →
      (∀ binding ∈ bindings,
        HasType T G (groupLocals bindings locals) vs binding.rhs binding.ty) →
      (∀ binding ∈ bindings, ∃ param a body, binding.rhs = .lam param a body) →
      (bindings.map CoreRecBinding.id).Nodup →
      (∀ binding ∈ bindings, lookup binding.id locals = none) →
      (∀ localId scheme, lookup localId locals = some scheme →
        ∃ value, lookup localId captures = some value) →
      (∀ localId scheme value, lookup localId locals = some scheme →
        lookup localId captures = some value →
          HasTypeVal T G (scheme.vars ++ vs) value scheme.body) →
      binding ∈ bindings → binding.id = id → binding.ty = .fun a b →
      HasTypeVal T G vs (.recClosure id (bindings.map eraseBinding) captures) (.fun a b)
  | ctor {id : CtorId} : semCtorScheme T id = .ok scheme →
      semInstantiate T vs scheme args = .ok (arrows inputTypes (.fun a b)) →
      values.length = inputTypes.length →
      (∀ pair ∈ values.zip inputTypes, HasTypeVal T G vs pair.1 pair.2) →
      HasTypeVal T G vs (.ctor id values) (.fun a b)
  | prim : primSignature op = some scheme →
      semInstantiate T vs scheme args = .ok (arrows inputTypes (.fun a b)) →
      values.length = inputTypes.length →
      values.length < (primitiveArity op).getD 0 →
      (∀ pair ∈ values.zip inputTypes, HasTypeVal T G vs pair.1 pair.2) →
      HasTypeVal T G vs (.prim op values) (.fun a b)
  | adt {id : CtorId} : semCtorScheme T id = .ok scheme →
      semInstantiate T vs scheme args = .ok (arrows inputTypes (.adt id.ty args)) →
      values.length = inputTypes.length →
      (∀ pair ∈ values.zip inputTypes, HasTypeVal T G vs pair.1 pair.2) →
      HasTypeVal T G vs (.adt id values) (.adt id.ty args)
  | vec : checkTy T vs a = .ok () →
      (∀ value ∈ values, HasTypeVal T G vs value a) →
      HasTypeVal T G vs (.vec values) (.vec a)
  | intMap : checkTy T vs a = .ok () →
      (∀ entry ∈ entries, HasTypeVal T G vs entry.2 a) →
      HasTypeVal T G vs (.intMap entries) (.intMap a)
  | strMap : checkTy T vs a = .ok () →
      (∀ entry ∈ entries, HasTypeVal T G vs entry.2 a) →
      HasTypeVal T G vs (.strMap entries) (.strMap a)

/-- Every local lookup has a retained value typed at its generic scheme body.
    Instantiation follows from erased-value substitution. Extra captures are
    permitted and do not affect local lookup. -/
def HasTypeEnv (T : TypeEnv) (G : GlobalEnv) (vs : List Nat)
    (environment : RuntimeEnv) (locals : Locals) : Prop :=
  ∀ id scheme, lookup id locals = some scheme →
    ∃ value, lookup id environment = some value ∧
      HasTypeVal T G (scheme.vars ++ vs) value scheme.body

theorem HasTypeEnv_empty : HasTypeEnv T G vs [] [] := by
  intro id scheme found
  simp [lookup] at found

/-- Declaration invariants needed by constructor matching and the primitive ABI.
    In particular, merely checking field types does not protect Option/Result/Pair
    from incompatible layouts. These are the conditions enforced by verifyProgram. -/
def WellFormedTypes (T : TypeEnv) : Prop :=
  (T.map CoreTypeDecl.id).Nodup ∧
  (∀ decl ∈ T, decl.params.Nodup ∧ decl.ctors ≠ [] ∧
    (decl.ctors.map CoreCtorDecl.id).Nodup ∧
    ∀ ctor ∈ decl.ctors, ctor.id.ty = decl.id ∧
      ∀ field ∈ ctor.fields, checkTy T decl.params field = .ok ()) ∧
  (∀ canonical ∈ preludeTypes, ∀ decl, typeDecl T canonical.id = some decl →
    decl.params = canonical.params ∧ decl.ctors = canonical.ctors)

/-- Code entries are checked against the active scheme table. The runtime's
    constructor metadata must be the same well-formed table used by source typing. -/
def WellTypedGeneration (T : TypeEnv) (generation : GenTable) : Prop :=
  WellFormedTypes T ∧ generation.types = T ∧
  ∀ id entry, lookup id generation.entries = some entry →
    entry.scheme.vars.Nodup ∧ checkTy T entry.scheme.vars entry.scheme.body = .ok () ∧
    HasType T generation.schemes [] entry.scheme.vars entry.body entry.scheme.body

/-- Transport through replacement implementations does not inspect code in the
    generation. The pinned source witnesses and recursive groups are unchanged. -/
theorem HasTypeVal_global_transport {T : TypeEnv} {G₁ G₂ : GlobalEnv}
    (compatible : ∀ id, lookup id G₁ = lookup id G₂)
    {vs : List Nat} {value : RuntimeValue} {ty : CoreType}
    (typed : HasTypeVal T G₁ vs value ty) : HasTypeVal T G₂ vs value ty := by
  induction typed with
  | lit => exact .lit
  | bytes => exact .bytes
  | scope => exact .scope
  | chan checked => exact .chan checked
  | task checked => exact .task checked
  | selectArm checked => exact .selectArm checked
  | globalVal found inst => exact .globalVal ((compatible _).symm.trans found) inst
  | closure localsClosed code total captures ih =>
    exact .closure localsClosed (HasType_global_transport compatible code) total ih
  | recClosure localsClosed code lambdas unique fresh total captures member ident ty ih =>
    exact .recClosure localsClosed (fun binding hb => HasType_global_transport compatible (code binding hb))
      lambdas unique fresh total ih member ident ty
  | ctor scheme inst count fields ih => exact .ctor scheme inst count ih
  | prim scheme inst count unsaturated fields ih => exact .prim scheme inst count unsaturated ih
  | adt scheme inst count fields ih => exact .adt scheme inst count ih
  | vec wf values ih => exact .vec wf ih
  | intMap wf values ih => exact .intMap wf ih
  | strMap wf values ih => exact .strMap wf ih

end GneissCore
