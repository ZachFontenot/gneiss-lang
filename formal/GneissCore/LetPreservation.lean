import GneissCore.RecursivePreservation
import GneissCore.AdministrativePreservation
import GneissCore.OpenSubstitution

namespace GneissCore

def polyGroupLocals (params : List Nat) (bindings : List CoreRecBinding) (outer : Locals) : Locals :=
  bindings.foldl (fun locals binding => (binding.id, ⟨params, binding.ty⟩) :: locals) outer

theorem bindLocal_fresh {id : LocalId}
    (bound : bindLocal locals id scheme = .ok inner) : lookup id locals = none := by
  unfold bindLocal at bound
  cases found : lookup id locals with
  | none => rfl
  | some old => simp [found, require, bind, Except.bind] at bound

theorem lookup_cons_none {id key : LocalId} {value : α} {entries : List (LocalId × α)}
    (absent : lookup id ((key, value) :: entries) = none) :
    lookup id entries = none ∧ key ≠ id := by
  by_cases equal : key = id
  · subst key; simp [lookup] at absent
  · exact ⟨by simpa [lookup, equal] using absent, equal⟩

theorem recLocalStep_shape
    (checked : recLocalStep T vs params before binding = .ok after) :
    (∃ param a body, binding.rhs = .lam param a body) ∧
    lookup binding.id before.1 = none ∧
    after = ((binding.id, .mono binding.ty) :: before.1,
      (binding.id, ⟨params, binding.ty⟩) :: before.2) := by
  cases binding with
  | mk localId ty rhs =>
    cases ty <;> cases rhs <;> simp only [recLocalStep] at checked <;> try cases checked
    simp only [bind, Except.bind] at checked
    split at checked <;> try contradiction
    split at checked <;> try contradiction
    rename_i mono monoBound
    split at checked <;> try contradiction
    rename_i poly polyBound
    have eq := Except.ok.inj checked
    subst after
    exact ⟨⟨_, _, _, rfl⟩, bindLocal_fresh monoBound,
      by rw [bindLocal_result monoBound, bindLocal_result polyBound]; rfl⟩

/-- Successful recursive local checking records exact ordered mono/poly tables,
    lambda-only code, unique identities, and freshness against outer locals. -/
theorem recLocalFold_shape
    (checked : bindings.foldlM (recLocalStep T vs params) before = .ok after) :
    after.1 = groupLocals bindings before.1 ∧
    after.2 = polyGroupLocals params bindings before.2 ∧
    (∀ binding ∈ bindings, ∃ param a body, binding.rhs = .lam param a body) ∧
    (bindings.map CoreRecBinding.id).Nodup ∧
    (∀ binding ∈ bindings, lookup binding.id before.1 = none) := by
  induction bindings generalizing before with
  | nil =>
    cases checked
    exact ⟨rfl, rfl, by simp, by simp, by simp⟩
  | cons binding bindings ih =>
    simp only [List.foldlM_cons, bind, Except.bind] at checked
    cases first : recLocalStep T vs params before binding with
    | error message => simp [first] at checked
    | ok middle =>
      simp only [first] at checked
      obtain ⟨lambda, fresh, rfl⟩ := recLocalStep_shape first
      obtain ⟨monoEq, polyEq, lambdas, unique, tailFresh⟩ := ih checked
      refine ⟨monoEq, polyEq, ?_, ?_, ?_⟩
      · intro b mem
        rcases List.mem_cons.mp mem with rfl | mem
        · exact lambda
        · exact lambdas b mem
      · simp only [List.map_cons, List.nodup_cons]
        refine ⟨?_, unique⟩
        intro mem
        obtain ⟨b, hb, same⟩ := List.mem_map.mp mem
        exact (lookup_cons_none (tailFresh b hb)).2 same.symm
      · intro b mem
        rcases List.mem_cons.mp mem with rfl | mem
        · exact fresh
        · exact (lookup_cons_none (tailFresh b mem)).1

/-- Generic recursive schemes bind the same sibling values under their
    quantified signatures in the surrounding body's original scope. -/
theorem HasTypeEnv.polyGroup {group : List ErasedRecBinding}
    (environmentTyped : HasTypeEnv T G vs environment locals)
    (each : ∀ binding ∈ bindings,
      HasTypeVal T G (params ++ vs) (.recClosure binding.id group captures) binding.ty) :
    HasTypeEnv T G vs
      (bindings.foldl (fun env binding =>
        (binding.id, .recClosure binding.id group captures) :: env) environment)
      (polyGroupLocals params bindings locals) := by
  induction bindings generalizing environment locals with
  | nil => exact environmentTyped
  | cons binding bindings ih =>
    apply ih
    · exact environmentTyped.cons (scheme := ⟨params, binding.ty⟩) (each binding (by simp))
    · intro member mem
      exact each member (by simp [mem])

theorem extendVars_outer_subset (extended : extendVars vs params = .ok innerVars) :
    ∀ v ∈ vs, v ∈ innerVars := by
  intro v hv
  simp [extendVars_scope extended, hv]

theorem extendVars_reorder (extended : extendVars vs params = .ok innerVars) :
    ∀ v ∈ innerVars, v ∈ params ++ vs := by
  intro v hv
  simpa [extendVars_scope extended] using hv

theorem preservation_letExpr (wellTyped : WellTypedGeneration T generation)
    (typed : HasTypeState T generation (.eval (.letExpr localId rhs body) env k) result) :
    HasTypeState T generation (.eval rhs env (.letBinding localId body env :: k)) result := by
  cases typed with
  | eval code continuation =>
    rename_i vs output
    obtain ⟨locals, source, closed, environmentTyped, sourceTyped, erased⟩ := code
    cases source <;> simp [erase] at erased
    case letExpr sourceId params a sourceRhs sourceBody =>
      obtain ⟨rfl, rfl, rfl⟩ := erased
      cases sourceTyped with
      | letExpr extended checked rhsTyped bound bodyTyped resultChecked _ =>
        have subset := extendVars_outer_subset extended
        have innerEnvironment := HasTypeEnv_weaken wellTyped.1.wellScoped
          (fun _ _ found => wellTyped.globals_closed found) environmentTyped subset
        exact .eval ⟨locals, sourceRhs, closed.weaken subset, innerEnvironment, rhsTyped, rfl⟩
          (.cons (.letBinding closed environmentTyped extended checked bound bodyTyped resultChecked) continuation)

theorem preservation_letReady (wellTyped : WellTypedGeneration T generation)
    (typed : HasTypeState T generation (.returnValue value (.letBinding localId body env :: k)) result) :
    HasTypeState T generation (.eval body ((localId, value) :: env) k) result := by
  cases typed with
  | returnValue valueTyped continuation =>
    cases continuation with
    | cons frame rest =>
      cases frame with
      | letBinding closed environmentTyped extended checked bound bodyTyped resultChecked =>
        have reorder := extendVars_reorder extended
        have generic := HasTypeVal_weaken wellTyped.1.wellScoped
          (fun _ _ found => wellTyped.globals_closed found) valueTyped reorder
        apply HasTypeState.eval (vs := _) (a := _)
        · refine ⟨_, _, closed.bind (TyClosedIn_weaken reorder (checkTy_closed _ checked)) bound,
            ?_, bodyTyped, rfl⟩
          rw [bindLocal_result bound]
          exact environmentTyped.cons generic
        · exact rest

theorem preservation_letRec (wellTyped : WellTypedGeneration T generation)
    (typed : HasTypeState T generation (.eval (.letRec group body) env k) result) :
    HasTypeState T generation (.eval body (recursiveEnv group env) k) result := by
  cases typed with
  | eval code continuation =>
    rename_i vs output
    obtain ⟨locals, source, closed, environmentTyped, sourceTyped, erased⟩ := code
    cases source <;> simp [erase] at erased
    case letRec params bindings sourceBody =>
      obtain ⟨rfl, rfl⟩ := erased
      cases sourceTyped with
      | letRec checked definitions bodyTyped resultChecked =>
        rename_i innerVars mono poly
        obtain ⟨_, extended, folded⟩ := recLocals_spec.mp checked
        obtain ⟨monoEq, polyEq, lambdas, unique, fresh⟩ := recLocalFold_shape folded
        dsimp only at monoEq polyEq fresh
        have subset := extendVars_outer_subset extended
        have innerEnvironment := HasTypeEnv_weaken wellTyped.1.wellScoped
          (fun _ _ found => wellTyped.globals_closed found) environmentTyped subset
        have innerClosed := closed.weaken subset
        have definitions' := definitions
        rw [monoEq] at definitions'
        have siblings : ∀ binding ∈ bindings,
            HasTypeVal T generation.schemes innerVars
              (.recClosure binding.id (bindings.map eraseBinding) env) binding.ty := by
          intro binding member
          exact recursive_group_values innerClosed definitions' lambdas unique fresh
            (fun _ _ found => innerEnvironment.total found)
            (fun _ _ _ found foundValue => innerEnvironment.capture found foundValue) member
        have genericSiblings : ∀ binding ∈ bindings,
            HasTypeVal T generation.schemes (params ++ vs)
              (.recClosure binding.id (bindings.map eraseBinding) env) binding.ty := by
          intro binding member
          exact HasTypeVal_weaken wellTyped.1.wellScoped
            (fun _ _ found => wellTyped.globals_closed found) (siblings binding member)
            (by intro v hv; simpa [extendVars_scope extended] using hv)
        have bodyEnvironment := environmentTyped.polyGroup genericSiblings
        rw [← recursiveEnv_source, ← polyEq] at bodyEnvironment
        exact .eval ⟨_, sourceBody, (recLocals_closed closed checked).2,
          bodyEnvironment, bodyTyped, rfl⟩ continuation

end GneissCore
