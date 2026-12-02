import GneissCore.ApplicationPreservation
import GneissCore.OpenSubstitution

namespace GneissCore

/-- A generation entry can be retyped at any valid open instance without
    changing its erased code, even when fresh internal binders are required. -/
theorem global_entry_code (valid : WellTypedGeneration T generation)
    (found : lookup name generation.entries = some entry)
    (inst : semInstantiate T vs entry.scheme args = .ok ty) :
    HasTypeCode T generation.schemes vs [] (erase entry.body) ty := by
  have spec := semInstantiate_spec.mp inst
  have code := (valid.2.2 name entry found).2.2
  have instantiated := HasType_fresh_subst valid.1.wellScoped
    (fun _ _ h => valid.globals_closed h) code (by simp [LocalsClosed])
    (σ := substOfList (entry.scheme.vars.zip args)) (dst := vs)
    (substOfList_zip_checked spec.1 spec.2.1)
  simp only [freshenLocals, renameLocals, substLocals, List.map_nil] at instantiated
  rw [← spec.2.2.2] at instantiated
  exact ⟨[], _, by simp [LocalsClosed], HasTypeEnv_empty, instantiated, erase_freshenExpr _ _ _ _⟩

theorem preservation_applyGlobal {name : DefId}
    (valid : WellTypedGeneration T generation)
    (typed : HasTypeState T generation (.apply (.globalVal name) argument k) result)
    (found : lookup name generation.entries = some entry) :
    HasTypeState T generation (.eval (erase entry.body) [] (.globalArgument argument :: k)) result := by
  cases typed with
  | apply function argumentTyped continuation =>
    cases function with
    | globalVal schemeFound inst =>
      have same := schemeFound
      rw [GenTable.lookup_schemes, found] at same
      simp only [Option.map_some, Option.some.injEq] at same
      rw [← same] at inst
      exact .eval (global_entry_code valid found inst) (.cons (.globalArgument argumentTyped) continuation)

theorem preservation_globalConstant {name : DefId}
    (valid : WellTypedGeneration T generation)
    (typed : HasTypeState T generation (.eval (.globalVar name) env k) result)
    (found : lookup name generation.entries = some entry) :
    HasTypeState T generation (.eval (erase entry.body) [] k) result := by
  cases typed with
  | eval code continuation =>
    obtain ⟨scheme, args, schemeFound, inst⟩ := code.global
    have same : entry.scheme = scheme := by simpa [GenTable.lookup_schemes, found] using schemeFound
    rw [← same] at inst
    exact .eval (global_entry_code valid found inst) continuation

theorem preservation_localVar {localId : LocalId}
    (valid : WellTypedGeneration T generation)
    (typed : HasTypeState T generation (.eval (.localVar localId) env k) result)
    (found : lookup localId env = some value) :
    HasTypeState T generation (.returnValue value k) result := by
  cases typed with
  | eval code continuation =>
    obtain ⟨locals, source, closed, environmentTyped, sourceTyped, erased⟩ := code
    cases source <;> (try simp only [erase, ErasedExpr.localVar.injEq] at erased) <;> try cases erased
    case eval.localVar.refl args =>
      cases sourceTyped with
      | localVar sourceFound inst =>
        obtain ⟨captured, captureFound, captureTyped⟩ := HasTypeEnv_lookup valid.1.wellScoped
          (fun _ _ h => valid.globals_closed h) environmentTyped sourceFound inst
        have same : captured = value := Option.some.inj (captureFound.symm.trans found)
        subst captured
        exact .returnValue captureTyped continuation
    case eval.caseExpr scrutinee a b arms fallback => cases fallback <;> simp [erase] at erased

end GneissCore
