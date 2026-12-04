import GneissCore.OpenSubstitution

namespace GneissCore.SubstitutionExample

/-- The nested local quantifier deliberately collides with the open instance below. -/
def identitySource : CoreExpr :=
  .lam 1 (.var 0)
    (.letExpr 2 [1] (.fun (.var 1) (.var 1))
      (.lam 3 (.var 1) (.localVar 3 [])) (.localVar 1 []))

def retainedIdentity : RuntimeValue :=
  .closure 1 (.letExpr 2 (.lam 3 (.localVar 3)) (.localVar 1)) []

theorem identity_source_typed :
    HasType [] [] [] [0] identitySource (.fun (.var 0) (.var 0)) := by
  unfold identitySource
  apply HasType.lam (inner := [(1, .mono (.var 0))])
  · simp [checkTy, require]
  · rfl
  · apply HasType.letExpr (innerVars := [1, 0])
      (inner := [(2, ⟨[1], .fun (.var 1) (.var 1)⟩), (1, .mono (.var 0))])
    · rfl
    · simp [checkTy, require] <;> rfl
    · apply HasType.lam (inner := [(3, .mono (.var 1)), (1, .mono (.var 0))])
      · simp [checkTy, require]
      · rfl
      · apply HasType.localVar (s := .mono (.var 1))
        · rfl
        · simp [semInstantiate, TypeScheme.mono, require, substOfList, checkTy] <;> rfl
    · rfl
    · apply HasType.localVar (s := .mono (.var 0))
      · rfl
      · simp [semInstantiate, TypeScheme.mono, require, substOfList, checkTy] <;> rfl
    · simp [checkTy, require]
    · rfl

theorem identity_value_generic :
    HasTypeVal [] [] [0] retainedIdentity (.fun (.var 0) (.var 0)) := by
  have typed := HasTypeVal.closure (captures := []) (by simp [LocalsClosed])
    identity_source_typed (by intro id scheme found; simp [lookup] at found)
    (by intro id scheme value found; simp [lookup] at found)
  simpa [identitySource, retainedIdentity, erase] using typed

/-- A single erased closure supports two different closed instances. -/
theorem retained_identity_two_instances :
    HasTypeVal [] [] [] retainedIdentity (.fun (.prim .int) (.prim .int)) ∧
    HasTypeVal [] [] [] retainedIdentity (.fun (.prim .bool) (.prim .bool)) := by
  have valid : WellScopedTypeEnv [] := by intro id decl found; simp [typeDecl] at found
  have globals : ∀ id scheme, lookup id ([] : GlobalEnv) = some scheme →
      TyClosedIn scheme.vars scheme.body := by intro id scheme found; simp [lookup] at found
  constructor
  · simpa only [substTy] using HasTypeVal_subst valid globals identity_value_generic
      (σ := fun _ => .prim .int) (dst := []) (by intro v member; simp [checkTy])
  · simpa only [substTy] using HasTypeVal_subst valid globals identity_value_generic
      (σ := fun _ => .prim .bool) (dst := []) (by intro v member; simp [checkTy])

/-- Instantiating 0 with open variable 1 must alpha-rename the nested binder 1.
    The retained runtime code remains exactly the same finite erased closure. -/
theorem open_instance_avoids_nested_capture :
    HasTypeVal [] [] [1] retainedIdentity (.fun (.var 1) (.var 1)) := by
  have valid : WellScopedTypeEnv [] := by intro id decl found; simp [typeDecl] at found
  have globals : ∀ id scheme, lookup id ([] : GlobalEnv) = some scheme →
      TyClosedIn scheme.vars scheme.body := by intro id scheme found; simp [lookup] at found
  simpa only [substTy] using HasTypeVal_subst valid globals identity_value_generic
    (σ := fun _ => .var 1) (dst := [1]) (by intro v member; simp [checkTy, require])

end GneissCore.SubstitutionExample
