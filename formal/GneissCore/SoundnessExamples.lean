import GneissCore.Soundness

namespace GneissCore

def fallbackExample : CoreExpr :=
  .caseExpr (.lit (.int 1)) (.prim .int) (.prim .int) [] (some (.lit (.int 7)))

theorem fallback_example_typed : HasType [] [] [] [] fallbackExample (.prim .int) := by
  unfold fallbackExample
  apply HasType.caseExpr
  · simp [checkTy]
  · simp [checkTy]
  · exact .lit
  · rfl
  · simp
  · simp
  · intro body equal
    cases Option.some.inj equal
    exact .lit

/-- The machine must enter a case carrying a fallback, not only cases with none. -/
theorem fallback_case_execution (generation : GenTable) :
    MachineSteps generation (.eval (erase fallbackExample) [] []) (.returnValue (.lit (.int 7)) []) := by
  let frame : Frame := .caseArms [] (some (.lit (.int 7))) []
  have enter : MachineStep generation (.eval (erase fallbackExample) [] [])
      (.eval (.lit (.int 1)) [] [frame]) := by
    simpa [fallbackExample, erase, frame] using
      (MachineStep.caseExpr (generation := generation) (scrutinee := .lit (.int 1))
        (arms := []) (fallback := some (.lit (.int 7))) (env := []) (k := []))
  have literal : MachineStep generation (.eval (.lit (.int 1)) [] [frame])
      (.returnValue (.lit (.int 1)) [frame]) := .literal
  have fallback : MachineStep generation (.returnValue (.lit (.int 1)) [frame])
      (.eval (.lit (.int 7)) [] []) := .caseDefault rfl
  exact .tail (.tail (.tail (.tail .refl enter) literal) fallback) .literal

/-- A matching explicit arm still wins when the same case also has a fallback. -/
theorem selected_arm_with_fallback (generation : GenTable) :
    MachineStep generation
      (.returnValue (.lit (.int 1))
        [.caseArms [.lit (.int 1) (.lit (.int 8))] (some (.lit (.int 7))) []])
      (.eval (.lit (.int 8)) [] []) := .caseSelected rfl

end GneissCore
