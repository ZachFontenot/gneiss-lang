import GneissCore.Verify

namespace GneissCore

/-- Changing global implementations cannot affect source typing when every
    global scheme lookup is preserved. This lemma fixes the nominal type environment. -/
theorem HasType_global_transport {T : TypeEnv} {G₁ G₂ : GlobalEnv}
    (compatible : ∀ id, lookup id G₁ = lookup id G₂)
    {L : Locals} {vs : List Nat} {e : CoreExpr} {ty : CoreType}
    (typed : HasType T G₁ L vs e ty) : HasType T G₂ L vs e ty := by
  induction typed with
  | lit => exact .lit
  | localVar lookupEq inst => exact .localVar lookupEq inst
  | globalVar lookupEq inst =>
    exact .globalVar ((compatible _).symm.trans lookupEq) inst
  | ctor schemeEq inst => exact .ctor schemeEq inst
  | prim schemeEq inst => exact .prim schemeEq inst
  | lam checkEq bindEq _ ih => exact .lam checkEq bindEq ih
  | app _ _ ihFunc ihArg => exact .app ihFunc ihArg
  | letExpr extendEq checkEq _ bindEq _ resultEq vr ihRhs ihBody =>
    exact .letExpr extendEq checkEq ihRhs bindEq ihBody resultEq vr
  | letRec localsEq _ _ resultEq ihBindings ihBody =>
    exact .letRec localsEq ihBindings ihBody resultEq
  | ifExpr _ _ _ ihCond ihThen ihElse => exact .ifExpr ihCond ihThen ihElse
  | caseExpr scrutineeEq resultEq _ exhaustiveEq armLocalsEq _ _ ihScrutinee ihArms ihDefault =>
    exact .caseExpr scrutineeEq resultEq ihScrutinee exhaustiveEq armLocalsEq ihArms ihDefault
  | vecLit checkEq _ ih => exact .vecLit checkEq ih

end GneissCore
