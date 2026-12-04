import GneissCore.Syntax

namespace GneissCore

mutual
/-- Runtime code has no type annotations, so polymorphic instances share code. -/
inductive ErasedExpr where
  | lit (value : Literal)
  | localVar (id : LocalId)
  | globalVar (id : DefId)
  | ctor (id : CtorId)
  | prim (op : String)
  | lam (param : LocalId) (body : ErasedExpr)
  | app (func arg : ErasedExpr)
  | letExpr (id : LocalId) (rhs body : ErasedExpr)
  | letRec (bindings : List ErasedRecBinding) (body : ErasedExpr)
  | ifExpr (cond thenBranch elseBranch : ErasedExpr)
  | caseExpr (scrutinee : ErasedExpr) (arms : List ErasedCaseArm) (default : Option ErasedExpr)
  | vecLit (elements : List ErasedExpr)
  deriving Repr, Inhabited
inductive ErasedRecBinding where
  | mk (id : LocalId) (rhs : ErasedExpr)
  deriving Repr, Inhabited
inductive ErasedCaseArm where
  | ctor (id : CtorId) (binders : List LocalId) (body : ErasedExpr)
  | lit (value : Literal) (body : ErasedExpr)
  deriving Repr, Inhabited
end

mutual
def erase : CoreExpr → ErasedExpr
  | .lit value => .lit value
  | .localVar id _ => .localVar id
  | .globalVar id _ => .globalVar id
  | .ctor id _ => .ctor id
  | .prim op _ => .prim op
  | .lam id _ body => .lam id (erase body)
  | .app func arg => .app (erase func) (erase arg)
  | .letExpr id _ _ rhs body => .letExpr id (erase rhs) (erase body)
  | .letRec _ bindings body => .letRec (bindings.map eraseBinding) (erase body)
  | .ifExpr cond yes no => .ifExpr (erase cond) (erase yes) (erase no)
  | .caseExpr scrutinee _ _ arms default =>
    .caseExpr (erase scrutinee) (arms.map eraseArm) (match default with | none => none | some body => some (erase body))
  | .vecLit _ elements => .vecLit (elements.map erase)
termination_by expr => sizeOf expr
def eraseBinding : CoreRecBinding → ErasedRecBinding
  | .mk id _ rhs => .mk id (erase rhs)
termination_by binding => sizeOf binding
def eraseArm : CoreCaseArm → ErasedCaseArm
  | .ctor id binders body => .ctor id (binders.map Prod.fst) (erase body)
  | .lit value body => .lit value (erase body)
termination_by arm => sizeOf arm
end

/-- A substitution does not descend through the type binders it crosses. -/
def shadowTySubst (bound : List TyVarId) (σ : TyVarId → CoreType) (id : TyVarId) : CoreType :=
  if id ∈ bound then .var id else σ id

mutual
/-- Substitute explicit annotations, shielding Let/LetRec RHS quantifiers.
    Capture avoidance additionally requires the replacement types not to mention
    crossed bound variables. Erasure invariance itself needs no such premise. -/
def substExpr (σ : TyVarId → CoreType) : CoreExpr → CoreExpr
  | .lit value => .lit value
  | .localVar id args => .localVar id (args.map (substTy σ))
  | .globalVar id args => .globalVar id (args.map (substTy σ))
  | .ctor id args => .ctor id (args.map (substTy σ))
  | .prim op args => .prim op (args.map (substTy σ))
  | .lam id ty body => .lam id (substTy σ ty) (substExpr σ body)
  | .app func arg => .app (substExpr σ func) (substExpr σ arg)
  | .letExpr id params ty rhs body =>
    .letExpr id params (substTy (shadowTySubst params σ) ty)
      (substExpr (shadowTySubst params σ) rhs) (substExpr σ body)
  | .letRec params bindings body =>
    .letRec params (bindings.map (substBinding (shadowTySubst params σ))) (substExpr σ body)
  | .ifExpr cond yes no => .ifExpr (substExpr σ cond) (substExpr σ yes) (substExpr σ no)
  | .caseExpr scrutinee a b arms default =>
    .caseExpr (substExpr σ scrutinee) (substTy σ a) (substTy σ b)
      (arms.map (substArm σ)) (match default with | none => none | some body => some (substExpr σ body))
  | .vecLit ty elements => .vecLit (substTy σ ty) (elements.map (substExpr σ))
termination_by expr => sizeOf expr
def substBinding (σ : TyVarId → CoreType) : CoreRecBinding → CoreRecBinding
  | .mk id ty rhs => .mk id (substTy σ ty) (substExpr σ rhs)
termination_by binding => sizeOf binding
def substArm (σ : TyVarId → CoreType) : CoreCaseArm → CoreCaseArm
  | .ctor id binders body =>
    .ctor id (binders.map (fun (localId, ty) => (localId, substTy σ ty))) (substExpr σ body)
  | .lit value body => .lit value (substExpr σ body)
termination_by arm => sizeOf arm
end

mutual
@[simp] theorem erase_substExpr (σ : TyVarId → CoreType) (expr : CoreExpr) :
    erase (substExpr σ expr) = erase expr := by
  cases expr with
  | lit | localVar | globalVar | ctor | prim => simp [substExpr, erase]
  | lam id ty body => simp [substExpr, erase, erase_substExpr σ body]
  | app func arg => simp [substExpr, erase, erase_substExpr σ func, erase_substExpr σ arg]
  | letExpr id params ty rhs body =>
    simp [substExpr, erase, erase_substExpr (shadowTySubst params σ) rhs, erase_substExpr σ body]
  | letRec params bindings body =>
    simp only [substExpr, erase, List.map_map, ErasedExpr.letRec.injEq]
    constructor
    · apply List.map_congr_left
      intro binding hb
      exact erase_substBinding (shadowTySubst params σ) binding
    · exact erase_substExpr σ body
  | ifExpr cond yes no =>
    simp [substExpr, erase, erase_substExpr σ cond, erase_substExpr σ yes, erase_substExpr σ no]
  | caseExpr scrutinee a b arms default =>
    cases default with
    | none =>
      simp only [substExpr, erase, List.map_map, ErasedExpr.caseExpr.injEq]
      refine ⟨erase_substExpr σ scrutinee, ?_, trivial⟩
      apply List.map_congr_left
      intro arm ha
      exact erase_substArm σ arm
    | some body =>
      simp only [substExpr, erase, List.map_map, ErasedExpr.caseExpr.injEq, Option.some.injEq]
      refine ⟨erase_substExpr σ scrutinee, ?_, erase_substExpr σ body⟩
      apply List.map_congr_left
      intro arm ha
      exact erase_substArm σ arm
  | vecLit ty elements =>
    simp only [substExpr, erase, List.map_map, ErasedExpr.vecLit.injEq]
    apply List.map_congr_left
    intro element he
    exact erase_substExpr σ element
termination_by sizeOf expr
@[simp] theorem erase_substBinding (σ : TyVarId → CoreType) (binding : CoreRecBinding) :
    eraseBinding (substBinding σ binding) = eraseBinding binding := by
  cases binding with
  | mk id ty rhs => simp [substBinding, eraseBinding, erase_substExpr σ rhs]
termination_by sizeOf binding
@[simp] theorem erase_substArm (σ : TyVarId → CoreType) (arm : CoreCaseArm) :
    eraseArm (substArm σ arm) = eraseArm arm := by
  cases arm with
  | ctor id binders body => simp [substArm, eraseArm, List.map_map, erase_substExpr σ body]
  | lit value body => simp [substArm, eraseArm, erase_substExpr σ body]
termination_by sizeOf arm
end

mutual
def erasedCtorAppSpine : ErasedExpr → Bool
  | .ctor _ => true
  | .app func arg => erasedNonExpansive arg && erasedCtorAppSpine func
  | _ => false

def erasedNonExpansive : ErasedExpr → Bool
  | .lit _ | .localVar _ | .globalVar _ | .ctor _ | .prim _ | .lam _ _ => true
  | .vecLit elems => erasedNonExpansiveList elems
  | .app func arg => erasedNonExpansive arg && erasedCtorAppSpine func
  | .letExpr _ rhs body => erasedNonExpansive rhs && erasedNonExpansive body
  | .letRec _ body => erasedNonExpansive body
  | .ifExpr cond thenBr elseBr =>
      erasedNonExpansive cond && erasedNonExpansive thenBr && erasedNonExpansive elseBr
  | .caseExpr scrutinee arms default =>
      erasedNonExpansive scrutinee && erasedNonExpansiveArms arms &&
      match default with | none => true | some body => erasedNonExpansive body

def erasedNonExpansiveList : List ErasedExpr → Bool
  | [] => true
  | e :: es => erasedNonExpansive e && erasedNonExpansiveList es

def erasedNonExpansiveArms : List ErasedCaseArm → Bool
  | [] => true
  | .ctor _ _ body :: rest => erasedNonExpansive body && erasedNonExpansiveArms rest
  | .lit _ body :: rest => erasedNonExpansive body && erasedNonExpansiveArms rest
end

mutual
theorem isCtorAppSpine_eq_erased (e : CoreExpr) :
    isCtorAppSpine e = erasedCtorAppSpine (erase e) := by
  cases e with
  | app func arg =>
    simp [isCtorAppSpine, erase, erasedCtorAppSpine,
      isNonExpansive_eq_erased arg, isCtorAppSpine_eq_erased func]
  | caseExpr _ _ _ _ default =>
    cases default <;> simp [isCtorAppSpine, erase, erasedCtorAppSpine]
  | _ => simp [isCtorAppSpine, erase, erasedCtorAppSpine]
termination_by sizeOf e

theorem isNonExpansive_eq_erased (e : CoreExpr) :
    isNonExpansive e = erasedNonExpansive (erase e) := by
  cases e with
  | lit | localVar | globalVar | ctor | prim | lam =>
    simp [isNonExpansive, erase, erasedNonExpansive]
  | vecLit _ elems =>
    simp [isNonExpansive, erase, erasedNonExpansive, isNonExpansiveList_eq_erased elems]
  | app func arg =>
    simp [isNonExpansive, erase, erasedNonExpansive,
      isNonExpansive_eq_erased arg, isCtorAppSpine_eq_erased func]
  | letExpr _ _ _ rhs body =>
    simp [isNonExpansive, erase, erasedNonExpansive,
      isNonExpansive_eq_erased rhs, isNonExpansive_eq_erased body]
  | letRec _ _ body =>
    simp [isNonExpansive, erase, erasedNonExpansive, isNonExpansive_eq_erased body]
  | ifExpr cond thenBr elseBr =>
    simp [isNonExpansive, erase, erasedNonExpansive,
      isNonExpansive_eq_erased cond, isNonExpansive_eq_erased thenBr, isNonExpansive_eq_erased elseBr]
  | caseExpr scrutinee _ _ arms default =>
    cases default with
    | none =>
      simp [isNonExpansive, erase, erasedNonExpansive,
        isNonExpansive_eq_erased scrutinee, isNonExpansiveArms_eq_erased arms]
    | some body =>
      simp [isNonExpansive, erase, erasedNonExpansive,
        isNonExpansive_eq_erased scrutinee, isNonExpansiveArms_eq_erased arms,
        isNonExpansive_eq_erased body]
termination_by sizeOf e

theorem isNonExpansiveList_eq_erased (es : List CoreExpr) :
    isNonExpansiveList es = erasedNonExpansiveList (es.map erase) := by
  cases es with
  | nil => rfl
  | cons e es =>
    simp [isNonExpansiveList, erasedNonExpansiveList,
      isNonExpansive_eq_erased e, isNonExpansiveList_eq_erased es]
termination_by sizeOf es

theorem isNonExpansiveArms_eq_erased (arms : List CoreCaseArm) :
    isNonExpansiveArms arms = erasedNonExpansiveArms (arms.map eraseArm) := by
  cases arms with
  | nil => rfl
  | cons arm rest =>
    cases arm with
    | ctor _ _ body | lit _ body =>
      simp [isNonExpansiveArms, eraseArm, erasedNonExpansiveArms,
        isNonExpansive_eq_erased body, isNonExpansiveArms_eq_erased rest]
termination_by sizeOf arms
end

theorem isNonExpansive_of_erase_eq {e₁ e₂ : CoreExpr} (h : erase e₁ = erase e₂) :
    isNonExpansive e₁ = isNonExpansive e₂ := by
  rw [isNonExpansive_eq_erased e₁, isNonExpansive_eq_erased e₂, h]

@[simp] theorem isNonExpansive_substExpr (σ : TyVarId → CoreType) (e : CoreExpr) :
    isNonExpansive (substExpr σ e) = isNonExpansive e :=
  isNonExpansive_of_erase_eq (erase_substExpr σ e)

@[simp] theorem valueRestricted_substExpr (params : List TyVarId) (σ : TyVarId → CoreType) (e : CoreExpr) :
    valueRestricted params (substExpr σ e) = valueRestricted params e := by
  simp [valueRestricted]

end GneissCore
