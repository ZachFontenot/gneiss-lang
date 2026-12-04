import GneissCore.Syntax

def Option.toExcept (o : Option α) (message : String) : Except String α :=
  match o with | some x => .ok x | none => .error message

namespace GneissCore

abbrev TypeEnv := List CoreTypeDecl
abbrev GlobalEnv := List (String × TypeScheme)
abbrev Locals := List (Nat × TypeScheme)

def lookup [BEq α] (key : α) (entries : List (α × β)) : Option β :=
  (entries.find? (fun p => p.1 == key)).map Prod.snd

def typeDecl (types : TypeEnv) (id : UInt64) : Option CoreTypeDecl :=
  types.find? (fun d => d.id == id)

def check (p : Prop) [Decidable p] (message : String) : Except String (PLift p) :=
  if h : p then .ok ⟨h⟩ else .error message

def require (condition : Bool) (message : String) : Except String Unit :=
  if condition then .ok () else .error message

def typeDepth : CoreType → Nat
  | .prim _ | .var _ => 1
  | .fun a b => 1 + max (typeDepth a) (typeDepth b)
  | .vec a | .intMap a | .strMap a | .chan a | .task a | .selectArm a => 1 + typeDepth a
  | .adt _ args => 1 + args.foldl (fun n a => max n (typeDepth a)) 0
termination_by t => sizeOf t

def checkTy (types : TypeEnv) (vars : List Nat) : CoreType → Except String Unit
  | .var n => require (vars.contains n) "unbound Core type variable"
  | .prim _ => .ok ()
  | .fun a b => do checkTy types vars a; checkTy types vars b
  | .vec a | .intMap a | .strMap a | .chan a | .task a | .selectArm a => checkTy types vars a
  | .adt id args => do
    let decl ← (typeDecl types id).toExcept "unknown Core TypeId"
    require (args.length == decl.params.length) "Core type constructor arity mismatch"
    args.attach.forM (fun a => checkTy types vars a.val)
termination_by t => sizeOf t
decreasing_by
  all_goals simp_wf
  all_goals first | omega | (have h := List.sizeOf_lt_of_mem a.property; omega)

def extendVars (outer added : List Nat) : Except String (List Nat) := do
  added.foldlM (fun vars n => do
    require (!vars.contains n) "duplicate or shadowed Core type binder"
    pure (n :: vars)) outer

def bindLocal (locals : Locals) (id : Nat) (scheme : TypeScheme) : Except String Locals := do
  require ((lookup id locals).isNone) "duplicate Core local identity"
  pure ((id, scheme) :: locals)

def instantiate (types : TypeEnv) (vars : List Nat) (scheme : TypeScheme)
    (args : List CoreType) : Except String CoreType := do
  require (scheme.vars.length == args.length) "Core type application arity mismatch"
  args.forM (checkTy types vars)
  let result := substTy (substOfList (scheme.vars.zip args)) scheme.body
  require (typeDepth result ≤ 1024) "Core nesting depth limit exceeded"
  checkTy types vars result
  pure result

def ctorScheme (types : TypeEnv) (id : CtorId) : Except String TypeScheme := do
  let decl ← (typeDecl types id.ty).toExcept "unknown constructor type"
  let ctor ← (decl.ctors.find? (fun c => c.id == id)).toExcept "unknown constructor tag"
  let body := ctor.fields.foldr CoreType.fun (.adt id.ty (decl.params.map CoreType.var))
  require (typeDepth body ≤ 1024) "Core nesting depth limit exceeded"
  pure ⟨decl.params, body⟩

/-- One ordered recursive-binding check, shared by execution and semantic proofs. -/
def recLocalStep (types : TypeEnv) (vars params : List Nat)
    (envs : Locals × Locals) : CoreRecBinding → Except String (Locals × Locals)
  | .mk id ty rhs => do
    match ty, rhs with
    | .fun _ _, .lam _ _ _ => pure ()
    | _, _ => throw "Core LetRec requires a function type and syntactic Lam RHS"
    checkTy types vars ty
    let mono ← bindLocal envs.1 id ⟨[], ty⟩
    let poly ← bindLocal envs.2 id ⟨params, ty⟩
    pure (mono, poly)

def recLocals (types : TypeEnv) (vars : List Nat) (locals : Locals)
    (params : List Nat) (bindings : List CoreRecBinding) : Except String (List Nat × Locals × Locals) := do
  require (!bindings.isEmpty) "empty Core recursive group"
  let innerVars ← extendVars vars params
  let (mono, poly) ← bindings.foldlM (recLocalStep types innerVars params) (locals, locals)
  pure (innerVars, mono, poly)

def armLocals (types : TypeEnv) (vars : List Nat) (locals : Locals)
    (scrutineeTy : CoreType) : CoreCaseArm → Except String Locals
  | .lit lit _ => do
    require (lit.ty == scrutineeTy) "Core type mismatch"
    pure locals
  | .ctor ctor binders _ => do
    let .adt id args := scrutineeTy | throw "constructor arm over non-ADT"
    require (id == ctor.ty) "wrong Core constructor arm"
    let decl ← (typeDecl types id).toExcept "unknown Core TypeId"
    let c ← (decl.ctors.find? (fun c => c.id == ctor)).toExcept "unknown Core case constructor"
    require (binders.length == c.fields.length) "Core case field count mismatch"
    (binders.zip c.fields).foldlM (fun inner ((localId, ty), field) => do
      checkTy types vars ty
      let expected := substTy (substOfList (decl.params.zip args)) field
      require (typeDepth expected ≤ 1024) "Core nesting depth limit exceeded"
      require (ty == expected) "Core type mismatch"
      bindLocal inner localId ⟨[], ty⟩) locals

/-- Semantic type application has no executable stack-depth restriction. -/
def semInstantiate (types : TypeEnv) (vars : List Nat) (scheme : TypeScheme)
    (args : List CoreType) : Except String CoreType := do
  require (scheme.vars.length == args.length) "Core type application arity mismatch"
  args.forM (checkTy types vars)
  let result := substTy (substOfList (scheme.vars.zip args)) scheme.body
  checkTy types vars result
  pure result

/-- Constructor typing is independent of the host's recursion limit. -/
def semCtorScheme (types : TypeEnv) (id : CtorId) : Except String TypeScheme := do
  let decl ← (typeDecl types id.ty).toExcept "unknown constructor type"
  let ctor ← (decl.ctors.find? (fun c => c.id == id)).toExcept "unknown constructor tag"
  pure ⟨decl.params, ctor.fields.foldr CoreType.fun (.adt id.ty (decl.params.map CoreType.var))⟩

def semArmLocals (types : TypeEnv) (vars : List Nat) (locals : Locals)
    (scrutineeTy : CoreType) : CoreCaseArm → Except String Locals
  | .lit lit _ => do
    require (lit.ty == scrutineeTy) "Core type mismatch"
    pure locals
  | .ctor ctor binders _ => do
    let .adt id args := scrutineeTy | throw "constructor arm over non-ADT"
    require (id == ctor.ty) "wrong Core constructor arm"
    let decl ← (typeDecl types id).toExcept "unknown Core TypeId"
    let c ← (decl.ctors.find? (fun c => c.id == ctor)).toExcept "unknown Core case constructor"
    require (binders.length == c.fields.length) "Core case field count mismatch"
    (binders.zip c.fields).foldlM (fun inner ((localId, ty), field) => do
      checkTy types vars ty
      let expected := substTy (substOfList (decl.params.zip args)) field
      require (ty == expected) "Core type mismatch"
      bindLocal inner localId ⟨[], ty⟩) locals

def armBody : CoreCaseArm → CoreExpr
  | .ctor _ _ body | .lit _ body => body

def exhaustive (types : TypeEnv) (ty : CoreType) (arms : List CoreCaseArm)
    (default : Option CoreExpr) : Except String Unit := do
  let mut ctors : List CtorId := []
  let mut lits : List Literal := []
  for arm in arms do
    match arm with
    | .ctor id _ _ =>
      require (!ctors.contains id) "duplicate Core constructor arm"
      ctors := id :: ctors
    | .lit lit _ =>
      require (!lits.contains lit) "duplicate Core literal arm"
      lits := lit :: lits
  let complete ← match ty with
    | .adt id _ => do
      let decl ← (typeDecl types id).toExcept "unknown Core TypeId"
      pure (ctors.length == decl.ctors.length)
    | .prim .bool => pure (lits.contains (.bool true) && lits.contains (.bool false))
    | .prim .unit => pure (lits.contains .unit)
    | .prim .int | .prim .char | .prim .string => pure false
    | _ => throw "Core Case requires an ADT or literal domain"
  require (complete || default.isSome) "non-exhaustive Core Case"

def armEnv (T : TypeEnv) (vs : List Nat) (L : Locals) (a : CoreType) (arm : CoreCaseArm) : Locals :=
  match armLocals T vs L a arm with | .ok inner => inner | .error _ => []

def semArmEnv (T : TypeEnv) (vs : List Nat) (L : Locals) (a : CoreType) (arm : CoreCaseArm) : Locals :=
  match semArmLocals T vs L a arm with | .ok inner => inner | .error _ => []

/-- Erasing a successful executable depth check preserves the semantic result. -/
theorem instantiate_sem (h : instantiate T vs scheme args = .ok ty) :
    semInstantiate T vs scheme args = .ok ty := by
  simp only [instantiate, semInstantiate, bind, Except.bind] at *
  split at h <;> try simp_all
  split at h <;> try simp_all
  all_goals try { split at h <;> try simp_all }

theorem ctorScheme_sem {id : CtorId} (h : ctorScheme T id = .ok scheme) :
    semCtorScheme T id = .ok scheme := by
  simp only [ctorScheme, semCtorScheme, bind, Except.bind] at *
  split at h <;> try simp_all
  split at h <;> try simp_all
  all_goals try { split at h <;> try simp_all }

private theorem foldlM_refines {f g : α → β → Except String α}
    (step : ∀ a x b, f a x = .ok b → g a x = .ok b)
    (xs : List β) (a b : α) (h : xs.foldlM f a = .ok b) :
    xs.foldlM g a = .ok b := by
  induction xs generalizing a with
  | nil => exact h
  | cons x xs ih =>
    simp only [List.foldlM_cons, bind, Except.bind] at h ⊢
    cases hf : f a x with
    | error e => simp [hf] at h
    | ok c =>
      rw [step a x c hf]
      exact ih c (by simpa [hf] using h)

theorem armLocals_sem (h : armLocals T vs L a arm = .ok inner) :
    semArmLocals T vs L a arm = .ok inner := by
  cases arm with
  | lit l body => exact h
  | ctor ctor binders body =>
    cases a <;> simp only [armLocals, semArmLocals] at h ⊢
    all_goals try { contradiction }
    simp only [bind, Except.bind] at h ⊢
    split at h <;> try simp_all
    split at h <;> try simp_all
    split at h <;> try simp_all
    split at h <;> try simp_all
    apply foldlM_refines (h := h)
    intro acc item result hstep
    rcases item with ⟨⟨localId, ty⟩, field⟩
    split at hstep <;> try simp_all
    split at hstep <;> try simp_all

/-- Relational rules for explicitly typed Core. Administrative checks do not invoke inference. -/
inductive HasType (T : TypeEnv) (G : GlobalEnv) : Locals → List Nat → CoreExpr → CoreType → Prop where
  | lit : HasType T G L vs (.lit l) l.ty
  | localVar {id : Nat} : lookup id L = some s → semInstantiate T vs s args = .ok ty →
      HasType T G L vs (.localVar id args) ty
  | globalVar {id : String} : lookup id G = some s → semInstantiate T vs s args = .ok ty →
      HasType T G L vs (.globalVar id args) ty
  | ctor {id : CtorId} : semCtorScheme T id = .ok s → semInstantiate T vs s args = .ok ty →
      HasType T G L vs (.ctor id args) ty
  | prim : primSignature op = some s → semInstantiate T vs s args = .ok ty →
      HasType T G L vs (.prim op args) ty
  | lam {id : Nat} : checkTy T vs a = .ok () → bindLocal L id ⟨[], a⟩ = .ok inner →
      HasType T G inner vs body b → HasType T G L vs (.lam id a body) (.fun a b)
  | app : HasType T G L vs f (.fun a b) → HasType T G L vs x a →
      HasType T G L vs (.app f x) b
  | letExpr {id : Nat} : extendVars vs params = .ok innerVars → checkTy T innerVars a = .ok () →
      HasType T G L innerVars rhs a → bindLocal L id ⟨params, a⟩ = .ok inner →
      HasType T G inner vs body b → checkTy T vs b = .ok () →
      valueRestricted params rhs = true →
      HasType T G L vs (.letExpr id params a rhs body) b
  | letRec : recLocals T vs L params bindings = .ok (innerVars, mono, poly) →
      (∀ binding ∈ bindings, HasType T G mono innerVars binding.rhs binding.ty) →
      HasType T G poly vs body b → checkTy T vs b = .ok () →
      HasType T G L vs (.letRec params bindings body) b
  | ifExpr : HasType T G L vs c (.prim .bool) → HasType T G L vs t a → HasType T G L vs e a →
      HasType T G L vs (.ifExpr c t e) a
  | caseExpr {default : Option CoreExpr} : checkTy T vs a = .ok () → checkTy T vs b = .ok () →
      HasType T G L vs scrutinee a → exhaustive T a arms default = .ok () →
      (∀ arm ∈ arms, semArmLocals T vs L a arm = .ok (semArmEnv T vs L a arm)) →
      (∀ arm ∈ arms, HasType T G (semArmEnv T vs L a arm) vs (armBody arm) b) →
      (∀ body, default = some body → HasType T G L vs body b) →
      HasType T G L vs (.caseExpr scrutinee a b arms default) b
  | vecLit : checkTy T vs a = .ok () → (∀ e ∈ elems, HasType T G L vs e a) →
      HasType T G L vs (.vecLit a elems) (.vec a)

theorem optionExcept_ok {o : Option α} {x : α} {message : String}
    (h : o.toExcept message = .ok x) : o = some x := by
  cases o <;> simp_all [Option.toExcept]

/-- Retain an equality witness while executing a fallible administrative operation. -/
def witnessed (action : Except String α) : Except String {x // action = .ok x} :=
  match action with
  | .ok x => .ok ⟨x, rfl⟩
  | .error message => .error message

def allCertified (xs : List α) (P : α → Prop)
    (f : (x : α) → Except String (PLift (P x))) : Except String (PLift (∀ x ∈ xs, P x)) :=
  match xs with
  | [] => pure ⟨by simp⟩
  | x :: xs => do
    let hx ← f x
    let hs ← allCertified xs P f
    pure ⟨by intro y hy; cases hy with | head => exact hx.down | tail _ hy => exact hs.down y hy⟩

/-- Successful inference carries a derivation; proof fields erase from executable code. -/
def inferCertified (fuel : Nat) (T : TypeEnv) (G : GlobalEnv) (L : Locals) (vs : List Nat)
    (e : CoreExpr) : Except String {ty // HasType T G L vs e ty} := do
  match fuel with
  | 0 => throw "Core nesting depth limit exceeded"
  | fuel + 1 =>
    match (dependent := true) e with
    | .lit l => pure ⟨l.ty, .lit⟩
    | .localVar id args =>
      let s ← witnessed ((lookup id L).toExcept "unbound Core local")
      let ty ← witnessed (instantiate T vs s.val args)
      pure ⟨ty.val, .localVar (by exact optionExcept_ok s.property) (instantiate_sem ty.property)⟩
    | .globalVar id args =>
      let s ← witnessed ((lookup id G).toExcept "unknown Core global")
      let ty ← witnessed (instantiate T vs s.val args)
      pure ⟨ty.val, .globalVar (by exact optionExcept_ok s.property) (instantiate_sem ty.property)⟩
    | .ctor id args =>
      let s ← witnessed (ctorScheme T id)
      let ty ← witnessed (instantiate T vs s.val args)
      pure ⟨ty.val, .ctor (ctorScheme_sem s.property) (instantiate_sem ty.property)⟩
    | .prim op args =>
      let s ← witnessed ((primSignature op).toExcept "unknown Core primitive")
      let ty ← witnessed (instantiate T vs s.val args)
      pure ⟨ty.val, .prim (by exact optionExcept_ok s.property) (instantiate_sem ty.property)⟩
    | .lam id a body =>
      let ha ← witnessed (checkTy T vs a)
      let inner ← witnessed (bindLocal L id ⟨[], a⟩)
      let b ← inferCertified fuel T G inner.val vs body
      require (typeDepth (.fun a b.val) ≤ 1024) "Core nesting depth limit exceeded"
      pure ⟨.fun a b.val, .lam (by simpa using ha.property) inner.property b.property⟩
    | .app f x =>
      let ft ← inferCertified fuel T G L vs f
      let xt ← inferCertified fuel T G L vs x
      match h : ft.val with
      | .fun a b =>
        let eq ← check (xt.val = a) "Core type mismatch"
        pure ⟨b, .app (h ▸ ft.property) (eq.down ▸ xt.property)⟩
      | _ => throw "Core application of non-function"
    | .letExpr id params a rhs body =>
      let vr ← check (valueRestricted params rhs = true) "polymorphic binding requires a non-expansive value"
      let iv ← witnessed (extendVars vs params)
      let ha ← witnessed (checkTy T iv.val a)
      let rt ← inferCertified fuel T G L iv.val rhs
      let eq ← check (rt.val = a) "Core type mismatch"
      let inner ← witnessed (bindLocal L id ⟨params, a⟩)
      let bt ← inferCertified fuel T G inner.val vs body
      let hb ← witnessed (checkTy T vs bt.val)
      pure ⟨bt.val, .letExpr iv.property (by simpa using ha.property) (eq.down ▸ rt.property)
        inner.property bt.property (by simpa using hb.property) vr.down⟩
    | .letRec params bindings body =>
      let env ← witnessed (recLocals T vs L params bindings)
      let hs ← allCertified bindings (fun binding => HasType T G env.val.2.1 env.val.1 binding.rhs binding.ty)
        (fun | .mk _ ty rhs => do
          let rt ← inferCertified fuel T G env.val.2.1 env.val.1 rhs
          let eq ← check (rt.val = ty) "Core type mismatch"
          pure ⟨eq.down ▸ rt.property⟩)
      let bt ← inferCertified fuel T G env.val.2.2 vs body
      let hb ← witnessed (checkTy T vs bt.val)
      pure ⟨bt.val, .letRec env.property hs.down bt.property (by simpa using hb.property)⟩
    | .ifExpr c t e =>
      let ct ← inferCertified fuel T G L vs c
      let hc ← check (ct.val = .prim .bool) "Core type mismatch"
      let tt ← inferCertified fuel T G L vs t
      let et ← inferCertified fuel T G L vs e
      let he ← check (et.val = tt.val) "Core type mismatch"
      pure ⟨tt.val, .ifExpr (hc.down ▸ ct.property) tt.property (he.down ▸ et.property)⟩
    | .caseExpr scrutinee a b arms default =>
      let ha ← witnessed (checkTy T vs a)
      let hb ← witnessed (checkTy T vs b)
      let st ← inferCertified fuel T G L vs scrutinee
      let eq ← check (st.val = a) "Core type mismatch"
      let hs ← allCertified arms (fun arm => semArmLocals T vs L a arm = .ok (semArmEnv T vs L a arm) ∧
        HasType T G (semArmEnv T vs L a arm) vs (armBody arm) b) (fun arm => do
          let inner ← witnessed (armLocals T vs L a arm)
          let bt ← inferCertified fuel T G inner.val vs (armBody arm)
          let eq ← check (bt.val = b) "Core type mismatch"
          have hi : semArmEnv T vs L a arm = inner.val := by simp [semArmEnv, armLocals_sem inner.property]
          pure ⟨⟨by simpa [hi] using armLocals_sem inner.property, by rw [hi]; exact eq.down ▸ bt.property⟩⟩)
      let hd : PLift (∀ body, default = some body → HasType T G L vs body b) ←
        (match default with
        | none => pure ⟨by simp⟩
        | some body => do
          let bt ← inferCertified fuel T G L vs body
          let eq ← check (bt.val = b) "Core type mismatch"
          pure ⟨by intro e he; cases Option.some.inj he; exact eq.down ▸ bt.property⟩)
      let he ← witnessed (exhaustive T a arms default)
      pure ⟨b, .caseExpr (by simpa using ha.property) (by simpa using hb.property)
        (eq.down ▸ st.property) (by simpa using he.property) (fun arm h => (hs.down arm h).1)
        (fun arm h => (hs.down arm h).2) hd.down⟩
    | .vecLit a elems =>
      let ha ← witnessed (checkTy T vs a)
      let hs ← allCertified elems (fun e => HasType T G L vs e a) (fun e => do
        let et ← inferCertified fuel T G L vs e
        let eq ← check (et.val = a) "Core type mismatch"
        pure ⟨eq.down ▸ et.property⟩)
      require (typeDepth (.vec a) ≤ 1024) "Core nesting depth limit exceeded"
      pure ⟨.vec a, .vecLit (by simpa using ha.property) hs.down⟩

def inferExpr (T : TypeEnv) (G : GlobalEnv) (L : Locals) (vs : List Nat)
    (e : CoreExpr) : Except String CoreType :=
  (inferCertified 1024 T G L vs e).map Subtype.val

theorem verifyExpr_sound (h : inferExpr T G L vs e = .ok ty) : HasType T G L vs e ty := by
  unfold inferExpr at h
  cases hc : inferCertified 1024 T G L vs e with
  | error message => simp [hc, Except.map] at h
  | ok result =>
    simp [hc, Except.map] at h
    exact h ▸ result.property

end GneissCore
