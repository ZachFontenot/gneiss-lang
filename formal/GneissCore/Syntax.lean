import Std

namespace GneissCore

abbrev TypeId := UInt64
abbrev DefId := String
abbrev LocalId := Nat
abbrev TyVarId := Nat

def MAX_CORE_DEPTH : Nat := 1024
def OPTION : TypeId := 1
def RESULT : TypeId := 2
def PAIR : TypeId := 3
def TASK_ERROR : TypeId := 4

inductive PrimType where
  | int | bool | unit | char | string | bytes | scope
  deriving DecidableEq, BEq, Repr, Inhabited

inductive CoreType where
  | prim (ty : PrimType)
  | var (id : TyVarId)
  | «fun» (input output : CoreType)
  | vec (element : CoreType)
  | intMap (element : CoreType)
  | strMap (element : CoreType)
  | chan (element : CoreType)
  | task (result : CoreType)
  | selectArm (result : CoreType)
  | adt (id : TypeId) (args : List CoreType)
  deriving Repr, Inhabited

mutual
private def coreTypeDecEq (a b : CoreType) : Decidable (a = b) :=
  if h : a.ctorIdx = b.ctorIdx then
    match a, b, h with
    | .prim x, .prim y, _ => decidable_of_iff (x = y) (by simp)
    | .var x, .var y, _ => decidable_of_iff (x = y) (by simp)
    | .fun x y, .fun x' y', _ => by
      letI := coreTypeDecEq x x'
      letI := coreTypeDecEq y y'
      exact decidable_of_iff (x = x' ∧ y = y') (by simp)
    | .vec x, .vec y, _ | .intMap x, .intMap y, _ | .strMap x, .strMap y, _
    | .chan x, .chan y, _ | .task x, .task y, _ | .selectArm x, .selectArm y, _ => by
      letI := coreTypeDecEq x y
      exact decidable_of_iff (x = y) (by simp)
    | .adt id args, .adt id' args', _ => by
      letI := coreTypesDecEq args args'
      exact decidable_of_iff (id = id' ∧ args = args') (by simp)
  else isFalse (fun equal => h (congrArg CoreType.ctorIdx equal))
termination_by sizeOf a + sizeOf b
private def coreTypesDecEq : (a b : List CoreType) → Decidable (a = b)
  | [], [] => isTrue rfl
  | a :: as, b :: bs =>
    letI := coreTypeDecEq a b
    letI := coreTypesDecEq as bs
    decidable_of_iff (a = b ∧ as = bs) (by simp)
  | [], _ :: _ | _ :: _, [] => isFalse (by intro h; cases h)
termination_by a b => sizeOf a + sizeOf b
end

instance : DecidableEq CoreType := coreTypeDecEq

/-- The recursive decision procedure exposes equality laws to semantic proofs;
    nested-inductive derived Boolean equality is opaque to the kernel. -/
instance : BEq CoreType := ⟨fun a b => decide (a = b)⟩
instance : ReflBEq CoreType where
  rfl := by intro a; exact decide_eq_true rfl
instance : LawfulBEq CoreType where
  eq_of_beq := by intro a b h; exact of_decide_eq_true h


structure TypeScheme where
  vars : List TyVarId
  body : CoreType
  deriving DecidableEq, BEq, Repr, Inhabited

def TypeScheme.mono (body : CoreType) : TypeScheme := ⟨[], body⟩

inductive Literal where
  | int (value : Int)
  | bool (value : Bool)
  | unit
  | char (value : Char)
  | string (value : String)
  deriving DecidableEq, BEq, Repr, Inhabited

def Literal.ty : Literal → CoreType
  | .int _ => .prim .int
  | .bool _ => .prim .bool
  | .unit => .prim .unit
  | .char _ => .prim .char
  | .string _ => .prim .string

structure CtorId where
  ty : TypeId
  tag : Nat
  deriving DecidableEq, BEq, Repr, Inhabited

deriving instance ReflBEq, LawfulBEq for CtorId
deriving instance ReflBEq, LawfulBEq for Literal

structure CoreCtorDecl where
  id : CtorId
  name : String
  fields : List CoreType
  deriving BEq, Repr

structure CoreTypeDecl where
  id : TypeId
  name : String
  params : List TyVarId
  ctors : List CoreCtorDecl
  deriving BEq, Repr

inductive DepRef where
  | defRef (id : DefId) (expectedScheme : TypeScheme)
  | typeRef (id : TypeId)
  deriving BEq, Repr

mutual
inductive CoreExpr where
  | lit (val : Literal)
  | localVar (id : LocalId) (tyArgs : List CoreType)
  | globalVar (id : DefId) (tyArgs : List CoreType)
  | ctor (id : CtorId) (tyArgs : List CoreType)
  | prim (op : String) (tyArgs : List CoreType)
  | lam (param : LocalId) (paramTy : CoreType) (body : CoreExpr)
  | app (func arg : CoreExpr)
  | letExpr (id : LocalId) (tyParams : List TyVarId) (valTy : CoreType)
      (rhs body : CoreExpr)
  | letRec (tyParams : List TyVarId) (bindings : List CoreRecBinding) (body : CoreExpr)
  | ifExpr (cond thenBr elseBr : CoreExpr)
  | caseExpr (scrutinee : CoreExpr) (scrutineeTy resultTy : CoreType)
      (arms : List CoreCaseArm) (default : Option CoreExpr)
  | vecLit (elemTy : CoreType) (elems : List CoreExpr)
  deriving Repr, Inhabited
inductive CoreRecBinding where
  | mk (id : LocalId) (ty : CoreType) (rhs : CoreExpr)
  deriving Repr, Inhabited
inductive CoreCaseArm where
  | ctor (ctor : CtorId) (binders : List (LocalId × CoreType)) (body : CoreExpr)
  | lit (lit : Literal) (body : CoreExpr)
  deriving Repr, Inhabited
end

def CoreRecBinding.id : CoreRecBinding → LocalId | .mk id _ _ => id
def CoreRecBinding.ty : CoreRecBinding → CoreType | .mk _ ty _ => ty
def CoreRecBinding.rhs : CoreRecBinding → CoreExpr | .mk _ _ rhs => rhs

structure CoreDef where
  id : DefId
  scheme : TypeScheme
  body : CoreExpr
  deps : List DepRef
  deriving Repr

structure CoreProgram where
  types : List CoreTypeDecl := []
  defs : List CoreDef := []
  deriving Repr

mutual
/-- Constructor-application spine: applying a constructor to non-expansive arguments
    never invokes user functions or allocating primitives. -/
def isCtorAppSpine : CoreExpr → Bool
  | .ctor _ _ => true
  | .app func arg => isNonExpansive arg && isCtorAppSpine func
  | _ => false

/-- Wright's syntactic value restriction: expressions guaranteed not to invoke
    user functions or effectful/allocating primitives when evaluated. -/
def isNonExpansive : CoreExpr → Bool
  | .lit _ | .localVar _ _ | .globalVar _ _ | .ctor _ _ | .prim _ _ | .lam _ _ _ => true
  | .vecLit _ elems => isNonExpansiveList elems
  | .app func arg => isNonExpansive arg && isCtorAppSpine func
  | .letExpr _ _ _ rhs body => isNonExpansive rhs && isNonExpansive body
  | .letRec _ _ body => isNonExpansive body
  | .ifExpr cond thenBr elseBr =>
      isNonExpansive cond && isNonExpansive thenBr && isNonExpansive elseBr
  | .caseExpr scrutinee _ _ arms default =>
      isNonExpansive scrutinee && isNonExpansiveArms arms &&
      match default with | none => true | some body => isNonExpansive body

def isNonExpansiveList : List CoreExpr → Bool
  | [] => true
  | e :: es => isNonExpansive e && isNonExpansiveList es

def isNonExpansiveArms : List CoreCaseArm → Bool
  | [] => true
  | .ctor _ _ body :: rest => isNonExpansive body && isNonExpansiveArms rest
  | .lit _ body :: rest => isNonExpansive body && isNonExpansiveArms rest
end

def valueRestricted (params : List TyVarId) (rhs : CoreExpr) : Bool :=
  params.isEmpty || isNonExpansive rhs

/-- Simultaneous substitution; replacement types are not substituted again. -/
def substTy (σ : Nat → CoreType) : CoreType → CoreType
  | .prim p => .prim p
  | .var v => σ v
  | .fun a b => .fun (substTy σ a) (substTy σ b)
  | .vec a => .vec (substTy σ a)
  | .intMap a => .intMap (substTy σ a)
  | .strMap a => .strMap (substTy σ a)
  | .chan a => .chan (substTy σ a)
  | .task a => .task (substTy σ a)
  | .selectArm a => .selectArm (substTy σ a)
  | .adt id args => .adt id (args.map (substTy σ))

def substOfList (bindings : List (Nat × CoreType)) (v : Nat) : CoreType :=
  match bindings.lookup v with
  | some t => t
  | none => .var v

/-- All free variables of a type belong to the supplied scope. -/
def TyClosedIn (vs : List Nat) : CoreType → Prop
  | .prim _ => True
  | .var v => v ∈ vs
  | .fun a b => TyClosedIn vs a ∧ TyClosedIn vs b
  | .vec a | .intMap a | .strMap a | .chan a | .task a | .selectArm a => TyClosedIn vs a
  | .adt _ args => ∀ t ∈ args, TyClosedIn vs t

@[simp] theorem substTy_var (σ : Nat → CoreType) (v : Nat) :
    substTy σ (.var v) = σ v := by simp [substTy]

@[simp] theorem substTy_prim (σ : Nat → CoreType) (p : PrimType) :
    substTy σ (.prim p) = .prim p := by simp [substTy]

@[simp] theorem substTy_id (t : CoreType) : substTy CoreType.var t = t := by
  cases t with
  | prim p => simp
  | var v => simp
  | «fun» a b => simp [substTy, substTy_id a, substTy_id b]
  | vec a | intMap a | strMap a | chan a | task a | selectArm a => simp [substTy, substTy_id a]
  | adt id args =>
    simp only [substTy, CoreType.adt.injEq, true_and]
    have h : args.map (substTy CoreType.var) = args.map (fun a => a) :=
      List.map_congr_left (by intro a ha; exact substTy_id a)
    simpa using h
termination_by sizeOf t

/-- A substitution preserves closedness when it maps each scoped variable into
    a type closed in the destination scope. -/
theorem substTy_closed (σ : Nat → CoreType) (src dst : List Nat)
    (hσ : ∀ v ∈ src, TyClosedIn dst (σ v)) (t : CoreType)
    (ht : TyClosedIn src t) : TyClosedIn dst (substTy σ t) := by
  cases t with
  | prim p => simp [TyClosedIn]
  | var v => simpa [substTy] using hσ v (by simpa [TyClosedIn] using ht)
  | «fun» a b =>
    simp only [TyClosedIn] at ht
    simp only [substTy, TyClosedIn]
    exact ⟨substTy_closed σ src dst hσ a ht.1, substTy_closed σ src dst hσ b ht.2⟩
  | vec a | intMap a | strMap a | chan a | task a | selectArm a =>
    simp only [substTy, TyClosedIn]
    exact substTy_closed σ src dst hσ a (by simpa [TyClosedIn] using ht)
  | adt id args =>
    simp only [TyClosedIn] at ht
    simp only [substTy, TyClosedIn]
    intro t h
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp h
    exact substTy_closed σ src dst hσ a (by exact ht a ha)
termination_by sizeOf t

/-- Right-associated unary arrows, with an explicit result. -/
def arrows (inputs : List CoreType) (result : CoreType) : CoreType :=
  inputs.foldr CoreType.fun result

private def signature (vars : Nat) (inputs : List CoreType) (result : CoreType) :
    Option TypeScheme := some ⟨List.range vars, arrows inputs result⟩

/-- Core primitive ABI, including the Phase B concurrency operations. -/
def primSignature (op : String) : Option TypeScheme :=
  let i := CoreType.prim .int
  let b := CoreType.prim .bool
  let c := CoreType.prim .char
  let s := CoreType.prim .string
  let bytes := CoreType.prim .bytes
  let u := CoreType.prim .unit
  let a := CoreType.var 0
  let z := CoreType.var 1
  let v := CoreType.vec a
  let opt := fun t => CoreType.adt OPTION [t]
  let res := fun t => CoreType.adt RESULT [s, t]
  let im := CoreType.intMap a
  let sm := CoreType.strMap a
  let scope := CoreType.prim .scope
  let taskResult := CoreType.adt RESULT [.adt TASK_ERROR [], a]
  match op with
  | "+" | "-" | "*" | "/" | "mod" | "bit-and" | "bit-or" | "bit-xor"
      | "bit-shl" | "bit-shr" | "bit-ushr" => signature 0 [i, i] i
  | "neg" | "bit-not" => signature 0 [i] i
  | "int=" | "int<" | "int<=" | "int>" | "int>=" => signature 0 [i, i] b
  | "int->str" => signature 0 [i] s
  | "str->int" => signature 0 [s] (opt i)
  | "not" => signature 0 [b] b
  | "bool=" => signature 0 [b, b] b
  | "char=" | "char<" => signature 0 [c, c] b
  | "char->int" => signature 0 [c] i
  | "int->char" => signature 0 [i] (opt c)
  | "str=" | "str<" => signature 0 [s, s] b
  | "str-concat" => signature 0 [s, s] s
  | "str-byte-len" => signature 0 [s] i
  | "str-byte-at" => signature 0 [i, s] i
  | "str-slice-bytes" => signature 0 [i, i, s] s
  | "str->chars" => signature 0 [s] (.vec c)
  | "chars->str" => signature 0 [.vec c] s
  | "vec-len" => signature 1 [v] i
  | "vec-get" => signature 1 [i, v] a
  | "vec-get-opt" => signature 1 [i, v] (opt a)
  | "vec-push" => signature 1 [a, v] v
  | "vec-concat" => signature 1 [v, v] v
  | "vec-slice" => signature 1 [i, i, v] v
  | "vec-map" => signature 2 [.fun a z, v] (.vec z)
  | "vec-fold" => signature 2 [.fun z (.fun a z), z, v] z
  | "vec-from-fn" => signature 1 [i, .fun i a] v
  | "int-map-empty" => signature 1 [] im
  | "int-map-len" => signature 1 [im] i
  | "int-map-get" => signature 1 [i, im] (opt a)
  | "int-map-insert" => signature 1 [i, a, im] im
  | "int-map-remove" => signature 1 [i, im] im
  | "int-map-entries" => signature 1 [im] (.vec (.adt PAIR [i, a]))
  | "str-map-empty" => signature 1 [] sm
  | "str-map-len" => signature 1 [sm] i
  | "str-map-get" => signature 1 [s, sm] (opt a)
  | "str-map-insert" => signature 1 [s, a, sm] sm
  | "str-map-remove" => signature 1 [s, sm] sm
  | "str-map-entries" => signature 1 [sm] (.vec (.adt PAIR [s, a]))
  | "panic" => signature 1 [s] a
  | "io-read-file" => signature 0 [s] (res s)
  | "io-write-file" => signature 0 [s, s] (res u)
  | "io-is-file?" => signature 0 [s] b
  | "io-print" | "io-println" | "io-eprintln" => signature 0 [s] u
  | "io-read-line" => signature 0 [u] (opt s)
  | "bytes-singleton" => signature 0 [i] bytes
  | "bytes-from-str" => signature 0 [s] bytes
  | "bytes-to-str" => signature 0 [bytes] (res s)
  | "bytes-len" => signature 0 [bytes] i
  | "bytes-get" => signature 0 [i, bytes] i
  | "bytes-slice" => signature 0 [i, i, bytes] bytes
  | "bytes-concat" => signature 0 [bytes, bytes] bytes
  | "bytes-concat-many" => signature 0 [.vec bytes] bytes
  | "bytes-eq" => signature 0 [bytes, bytes] b
  | "bytes-index-of-byte" => signature 0 [i, i, bytes] (opt i)
  | "bytes-index-of" => signature 0 [bytes, i, bytes] (opt i)
  | "bytes-compact" => signature 0 [bytes] bytes
  | "str-index-of-byte" => signature 0 [i, i, s] (opt i)
  | "io-read-bytes" => signature 0 [s] (res bytes)
  | "io-write-bytes" => signature 0 [s, bytes] (res u)
  | "task-spawn" => signature 1 [.fun u a] (.task a)
  | "task-await" => signature 1 [.task a] taskResult
  | "task-cancel" => signature 1 [.task a] u
  | "task-done" => signature 1 [.task a] (.chan taskResult)
  | "with-scope" => signature 1 [.fun scope a] taskResult
  | "scope-spawn" => signature 1 [scope, .fun u a] (.task a)
  | "sleep" => signature 0 [i] u
  | "chan-new" => signature 1 [i] (.chan a)
  | "chan-send" => signature 1 [a, .chan a] b
  | "chan-recv" => signature 1 [.chan a] (opt a)
  | "chan-try-send" => signature 1 [a, .chan a] (opt b)
  | "chan-try-recv" => signature 1 [.chan a] (opt (opt a))
  | "chan-close" => signature 1 [.chan a] u
  | "select-recv" => signature 2 [.fun (opt a) z, .chan a] (.selectArm z)
  | "select-send" => signature 2 [a, .fun b z, .chan a] (.selectArm z)
  | "select-after" => signature 1 [i, .fun u a] (.selectArm a)
  | "select" => signature 1 [.vec (.selectArm a)] a
  | "try-select" => signature 1 [.vec (.selectArm a)] (opt a)
  | _ => none

def preludeTypes : List CoreTypeDecl :=
  [⟨OPTION, "Option", [0],
     [⟨⟨OPTION, 0⟩, "None", []⟩, ⟨⟨OPTION, 1⟩, "Some", [.var 0]⟩]⟩,
   ⟨RESULT, "Result", [0, 1],
     [⟨⟨RESULT, 0⟩, "Err", [.var 0]⟩, ⟨⟨RESULT, 1⟩, "Ok", [.var 1]⟩]⟩,
   ⟨PAIR, "Pair", [0, 1], [⟨⟨PAIR, 0⟩, "Pair", [.var 0, .var 1]⟩]⟩,
   ⟨TASK_ERROR, "TaskError", [],
     [⟨⟨TASK_ERROR, 0⟩, "TaskTrapped", [.prim .string]⟩,
      ⟨⟨TASK_ERROR, 1⟩, "TaskCancelled", []⟩]⟩]

end GneissCore
