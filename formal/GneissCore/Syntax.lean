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
def FIBER_ERROR : TypeId := 4
def CHAN_ERROR : TypeId := 5
def SELECT_CASE : TypeId := 6
def SELECT_RESULT : TypeId := 7
def ENV : TypeId := 8

inductive PrimType where
  | int | bool | unit | char | string | bytes
  | switch | source | sink | clock | fs | net
  deriving DecidableEq, BEq, Repr, Inhabited

inductive CoreType where
  | prim (ty : PrimType)
  | var (id : TyVarId)
  | «fun» (input output : CoreType)
  | vec (element : CoreType)
  | intMap (element : CoreType)
  | fiber (element : CoreType)
  | chan (element : CoreType)
  | strMap (element : CoreType)
  | adt (id : TypeId) (args : List CoreType)
  deriving Repr, Inhabited

mutual
private def coreTypeDecEq : (a b : CoreType) → Decidable (a = b)
  | .prim a, .prim b => decidable_of_iff (a = b) (by simp)
  | .var a, .var b => decidable_of_iff (a = b) (by simp)
  | .fun a b, .fun c d => by
    letI := coreTypeDecEq a c
    letI := coreTypeDecEq b d
    exact decidable_of_iff (a = c ∧ b = d) (by simp)
  | .vec a, .vec b => by
    letI := coreTypeDecEq a b
    exact decidable_of_iff (a = b) (by simp)
  | .intMap a, .intMap b => by
    letI := coreTypeDecEq a b
    exact decidable_of_iff (a = b) (by simp)
  | .fiber a, .fiber b => by
    letI := coreTypeDecEq a b
    exact decidable_of_iff (a = b) (by simp)
  | .chan a, .chan b => by
    letI := coreTypeDecEq a b
    exact decidable_of_iff (a = b) (by simp)
  | .strMap a, .strMap b => by
    letI := coreTypeDecEq a b
    exact decidable_of_iff (a = b) (by simp)
  | .adt id args, .adt id' args' => by
    letI := coreTypesDecEq args args'
    exact decidable_of_iff (id = id' ∧ args = args') (by simp)
  | .prim _, .var _
  | .prim _, .fun _ _
  | .prim _, .vec _
  | .prim _, .intMap _
  | .prim _, .strMap _
  | .prim _, .fiber _
  | .prim _, .chan _
  | .prim _, .adt _ _
  | .var _, .prim _
  | .var _, .fun _ _
  | .var _, .vec _
  | .var _, .intMap _
  | .var _, .strMap _
  | .var _, .fiber _
  | .var _, .chan _
  | .var _, .adt _ _
  | .fun _ _, .prim _
  | .fun _ _, .var _
  | .fun _ _, .vec _
  | .fun _ _, .intMap _
  | .fun _ _, .strMap _
  | .fun _ _, .fiber _
  | .fun _ _, .chan _
  | .fun _ _, .adt _ _
  | .vec _, .prim _
  | .vec _, .var _
  | .vec _, .fun _ _
  | .vec _, .intMap _
  | .vec _, .strMap _
  | .vec _, .fiber _
  | .vec _, .chan _
  | .vec _, .adt _ _
  | .intMap _, .prim _
  | .intMap _, .var _
  | .intMap _, .fun _ _
  | .intMap _, .vec _
  | .intMap _, .strMap _
  | .intMap _, .fiber _
  | .intMap _, .chan _
  | .intMap _, .adt _ _
  | .strMap _, .prim _
  | .strMap _, .var _
  | .strMap _, .fun _ _
  | .strMap _, .vec _
  | .strMap _, .intMap _
  | .strMap _, .fiber _
  | .strMap _, .chan _
  | .strMap _, .adt _ _
  | .fiber _, .prim _
  | .fiber _, .var _
  | .fiber _, .fun _ _
  | .fiber _, .vec _
  | .fiber _, .intMap _
  | .fiber _, .strMap _
  | .fiber _, .chan _
  | .fiber _, .adt _ _
  | .chan _, .prim _
  | .chan _, .var _
  | .chan _, .fun _ _
  | .chan _, .vec _
  | .chan _, .intMap _
  | .chan _, .strMap _
  | .chan _, .fiber _
  | .chan _, .adt _ _
  | .adt _ _, .prim _
  | .adt _ _, .var _
  | .adt _ _, .fun _ _
  | .adt _ _, .vec _
  | .adt _ _, .intMap _
  | .adt _ _, .strMap _
  | .adt _ _, .fiber _
  | .adt _ _, .chan _ => isFalse (by intro h; cases h)
termination_by a b => sizeOf a + sizeOf b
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
  | .fiber a => .fiber (substTy σ a)
  | .chan a => .chan (substTy σ a)
  | .strMap a => .strMap (substTy σ a)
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
  | .vec a | .intMap a | .fiber a | .chan a | .strMap a => TyClosedIn vs a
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
  | vec a => simp [substTy, substTy_id a]
  | intMap a => simp [substTy, substTy_id a]
  | fiber a | chan a | strMap a => simp [substTy, substTy_id a]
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
  | vec a =>
    simp only [substTy, TyClosedIn]
    exact substTy_closed σ src dst hσ a (by simpa [TyClosedIn] using ht)
  | intMap a =>
    simp only [substTy, TyClosedIn]
    exact substTy_closed σ src dst hσ a (by simpa [TyClosedIn] using ht)
  | fiber a | chan a | strMap a =>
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

/-- Primitive ABI, matching src/vm/prims.rs including Phase 1 map sizes and bits. -/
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
  | "vec-concat-all" => signature 1 [.vec v] v
  | "vec-slice" => signature 1 [i, i, v] v
  | "vec-map" => signature 2 [.fun a z, v] (.vec z)
  | "vec-filter" => signature 1 [.fun a b, v] v
  | "vec-filter-map" => signature 2 [.fun a (opt z), v] (.vec z)
  | "vec-any?" | "vec-all?" => signature 1 [.fun a b, v] b
  | "vec-find" => signature 1 [.fun a b, v] (opt a)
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
  | "with-switch" => signature 1 [(.fun (.prim .switch) (.var 0))] (.adt RESULT [(.adt FIBER_ERROR []), (.var 0)])
  | "switch-on-release" => signature 0 [(.prim .switch), (.fun (.prim .unit) (.prim .unit))] (.prim .unit)
  | "fiber-fork" => signature 1 [(.prim .switch), (.fun (.prim .unit) (.var 0))] (.fiber (.var 0))
  | "fiber-fork-daemon" => signature 1 [(.prim .switch), (.fun (.prim .unit) (.var 0))] (.fiber (.var 0))
  | "fiber-await" => signature 1 [(.fiber (.var 0))] (.adt RESULT [(.adt FIBER_ERROR []), (.var 0)])
  | "fiber-cancel" => signature 1 [(.fiber (.var 0))] (.prim .unit)
  | "fiber-yield" => signature 0 [(.prim .unit)] (.prim .unit)
  | "chan-make" => signature 1 [(.prim .int)] (.chan (.var 0))
  | "chan-send" => signature 1 [(.chan (.var 0)), (.var 0)] (.adt RESULT [(.adt CHAN_ERROR []), (.prim .unit)])
  | "chan-recv" => signature 1 [(.chan (.var 0))] (.adt RESULT [(.adt CHAN_ERROR []), (.var 0)])
  | "chan-try-send" => signature 1 [(.chan (.var 0)), (.var 0)] (.adt OPTION [(.adt RESULT [(.adt CHAN_ERROR []), (.prim .unit)])])
  | "chan-try-recv" => signature 1 [(.chan (.var 0))] (.adt OPTION [(.adt RESULT [(.adt CHAN_ERROR []), (.var 0)])])
  | "chan-close" => signature 1 [(.chan (.var 0))] (.prim .unit)
  | "select" => signature 1 [(.vec (.adt SELECT_CASE [(.var 0)]))] (.adt SELECT_RESULT [(.var 0)])
  | "flow-read" => signature 0 [(.prim .source), (.prim .int)] (.adt RESULT [(.prim .string), (.prim .bytes)])
  | "flow-read-until" => signature 0 [(.prim .source), (.prim .bytes), (.prim .int)] (.adt RESULT [(.prim .string), (.prim .bytes)])
  | "flow-write" => signature 0 [(.prim .sink), (.prim .bytes)] (.adt RESULT [(.prim .string), (.prim .unit)])
  | "flow-close" => signature 0 [(.prim .sink)] (.adt RESULT [(.prim .string), (.prim .unit)])
  | "flow-close-source" => signature 0 [(.prim .source)] (.adt RESULT [(.prim .string), (.prim .unit)])
  | "clock-now-ms" => signature 0 [(.prim .clock)] (.prim .int)
  | "clock-sleep-ms" => signature 0 [(.prim .clock), (.prim .int)] (.prim .unit)
  | "with-env" => signature 1 [(.fun (.adt ENV []) (.var 0))] (.var 0)
  | "mock-clock" => signature 0 [(.prim .int)] (.prim .clock)
  | "mock-source" => signature 0 [(.prim .bytes)] (.prim .source)
  | "mock-sink" => signature 0 [(.prim .unit)] (.prim .sink)
  | "mock-contents" => signature 0 [(.prim .sink)] (.prim .bytes)
  | "mock-env" => signature 0 [(.prim .clock), (.prim .source), (.prim .sink)] (.adt ENV [])
  | "fs-subdir" => signature 0 [.prim .fs, s] (.adt RESULT [s, .prim .fs])
  | "fs-read" => signature 0 [.prim .fs, s, i] (.adt RESULT [s, .prim .bytes])
  | "fs-write" => signature 0 [.prim .fs, s, .prim .bytes] (.adt RESULT [s, .prim .unit])
  | "net-connect" => signature 0 [.prim .net, s, i] (.adt RESULT [s, .adt PAIR [.prim .source, .prim .sink]])
  | "net-listen" => signature 0 [.prim .net, s] (.adt RESULT [s, .prim .net])
  | "net-local-addr" => signature 0 [.prim .net] (.adt RESULT [s, s])
  | "net-accept" => signature 0 [.prim .net, i] (.adt RESULT [s, .adt PAIR [.prim .source, .prim .sink]])
  | "net-close" => signature 0 [.prim .net] (.adt RESULT [s, .prim .unit])
  | _ => none

def preludeTypes : List CoreTypeDecl :=
  [⟨OPTION, "Option", [0],
     [⟨⟨OPTION, 0⟩, "None", []⟩, ⟨⟨OPTION, 1⟩, "Some", [.var 0]⟩]⟩,
   ⟨RESULT, "Result", [0, 1],
     [⟨⟨RESULT, 0⟩, "Err", [.var 0]⟩, ⟨⟨RESULT, 1⟩, "Ok", [.var 1]⟩]⟩,
   ⟨PAIR, "Pair", [0, 1], [⟨⟨PAIR, 0⟩, "Pair", [.var 0, .var 1]⟩]⟩,
   ⟨FIBER_ERROR, "FiberError", [], [⟨⟨FIBER_ERROR, 0⟩, "Trapped", [(.prim .string)]⟩, ⟨⟨FIBER_ERROR, 1⟩, "Cancelled", []⟩]⟩,
   ⟨CHAN_ERROR, "ChanError", [], [⟨⟨CHAN_ERROR, 0⟩, "ChanClosed", []⟩]⟩,
   ⟨SELECT_CASE, "SelectCase", [0], [⟨⟨SELECT_CASE, 0⟩, "Send", [(.chan (.var 0)), (.var 0)]⟩, ⟨⟨SELECT_CASE, 1⟩, "Recv", [(.chan (.var 0))]⟩]⟩,
   ⟨SELECT_RESULT, "SelectResult", [0], [⟨⟨SELECT_RESULT, 0⟩, "Sent", [(.prim .int), (.adt RESULT [(.adt CHAN_ERROR []), (.prim .unit)])]⟩, ⟨⟨SELECT_RESULT, 1⟩, "Received", [(.prim .int), (.adt RESULT [(.adt CHAN_ERROR []), (.var 0)])]⟩]⟩,
   ⟨ENV, "Env", [], [⟨⟨ENV, 0⟩, "Env", [(.prim .clock), (.prim .fs), (.prim .net), (.prim .source), (.prim .sink)]⟩]⟩]

end GneissCore
