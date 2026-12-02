import GneissCore.Verify

namespace GneissCore

/-- Immutable code published together with its externally visible type scheme. -/
structure GenEntry where
  body : CoreExpr
  scheme : TypeScheme

abbrev GenTable := List (DefId × GenEntry)

def GenTable.schemes (generation : GenTable) : GlobalEnv :=
  generation.map (fun (id, entry) => (id, entry.scheme))

/-- Code entries are independently typed in the published generation. This does
    not assert progress or preservation of machine execution. -/
def WellTypedGeneration (T : TypeEnv) (generation : GenTable) : Prop :=
  ∀ id entry, lookup id generation = some entry →
    HasType T generation.schemes [] entry.scheme.vars entry.body entry.scheme.body

/-- A global handle contains no revision body. A closure owns its body and captured
    values. Applied constructor/primitive arguments are retained values too.
    This tree representation does not yet represent cyclic recursive heaps. -/
inductive RuntimeValue where
  | lit (literal : Literal)
  | globalVal (id : DefId) (tyArgs : List CoreType)
  | closure (param : LocalId) (paramTy : CoreType) (body : CoreExpr)
      (captures : List (LocalId × RuntimeValue))
  | ctor (id : CtorId) (tyArgs : List CoreType) (args : List RuntimeValue)
  | prim (op : String) (tyArgs : List CoreType) (args : List RuntimeValue)
  | adt (id : CtorId) (tyArgs : List CoreType) (fields : List RuntimeValue)
  | vec (values : List RuntimeValue)
  | intMap (entries : List (Int × RuntimeValue))
  | strMap (entries : List (String × RuntimeValue))
  deriving Repr

/-- Value typing for finite retained trees with closed closure annotations.
    Captured schemes require every explicit instantiation to be supported. A
    separate erasure/instantiation relation is still needed to represent all
    genuinely polymorphic VM closures with this syntax. Closure code is pinned,
    but any global handles in it are not. -/
inductive HasTypeVal (T : TypeEnv) (G : GlobalEnv) : RuntimeValue → CoreType → Prop where
  | lit : HasTypeVal T G (.lit l) l.ty
  | globalVal {id : DefId} : lookup id G = some scheme →
      instantiate T [] scheme args = .ok (.fun a b) →
      HasTypeVal T G (.globalVal id args) (.fun a b)
  | closure {id : LocalId} : HasType T G locals [] (.lam id a body) (.fun a b) →
      (∀ entry ∈ captures, ∃ scheme, lookup entry.1 locals = some scheme) →
      (∀ entry ∈ captures, ∀ scheme, lookup entry.1 locals = some scheme →
        ∀ args ty, instantiate T [] scheme args = .ok ty →
          HasTypeVal T G entry.2 ty) →
      (∀ id scheme, lookup id locals = some scheme → ∃ value, lookup id captures = some value) →
      HasTypeVal T G (.closure id a body captures) (.fun a b)
  | ctor {id : CtorId} : ctorScheme T id = .ok scheme →
      instantiate T [] scheme args = .ok (arrows inputTypes (.fun a b)) →
      values.length = inputTypes.length →
      (∀ pair ∈ values.zip inputTypes, HasTypeVal T G pair.1 pair.2) →
      HasTypeVal T G (.ctor id args values) (.fun a b)
  | prim : primSignature op = some scheme →
      instantiate T [] scheme args = .ok (arrows inputTypes (.fun a b)) →
      values.length = inputTypes.length →
      (∀ pair ∈ values.zip inputTypes, HasTypeVal T G pair.1 pair.2) →
      HasTypeVal T G (.prim op args values) (.fun a b)
  | adt {id : CtorId} : ctorScheme T id = .ok scheme →
      instantiate T [] scheme args = .ok (arrows inputTypes (.adt id.ty args)) →
      values.length = inputTypes.length →
      (∀ pair ∈ values.zip inputTypes, HasTypeVal T G pair.1 pair.2) →
      HasTypeVal T G (.adt id args values) (.adt id.ty args)
  | vec : (∀ value ∈ values, HasTypeVal T G value a) →
      HasTypeVal T G (.vec values) (.vec a)
  | intMap : (∀ entry ∈ entries, HasTypeVal T G entry.2 a) →
      HasTypeVal T G (.intMap entries) (.intMap a)
  | strMap : (∀ entry ∈ entries, HasTypeVal T G entry.2 a) →
      HasTypeVal T G (.strMap entries) (.strMap a)

/-- Defined language failures are distinct from a missing machine transition. -/
inductive RuntimeTrap where
  | panic (message : String)
  | integerOverflow
  | divisionByZero
  | outOfBounds
  | invalidShift
  deriving DecidableEq, Repr

abbrev RuntimeEnv := List (LocalId × RuntimeValue)

inductive Frame where
  | appFunction (argument : CoreExpr) (environment : RuntimeEnv)
  | appArgument (function : RuntimeValue)
  | conditional (thenBranch elseBranch : CoreExpr) (environment : RuntimeEnv)
  deriving Repr

inductive MachineState where
  | eval (expression : CoreExpr) (environment : RuntimeEnv) (continuation : List Frame)
  | returnValue (value : RuntimeValue) (continuation : List Frame)
  | apply (function argument : RuntimeValue) (continuation : List Frame)
  | trap (reason : RuntimeTrap)
  deriving Repr

/-- An operational fragment, not yet the complete Core evaluator. In particular
    Let/LetRec, Case, collection construction and primitive execution require
    additional rules before a full progress theorem can be stated. Global
    function application consults the active generation; closure application
    uses the captured body and environment without consulting old code tables.
    Types on runtime values are ghost annotations in this fragment. -/
inductive MachineStep (generation : GenTable) : MachineState → MachineState → Prop where
  | literal : MachineStep generation (.eval (.lit l) env k) (.returnValue (.lit l) k)
  | localVar {id : LocalId} : lookup id env = some value →
      MachineStep generation (.eval (.localVar id args) env k) (.returnValue value k)
  | lambda {id : LocalId} : MachineStep generation (.eval (.lam id a body) env k)
      (.returnValue (.closure id a body env) k)
  | globalFunction {id : DefId} {entry : GenEntry} : lookup id generation = some entry → entry.scheme.body = .fun a b →
      MachineStep generation (.eval (.globalVar id args) env k)
        (.returnValue (.globalVal id args) k)
  | application : MachineStep generation (.eval (.app f x) env k)
      (.eval f env (.appFunction x env :: k))
  | functionReady : MachineStep generation (.returnValue f (.appFunction x env :: k))
      (.eval x env (.appArgument f :: k))
  | argumentReady : MachineStep generation (.returnValue x (.appArgument f :: k))
      (.apply f x k)
  | applyClosure {id : LocalId} : MachineStep generation (.apply (.closure id a body captures) arg k)
      (.eval body ((id, arg) :: captures) k)
  | applyGlobal {id : DefId} {entry : GenEntry} : lookup id generation = some entry →
      entry.body = .lam param paramTy body →
      MachineStep generation (.apply (.globalVal id args) arg k)
        (.eval body [(param, arg)] k)
  | conditional : MachineStep generation (.eval (.ifExpr c t e) env k)
      (.eval c env (.conditional t e env :: k))
  | ifTrue : MachineStep generation (.returnValue (.lit (.bool true)) (.conditional t e env :: k))
      (.eval t env k)
  | ifFalse : MachineStep generation (.returnValue (.lit (.bool false)) (.conditional t e env :: k))
      (.eval e env k)

end GneissCore
