import GneissCore.Primitives

namespace GneissCore

def arrowArity : CoreType → Nat
  | .fun _ result => 1 + arrowArity result
  | _ => 0

def primitiveArity (op : String) : Option Nat := (primSignature op).map (arrowArity ·.body)

def constructorArity (T : TypeEnv) (id : CtorId) : Option Nat := do
  let decl ← typeDecl T id.ty
  let ctor ← decl.ctors.find? (fun c => c.id == id)
  pure ctor.fields.length

def isFunctionType : CoreType → Bool
  | .fun _ _ => true
  | _ => false

def recursiveEnv (group : List ErasedRecBinding) (captures : RuntimeEnv) : RuntimeEnv :=
  group.foldl (fun env (.mk id _) => (id, .recClosure id group captures) :: env) captures

def recursiveBody (group : List ErasedRecBinding) (id : LocalId) : Option ErasedExpr :=
  (group.find? (fun (.mk candidate _) => candidate == id)).map (fun (.mk _ rhs) => rhs)

/-- Arm order is source order. Constructor fields bind in their declared order. -/
def matchArm (value : RuntimeValue) (env : RuntimeEnv) : ErasedCaseArm → Option (ErasedExpr × RuntimeEnv)
  | .lit expected body => match value with
    | .lit actual => if actual == expected then some (body, env) else none
    | _ => none
  | .ctor expected binders body => match value with
    | .adt actual fields =>
      if actual == expected && binders.length == fields.length then
        some (body, (binders.zip fields).foldl (fun env entry => entry :: env) env)
      else none
    | _ => none

def selectArm (value : RuntimeValue) (env : RuntimeEnv) : List ErasedCaseArm → Option (ErasedExpr × RuntimeEnv)
  | [] => none
  | arm :: arms => match matchArm value env arm with
    | some selected => some selected
    | none => selectArm value env arms

/-- Native traversals which inspect each callback's result before advancing. -/
inductive VecScan where
  | filter | filterMap | any | all | find
  deriving Repr

def VecScan.name : VecScan → String
  | .filter => "vec-filter"
  | .filterMap => "vec-filter-map"
  | .any => "vec-any?"
  | .all => "vec-all?"
  | .find => "vec-find"

def VecScan.finish : VecScan → List RuntimeValue → RuntimeValue
  | .filter, done | .filterMap, done => .vec done.reverse
  | .any, _ => .lit (.bool false)
  | .all, _ => .lit (.bool true)
  | .find, _ => optionValue none

inductive Frame where
  | appFunction (argument : ErasedExpr) (environment : RuntimeEnv)
  | appArgument (function : RuntimeValue)
  | globalArgument (argument : RuntimeValue)
  | letBinding (id : LocalId) (body : ErasedExpr) (environment : RuntimeEnv)
  | conditional (thenBranch elseBranch : ErasedExpr) (environment : RuntimeEnv)
  | caseArms (arms : List ErasedCaseArm) (default : Option ErasedExpr) (environment : RuntimeEnv)
  | vectorElement (done : List RuntimeValue) (remaining : List ErasedExpr) (environment : RuntimeEnv)
  | mappedElement (function : RuntimeValue) (remaining done : List RuntimeValue)
  | scannedElement (op : VecScan) (function element : RuntimeValue) (remaining done : List RuntimeValue)
  | foldFunction (function element : RuntimeValue) (remaining : List RuntimeValue)
  | foldResult (function : RuntimeValue) (remaining : List RuntimeValue)
  | generatedElement (function : RuntimeValue) (next count : Nat) (done : List RuntimeValue)
  deriving Repr

inductive MachineState where
  | eval (expression : ErasedExpr) (environment : RuntimeEnv) (continuation : List Frame)
  | returnValue (value : RuntimeValue) (continuation : List Frame)
  | apply (function argument : RuntimeValue) (continuation : List Frame)
  | primitive (op : String) (args : List RuntimeValue) (continuation : List Frame)
  | vector (done : List RuntimeValue) (remaining : List ErasedExpr)
      (environment : RuntimeEnv) (continuation : List Frame)
  | mapValues (function : RuntimeValue) (remaining done : List RuntimeValue) (continuation : List Frame)
  | scanValues (op : VecScan) (function : RuntimeValue) (remaining done : List RuntimeValue)
      (continuation : List Frame)
  | foldValues (function accumulator : RuntimeValue) (remaining : List RuntimeValue) (continuation : List Frame)
  | generateValues (function : RuntimeValue) (next count : Nat) (done : List RuntimeValue)
      (continuation : List Frame)
  | trap (reason : RuntimeTrap)
  deriving Repr

/-- A decisive predicate returns directly to the caller's continuation. Only
    continuing branches retain the unvisited elements and callback. -/
inductive ScanResponse (f element : RuntimeValue) (remaining done : List RuntimeValue) (k : List Frame) :
    VecScan → RuntimeValue → MachineState → Prop where
  | filter (keep : Bool) : ScanResponse f element remaining done k .filter (.lit (.bool keep))
      (.scanValues .filter f remaining (if keep then element :: done else done) k)
  | filterNone : ScanResponse f element remaining done k .filterMap (optionValue none)
      (.scanValues .filterMap f remaining done k)
  | filterSome : ScanResponse f element remaining done k .filterMap (optionValue (some value))
      (.scanValues .filterMap f remaining (value :: done) k)
  | any (found : Bool) : ScanResponse f element remaining done k .any (.lit (.bool found))
      (if found then .returnValue (.lit (.bool true)) k else .scanValues .any f remaining done k)
  | all (holds : Bool) : ScanResponse f element remaining done k .all (.lit (.bool holds))
      (if holds then .scanValues .all f remaining done k else .returnValue (.lit (.bool false)) k)
  | find (found : Bool) : ScanResponse f element remaining done k .find (.lit (.bool found))
      (if found then .returnValue (optionValue (some element)) k else .scanValues .find f remaining done k)

/-- Erased call-by-value CEK transitions. Global handles dispatch through the
    active table; closure and recursive-closure code is revision-pinned. Missing
    rules for malformed runtime tags are stuck states, not synthetic traps. -/
inductive MachineStep (generation : GenTable) : MachineState → MachineState → Prop where
  | literal : MachineStep generation (.eval (.lit l) env k) (.returnValue (.lit l) k)
  | localVar {id : LocalId} : lookup id env = some value →
      MachineStep generation (.eval (.localVar id) env k) (.returnValue value k)
  | lambda {id : LocalId} : MachineStep generation (.eval (.lam id body) env k)
      (.returnValue (.closure id body env) k)
  | globalFunction {id : DefId} {entry : GenEntry} : lookup id generation.entries = some entry → isFunctionType entry.scheme.body = true →
      MachineStep generation (.eval (.globalVar id) env k) (.returnValue (.globalVal id) k)
  | globalConstant {id : DefId} {entry : GenEntry} : lookup id generation.entries = some entry → isFunctionType entry.scheme.body = false →
      MachineStep generation (.eval (.globalVar id) env k) (.eval (erase entry.body) [] k)
  | constructorNullary {id : CtorId} : constructorArity generation.types id = some 0 →
      MachineStep generation (.eval (.ctor id) env k) (.returnValue (.adt id []) k)
  | constructorFunction {id : CtorId} : constructorArity generation.types id = some (n + 1) →
      MachineStep generation (.eval (.ctor id) env k) (.returnValue (.ctor id []) k)
  | primitiveNullary : primitiveArity op = some 0 →
      MachineStep generation (.eval (.prim op) env k) (.primitive op [] k)
  | primitiveFunction : primitiveArity op = some (n + 1) →
      MachineStep generation (.eval (.prim op) env k) (.returnValue (.prim op []) k)
  | application : MachineStep generation (.eval (.app f x) env k)
      (.eval f env (.appFunction x env :: k))
  | functionReady : MachineStep generation (.returnValue f (.appFunction x env :: k))
      (.eval x env (.appArgument f :: k))
  | argumentReady : MachineStep generation (.returnValue x (.appArgument f :: k)) (.apply f x k)
  | applyClosure {id : LocalId} : MachineStep generation (.apply (.closure id body captures) arg k)
      (.eval body ((id, arg) :: captures) k)
  | applyRecursive {id : LocalId} : recursiveBody group selected = some (.lam id body) →
      MachineStep generation (.apply (.recClosure selected group captures) arg k)
        (.eval body ((id, arg) :: recursiveEnv group captures) k)
  | applyGlobal {id : DefId} {entry : GenEntry} : lookup id generation.entries = some entry →
      MachineStep generation (.apply (.globalVal id) arg k)
        (.eval (erase entry.body) [] (.globalArgument arg :: k))
  | globalReady : MachineStep generation (.returnValue f (.globalArgument arg :: k)) (.apply f arg k)
  | applyConstructorPartial {id : CtorId} : constructorArity generation.types id = some arity → args.length + 1 < arity →
      MachineStep generation (.apply (.ctor id args) arg k) (.returnValue (.ctor id (args ++ [arg])) k)
  | applyConstructorFull {id : CtorId} : constructorArity generation.types id = some (args.length + 1) →
      MachineStep generation (.apply (.ctor id args) arg k) (.returnValue (.adt id (args ++ [arg])) k)
  | applyPrimitivePartial : primitiveArity op = some arity → args.length + 1 < arity →
      MachineStep generation (.apply (.prim op args) arg k) (.returnValue (.prim op (args ++ [arg])) k)
  | applyPrimitiveFull : primitiveArity op = some (args.length + 1) →
      MachineStep generation (.apply (.prim op args) arg k) (.primitive op (args ++ [arg]) k)
  | letExpr {id : LocalId} : MachineStep generation (.eval (.letExpr id rhs body) env k)
      (.eval rhs env (.letBinding id body env :: k))
  | letReady {id : LocalId} : MachineStep generation (.returnValue value (.letBinding id body env :: k))
      (.eval body ((id, value) :: env) k)
  | letRec : MachineStep generation (.eval (.letRec group body) env k)
      (.eval body (recursiveEnv group env) k)
  | conditional {cond : ErasedExpr} : MachineStep generation (.eval (.ifExpr cond yes no) env k)
      (.eval cond env (.conditional yes no env :: k))
  | ifTrue : MachineStep generation (.returnValue (.lit (.bool true)) (.conditional yes no env :: k))
      (.eval yes env k)
  | ifFalse : MachineStep generation (.returnValue (.lit (.bool false)) (.conditional yes no env :: k))
      (.eval no env k)
  | caseExpr {fallback : Option ErasedExpr} :
      MachineStep generation (.eval (.caseExpr scrutinee arms fallback) env k)
        (.eval scrutinee env (.caseArms arms fallback env :: k))
  | caseSelected {fallback : Option ErasedExpr} : selectArm value env arms = some (body, inner) →
      MachineStep generation (.returnValue value (.caseArms arms fallback env :: k)) (.eval body inner k)
  | caseDefault : selectArm value env arms = none →
      MachineStep generation (.returnValue value (.caseArms arms (some body) env :: k)) (.eval body env k)
  | vectorLiteral : MachineStep generation (.eval (.vecLit elements) env k) (.vector [] elements env k)
  | vectorDone : MachineStep generation (.vector done [] env k) (.returnValue (.vec done.reverse) k)
  | vectorNext : MachineStep generation (.vector done (expr :: remaining) env k)
      (.eval expr env (.vectorElement done remaining env :: k))
  | vectorReady : MachineStep generation (.returnValue value (.vectorElement done remaining env :: k))
      (.vector (value :: done) remaining env k)
  | primitiveValue : PrimStep op args (.val value) →
      MachineStep generation (.primitive op args k) (.returnValue value k)
  | primitiveTrap : PrimStep op args (.trap reason) →
      MachineStep generation (.primitive op args k) (.trap reason)
  | mapStart : MachineStep generation (.primitive "vec-map" [f, .vec values] k) (.mapValues f values [] k)
  | mapDone : MachineStep generation (.mapValues f [] done k) (.returnValue (.vec done.reverse) k)
  | mapNext : MachineStep generation (.mapValues f (value :: remaining) done k)
      (.apply f value (.mappedElement f remaining done :: k))
  | mapReady : MachineStep generation (.returnValue value (.mappedElement f remaining done :: k))
      (.mapValues f remaining (value :: done) k)
  | scanStart {op : VecScan} : MachineStep generation (.primitive op.name [f, .vec values] k) (.scanValues op f values [] k)
  | scanDone {op : VecScan} : MachineStep generation (.scanValues op f [] done k) (.returnValue (op.finish done) k)
  | scanNext : MachineStep generation (.scanValues op f (element :: remaining) done k)
      (.apply f element (.scannedElement op f element remaining done :: k))
  | scanReady : ScanResponse f element remaining done k op reply next →
      MachineStep generation (.returnValue reply (.scannedElement op f element remaining done :: k)) next
  | foldStart : MachineStep generation (.primitive "vec-fold" [f, accumulator, .vec values] k)
      (.foldValues f accumulator values k)
  | foldDone : MachineStep generation (.foldValues f accumulator [] k) (.returnValue accumulator k)
  | foldNext : MachineStep generation (.foldValues f accumulator (value :: remaining) k)
      (.apply f accumulator (.foldFunction f value remaining :: k))
  | foldFunctionReady : MachineStep generation (.returnValue step (.foldFunction f value remaining :: k))
      (.apply step value (.foldResult f remaining :: k))
  | foldReady : MachineStep generation (.returnValue accumulator (.foldResult f remaining :: k))
      (.foldValues f accumulator remaining k)
  | generateStart : 0 ≤ count →
      MachineStep generation (.primitive "vec-from-fn" [.lit (.int count), f] k)
        (.generateValues f 0 count.toNat [] k)
  | generateNegative : count < 0 →
      MachineStep generation (.primitive "vec-from-fn" [.lit (.int count), f] k) (.trap .outOfBounds)
  | generateDone : MachineStep generation (.generateValues f count count done k)
      (.returnValue (.vec done.reverse) k)
  | generateNext : next < count →
      MachineStep generation (.generateValues f next count done k)
        (.apply f (.lit (.int next)) (.generatedElement f (next + 1) count done :: k))
  | generateReady : MachineStep generation (.returnValue value (.generatedElement f next count done :: k))
      (.generateValues f next count (value :: done) k)

end GneissCore
