import GneissCore.PrimitiveTyping

namespace GneissCore

/-- A source witness checks erased code against a well-scoped captured context. -/
def HasTypeCode (T : TypeEnv) (G : GlobalEnv) (vs : List Nat)
    (environment : RuntimeEnv) (code : ErasedExpr) (ty : CoreType) : Prop :=
  ∃ locals source, LocalsClosed vs locals ∧ HasTypeEnv T G vs environment locals ∧
    HasType T G locals vs source ty ∧ erase source = code

def VecScan.callbackResult : VecScan → CoreType → CoreType
  | .filterMap, b => .adt OPTION [b]
  | _, _ => .prim .bool

def VecScan.outputElement : VecScan → CoreType → CoreType → CoreType
  | .filterMap, _, b => b
  | _, a, _ => a

def VecScan.resultType : VecScan → CoreType → CoreType → CoreType
  | .filter, a, _ => .vec a
  | .filterMap, _, b => .vec b
  | .any, _, _ | .all, _, _ => .prim .bool
  | .find, a, _ => .adt OPTION [a]

/-- The current scan holds the same typed callback and prefix across calls. -/
structure TypedScan (T : TypeEnv) (G : GlobalEnv) (vs : List Nat) (op : VecScan)
    (f : RuntimeValue) (remaining done : List RuntimeValue) (a b : CoreType) : Prop where
  resultChecked : checkTy T vs (op.resultType a b) = .ok ()
  function : HasTypeVal T G vs f (.fun a (op.callbackResult b))
  inputs : ∀ v ∈ remaining, HasTypeVal T G vs v a
  outputs : ∀ v ∈ done, HasTypeVal T G vs v (op.outputElement a b)

/-- Only polymorphic let frames discharge a lexical type-variable scope. -/
inductive HasTypeFrame (T : TypeEnv) (G : GlobalEnv) :
    Frame → List Nat → CoreType → List Nat → CoreType → Prop where
  | appFunction : HasTypeCode T G vs env argument a →
      HasTypeFrame T G (.appFunction argument env) vs (.fun a b) vs b
  | appArgument : HasTypeVal T G vs function (.fun a b) →
      HasTypeFrame T G (.appArgument function) vs a vs b
  | globalArgument : HasTypeVal T G vs argument a →
      HasTypeFrame T G (.globalArgument argument) vs (.fun a b) vs b
  | letBinding : LocalsClosed vs locals → HasTypeEnv T G vs env locals →
      extendVars vs params = .ok innerVars → checkTy T innerVars a = .ok () →
      bindLocal locals localId ⟨params, a⟩ = .ok inner →
      HasType T G inner vs body b → checkTy T vs b = .ok () →
      HasTypeFrame T G (.letBinding localId (erase body) env) innerVars a vs b
  | conditional : HasTypeCode T G vs env yes a → HasTypeCode T G vs env no a →
      HasTypeFrame T G (.conditional yes no env) vs (.prim .bool) vs a
  | caseArms : LocalsClosed vs locals → HasTypeEnv T G vs env locals →
      checkTy T vs a = .ok () → checkTy T vs b = .ok () →
      exhaustive T a arms fallback = .ok () →
      (∀ arm ∈ arms, semArmLocals T vs locals a arm = .ok (semArmEnv T vs locals a arm)) →
      (∀ arm ∈ arms, HasType T G (semArmEnv T vs locals a arm) vs (armBody arm) b) →
      (∀ body, fallback = some body → HasType T G locals vs body b) →
      HasTypeFrame T G (.caseArms (arms.map eraseArm) (fallback.map erase) env) vs a vs b
  | vectorElement : checkTy T vs a = .ok () →
      (∀ value ∈ done, HasTypeVal T G vs value a) →
      (∀ expression ∈ remaining, HasTypeCode T G vs env expression a) →
      HasTypeFrame T G (.vectorElement done remaining env) vs a vs (.vec a)
  | mappedElement : checkTy T vs b = .ok () →
      HasTypeVal T G vs function (.fun a b) →
      (∀ value ∈ remaining, HasTypeVal T G vs value a) →
      (∀ value ∈ done, HasTypeVal T G vs value b) →
      HasTypeFrame T G (.mappedElement function remaining done) vs b vs (.vec b)
  | scannedElement {op : VecScan} : TypedScan T G vs op function remaining done a b →
      HasTypeVal T G vs element a →
      HasTypeFrame T G (.scannedElement op function element remaining done)
        vs (op.callbackResult b) vs (op.resultType a b)
  | foldFunction : HasTypeVal T G vs function (.fun a (.fun b a)) →
      HasTypeVal T G vs element b → (∀ value ∈ remaining, HasTypeVal T G vs value b) →
      HasTypeFrame T G (.foldFunction function element remaining) vs (.fun b a) vs a
  | foldResult : HasTypeVal T G vs function (.fun a (.fun b a)) →
      (∀ value ∈ remaining, HasTypeVal T G vs value b) →
      HasTypeFrame T G (.foldResult function remaining) vs a vs a
  | generatedElement : checkTy T vs a = .ok () →
      HasTypeVal T G vs function (.fun (.prim .int) a) → next ≤ count →
      (∀ value ∈ done, HasTypeVal T G vs value a) →
      HasTypeFrame T G (.generatedElement function next count done) vs a vs (.vec a)

/-- A continuation relates its current scope/type to a closed result type. -/
inductive HasTypeCont (T : TypeEnv) (G : GlobalEnv) :
    List Frame → List Nat → CoreType → CoreType → Prop where
  | nil : HasTypeCont T G [] [] result result
  | cons : HasTypeFrame T G frame src input dst output →
      HasTypeCont T G rest dst output result →
      HasTypeCont T G (frame :: rest) src input result

/-- Structural typing covers every CEK state. The index bound excludes invalid
    administrative generation states without restricting any machine rule. -/
inductive HasTypeState (T : TypeEnv) (generation : GenTable) :
    MachineState → CoreType → Prop where
  | eval : HasTypeCode T generation.schemes vs env code a →
      HasTypeCont T generation.schemes k vs a result →
      HasTypeState T generation (.eval code env k) result
  | returnValue : HasTypeVal T generation.schemes vs value a →
      HasTypeCont T generation.schemes k vs a result →
      HasTypeState T generation (.returnValue value k) result
  | apply : HasTypeVal T generation.schemes vs function (.fun a b) →
      HasTypeVal T generation.schemes vs argument a →
      HasTypeCont T generation.schemes k vs b result →
      HasTypeState T generation (.apply function argument k) result
  | primitive : TypedPrimitiveCall T generation.schemes vs op args a →
      HasTypeCont T generation.schemes k vs a result →
      HasTypeState T generation (.primitive op args k) result
  | vector : checkTy T vs a = .ok () →
      (∀ value ∈ done, HasTypeVal T generation.schemes vs value a) →
      (∀ expression ∈ remaining, HasTypeCode T generation.schemes vs env expression a) →
      HasTypeCont T generation.schemes k vs (.vec a) result →
      HasTypeState T generation (.vector done remaining env k) result
  | mapValues : checkTy T vs b = .ok () →
      HasTypeVal T generation.schemes vs function (.fun a b) →
      (∀ value ∈ remaining, HasTypeVal T generation.schemes vs value a) →
      (∀ value ∈ done, HasTypeVal T generation.schemes vs value b) →
      HasTypeCont T generation.schemes k vs (.vec b) result →
      HasTypeState T generation (.mapValues function remaining done k) result
  | scanValues {op : VecScan} : TypedScan T generation.schemes vs op function remaining done a b →
      HasTypeCont T generation.schemes k vs (op.resultType a b) result →
      HasTypeState T generation (.scanValues op function remaining done k) result
  | foldValues : HasTypeVal T generation.schemes vs function (.fun a (.fun b a)) →
      HasTypeVal T generation.schemes vs accumulator a →
      (∀ value ∈ remaining, HasTypeVal T generation.schemes vs value b) →
      HasTypeCont T generation.schemes k vs a result →
      HasTypeState T generation (.foldValues function accumulator remaining k) result
  | generateValues : checkTy T vs a = .ok () →
      HasTypeVal T generation.schemes vs function (.fun (.prim .int) a) → next ≤ count →
      (∀ value ∈ done, HasTypeVal T generation.schemes vs value a) →
      HasTypeCont T generation.schemes k vs (.vec a) result →
      HasTypeState T generation (.generateValues function next count done k) result
  | trap : HasTypeState T generation (.trap reason) result

def IsTerminalState (state : MachineState) : Prop :=
  (∃ value, state = .returnValue value []) ∨ (∃ reason, state = .trap reason)

/-- Finite execution, including a run of zero steps. -/
inductive MachineSteps (generation : GenTable) : MachineState → MachineState → Prop where
  | refl : MachineSteps generation state state
  | tail : MachineSteps generation first middle → MachineStep generation middle last →
      MachineSteps generation first last

/-- Closed source typing establishes the initial CEK invariant. -/
theorem init_state_typed (_wellTyped : WellTypedGeneration T generation)
    (typed : HasType T generation.schemes [] [] expression ty) :
    HasTypeState T generation (.eval (erase expression) [] []) ty := by
  apply HasTypeState.eval (vs := []) (a := ty)
  · exact ⟨[], expression, by simp [LocalsClosed], HasTypeEnv_empty, typed, rfl⟩
  · exact .nil

/-- A terminal returned value has the requested closed result type. -/
theorem terminal_value_typed
    (typed : HasTypeState T generation (.returnValue value []) ty) :
    HasTypeVal T generation.schemes [] value ty := by
  cases typed with
  | returnValue valueTyped cont => cases cont; exact valueTyped

end GneissCore
