import GneissCore.ConcurrencyHost
import GneissCore.GlobalPreservation
import GneissCore.LetPreservation
import GneissCore.CasePreservation
import GneissCore.CaseProgress
import GneissCore.PrimitiveSoundness
import GneissCore.AdministrativePreservation
import GneissCore.ApplicationPreservation
import GneissCore.RuntimeFootprint
import GneissCore.ValueTyping
import GneissCore.Footprint
import GneissCore.SemanticTyping

namespace GneissCore

/-- This supporting condition preserves every scheme. It is stronger than
    footprint-sensitive compatibility and does not assert machine soundness. -/
def SameGlobalSchemes (oldGeneration newGeneration : GenTable) : Prop :=
  ∀ id, lookup id oldGeneration.schemes = lookup id newGeneration.schemes

/-- Erased finite retained values, including recursive closure groups, transport
    when all global schemes agree and the type environment is unchanged. -/
theorem retainedValue_transport {T : TypeEnv} {oldGeneration newGeneration : GenTable}
    (compatible : SameGlobalSchemes oldGeneration newGeneration)
    {vs : List Nat} {value : RuntimeValue} {ty : CoreType}
    (typed : HasTypeVal T oldGeneration.schemes vs value ty) :
    HasTypeVal T newGeneration.schemes vs value ty :=
  HasTypeVal_global_transport compatible typed

/-- Pinned closure application does not consult the current generation. -/
theorem closure_application_generation_independent
    (generation : GenTable) (param : LocalId)
    (body : ErasedExpr) (captures : RuntimeEnv) (arg : RuntimeValue) (k : List Frame) :
    MachineStep generation (.apply (.closure param body captures) arg k)
      (.eval body ((param, arg) :: captures) k) :=
  .applyClosure

/-- Active global dispatch accepts any definition body, including aliases and
    conditionals. Evaluation obtains its function before applying the argument. -/
theorem global_application_uses_active_generation
    (generation : GenTable) (id : DefId) (entry : GenEntry)
    (arg : RuntimeValue) (k : List Frame)
    (found : lookup id generation.entries = some entry) :
    MachineStep generation (.apply (.globalVal id) arg k)
      (.eval (erase entry.body) [] (.globalArgument arg :: k)) :=
  .applyGlobal found

/-- Every structurally typed CEK state is terminal or has a defined transition. -/
theorem progress (wellTyped : WellTypedGeneration T generation)
    (typed : HasTypeState T generation state ty) :
    IsTerminalState state ∨ ∃ next, MachineStep generation state next := by
  cases typed with
  | eval code continuation => exact .inr (eval_progress wellTyped code)
  | apply function argument continuation => exact .inr (apply_progress wellTyped function)
  | primitive call continuation => exact .inr (primStep_progress wellTyped.1 call generation _)
  | trap => exact .inl (.inr ⟨_, rfl⟩)
  | vector checked values expressions continuation =>
    rename_i vs a done remaining env k
    cases remaining with
    | nil => exact .inr ⟨_, .vectorDone⟩
    | cons head tail => exact .inr ⟨_, .vectorNext⟩
  | mapValues checked function remaining values continuation =>
    rename_i vs a b f rest done k
    cases rest with
    | nil => exact .inr ⟨_, .mapDone⟩
    | cons head tail => exact .inr ⟨_, .mapNext⟩
  | foldValues function accumulator remaining continuation =>
    rename_i vs a b f acc rest k
    cases rest with
    | nil => exact .inr ⟨_, .foldDone⟩
    | cons head tail => exact .inr ⟨_, .foldNext⟩
  | generateValues checked function bounds values continuation =>
    rename_i vs a f next count done k
    by_cases finished : next = count
    · subst next; exact .inr ⟨_, .generateDone⟩
    · exact .inr ⟨_, .generateNext (by omega)⟩
  | returnValue valueTyped continuation =>
    cases continuation with
    | nil => exact .inl (.inl ⟨_, rfl⟩)
    | cons frame rest =>
      cases frame with
      | appFunction => exact .inr ⟨_, .functionReady⟩
      | appArgument => exact .inr ⟨_, .argumentReady⟩
      | globalArgument => exact .inr ⟨_, .globalReady⟩
      | letBinding => exact .inr ⟨_, .letReady⟩
      | conditional =>
        obtain ⟨boolean, rfl⟩ := HasTypeVal_bool_canonical valueTyped
        cases boolean with
        | false => exact .inr ⟨_, .ifFalse⟩
        | true => exact .inr ⟨_, .ifTrue⟩
      | caseArms closed environment inputChecked outputChecked covered armChecks branches fallback =>
        exact .inr (case_frame_progress generation _ _ valueTyped covered armChecks)
      | vectorElement => exact .inr ⟨_, .vectorReady⟩
      | mappedElement => exact .inr ⟨_, .mapReady⟩
      | foldFunction => exact .inr ⟨_, .foldFunctionReady⟩
      | foldResult => exact .inr ⟨_, .foldReady⟩
      | generatedElement => exact .inr ⟨_, .generateReady⟩

/-- Every defined CEK transition preserves structural state typing. -/
theorem preservation (wellTyped : WellTypedGeneration T generation)
    (typed : HasTypeState T generation state ty) (step : MachineStep generation state next) :
    HasTypeState T generation next ty := by
  cases step with
  | literal => exact preservation_literal typed
  | lambda => exact preservation_lambda typed
  | application => exact preservation_application typed
  | functionReady => exact preservation_functionReady typed
  | argumentReady => exact preservation_argumentReady typed
  | applyClosure => exact preservation_applyClosure typed
  | globalReady => exact preservation_globalReady typed
  | conditional => exact preservation_conditional typed
  | ifTrue => exact preservation_ifTrue typed
  | ifFalse => exact preservation_ifFalse typed
  | caseExpr => exact preservation_caseExpr typed
  | vectorLiteral => exact preservation_vectorLiteral typed
  | vectorDone => exact preservation_vectorDone typed
  | vectorNext => exact preservation_vectorNext typed
  | vectorReady => exact preservation_vectorReady typed
  | mapStart => exact preservation_mapStart typed
  | mapDone => exact preservation_mapDone typed
  | mapNext => exact preservation_mapNext typed
  | mapReady => exact preservation_mapReady typed
  | foldStart => exact preservation_foldStart typed
  | foldDone => exact preservation_foldDone typed
  | foldNext => exact preservation_foldNext typed
  | foldFunctionReady => exact preservation_foldFunctionReady typed
  | foldReady => exact preservation_foldReady typed
  | generateDone => exact preservation_generateDone typed
  | generateReady => exact preservation_generateReady typed
  | letExpr => exact preservation_letExpr wellTyped typed
  | letReady => exact preservation_letReady wellTyped typed
  | letRec => exact preservation_letRec wellTyped typed
  | localVar h => exact preservation_localVar wellTyped typed h
  | globalConstant h => exact preservation_globalConstant wellTyped typed h
  | constructorNullary h => exact preservation_constructorNullary wellTyped typed h
  | constructorFunction h => exact preservation_constructorFunction wellTyped typed h
  | applyGlobal h => exact preservation_applyGlobal wellTyped typed h
  | applyConstructorFull h => exact preservation_applyConstructorFull wellTyped typed h
  | primitiveValue h => exact preservation_primitiveValue wellTyped typed h
  | primitiveNullary h => exact preservation_primitiveNullary typed h
  | primitiveFunction h => exact preservation_primitiveFunction typed h
  | applyRecursive h => exact preservation_applyRecursive typed h
  | applyPrimitiveFull h => exact preservation_applyPrimitiveFull typed h
  | caseSelected h => exact preservation_caseSelected typed h
  | generateNext h => exact preservation_generateNext typed h
  | generateStart _ => exact preservation_generateStart typed
  | globalFunction found function => exact preservation_globalFunction typed found function
  | applyConstructorPartial found underfull => exact preservation_applyConstructorPartial wellTyped typed found underfull
  | applyPrimitivePartial found underfull => exact preservation_applyPrimitivePartial typed found underfull
  | caseDefault _ => exact preservation_caseDefault typed
  | primitiveTrap _ | generateNegative _ => exact .trap

/-- Preservation iterates over any finite execution, including zero steps. -/
theorem preservation_steps (wellTyped : WellTypedGeneration T generation)
    (typed : HasTypeState T generation first ty) (steps : MachineSteps generation first last) :
    HasTypeState T generation last ty := by
  induction steps with
  | refl => exact typed
  | tail steps step ih => exact preservation wellTyped ih step

/-- A verified closed expression remains typed and cannot become stuck. -/
theorem type_safety (wellTyped : WellTypedGeneration T generation)
    (typed : HasType T generation.schemes [] [] expression ty)
    (steps : MachineSteps generation (.eval (erase expression) [] []) state) :
    HasTypeState T generation state ty ∧
      (IsTerminalState state ∨ ∃ next, MachineStep generation state next) := by
  have stateTyped := preservation_steps wellTyped (init_state_typed wellTyped typed) steps
  exact ⟨stateTyped, progress wellTyped stateTyped⟩

/-- Executable expression acceptance enters the same multi-step safety theorem;
    no additional syntactic-lambda or monomorphic restriction is imposed. -/
theorem verified_expression_type_safety (wellTyped : WellTypedGeneration T generation)
    (accepted : inferExpr T generation.schemes [] [] expression = .ok ty)
    (steps : MachineSteps generation (.eval (erase expression) [] []) state) :
    HasTypeState T generation state ty ∧
      (IsTerminalState state ∨ ∃ next, MachineStep generation state next) :=
  type_safety wellTyped (verifyExpr_sound accepted) steps

/-- Progress distinguishes a request handed to the user scheduler from an
    ordinary CEK step. The sandbox has an immediate trap for the same call. -/
theorem host_progress (wt : WellTypedGeneration T g) (typed : HasTypeState T g state ty)
    (mode : HostMode) :
    IsTerminalState state ∨ (∃ next, ModeStep mode g state next) ∨
      (mode = .user ∧ SchedulerRequest state) := by
  classical
  by_cases pending : ∃ op args k, state = .primitive op args k ∧ op ∈ concurrencyOps
  · obtain ⟨op, args, k, rfl, member⟩ := pending
    obtain ⟨_, _, call, _⟩ := typed.primitive_call
    have tags := schedulerArgs_of_typed member call
    cases mode with
    | user => exact .inr (.inr ⟨rfl, op, args, k, rfl, tags⟩)
    | sandbox => exact .inr (.inl ⟨_, .primitiveTrap (.sandbox tags), fun _ _ _ _ _ => rfl⟩)
  · rcases progress wt typed with done | ⟨next, step⟩
    · exact .inl done
    · exact .inr (.inl ⟨next, step, fun op args k eq mem => (pending ⟨op, args, k, eq, mem⟩).elim⟩)

/-- Executions can interleave local CEK transitions with scheduler completions.
    The scheduler owns external payloads and must supply them at the instance
    saved on the parked request. -/
inductive ScheduledSteps (T : TypeEnv) (g : GenTable) (ty : CoreType) :
    MachineState → MachineState → Prop where
  | refl : ScheduledSteps T g ty s s
  | localStep : ScheduledSteps T g ty first mid → ModeStep .user g mid last →
      ScheduledSteps T g ty first last
  | completion : ScheduledSteps T g ty first mid → ConcurrencyHost.Step T g ty mid last →
      ScheduledSteps T g ty first last

theorem scheduled_type_safety (wt : WellTypedGeneration T generation)
    (accepted : inferExpr T generation.schemes [] [] expression = .ok ty)
    (steps : ScheduledSteps T generation ty (.eval (erase expression) [] []) state) :
    HasTypeState T generation state ty ∧
      (IsTerminalState state ∨ (∃ next, ModeStep .user generation state next) ∨ SchedulerRequest state) := by
  have preserve {first last} (path : ScheduledSteps T generation ty first last)
      (start : HasTypeState T generation first ty) : HasTypeState T generation last ty := by
    induction path with
    | refl => exact start
    | localStep _ move ih => exact preservation wt ih move.1
    | completion _ reply _ => exact ConcurrencyHost.step_preservation wt.1 reply
  have typed := preserve steps (init_state_typed wt (verifyExpr_sound accepted))
  refine ⟨typed, ?_⟩
  simpa using host_progress wt typed .user

end GneissCore
