import GneissCore.StateTyping
import GneissCore.ConcurrencyChannels

/-! Scheduler completions carrying polymorphic values. The host supplies the
    transferred payload or the chosen handler's result at the instance recorded
    when the primitive parked. Core constructs all surrounding prelude values.
    A pending call keeps its continuation until a completion is available. -/
namespace GneissCore.ConcurrencyHost

inductive TaskFailure where
  | trapped (message : String)
  | cancelled

def TaskFailure.value : TaskFailure → RuntimeValue
  | .trapped message => .adt ⟨TASK_ERROR, 0⟩ [.lit (.string message)]
  | .cancelled => .adt ⟨TASK_ERROR, 1⟩ []

private theorem canonicalCtor {id : TypeId} (wf : WellFormedTypes T)
    (checked : checkTy T vs (.adt id args) = .ok ())
    (canonical : semCtorScheme preludeTypes ⟨id, tag⟩ = .ok scheme) :
    semCtorScheme T ⟨id, tag⟩ = .ok scheme := by
  obtain ⟨decl, found, _⟩ := checkTy_adt_spec checked
  cases hc : typeDecl preludeTypes id with
  | none => simp [semCtorScheme, hc, Option.toExcept, bind, Except.bind] at canonical
  | some reference =>
    have owner : reference.id = id := by
      simpa [typeDecl] using List.find?_some (p := fun d : CoreTypeDecl => d.id == id) hc
    have layout := wf.2.2 reference (List.mem_of_find?_eq_some hc) decl (owner ▸ found)
    simpa only [semCtorScheme, hc, found, Option.toExcept, bind, Except.bind,
      layout.1, layout.2] using canonical

private theorem taskFailure_typed (wf : WellFormedTypes T)
    (checked : checkTy T vs (.adt TASK_ERROR []) = .ok ()) (failure : TaskFailure) :
    HasTypeVal T G vs failure.value (.adt TASK_ERROR []) := by
  cases failure with
  | trapped message =>
    apply HasTypeVal.adt (scheme := ⟨[], .fun (.prim .string) (.adt TASK_ERROR [])⟩)
      (inputTypes := [.prim .string]) (canonicalCtor wf checked (by rfl))
    · exact semInstantiate_spec.mpr ⟨rfl, by simp, checkTy_fun_iff.mpr ⟨by simp [checkTy], checked⟩,
        by simp [arrows, substTy]⟩
    · rfl
    · simpa [Literal.ty] using (HasTypeVal.lit (T := T) (G := G) (vs := vs) (literal := .string message))
  | cancelled =>
    apply HasTypeVal.adt (scheme := ⟨[], .adt TASK_ERROR []⟩)
      (inputTypes := []) (canonicalCtor wf checked (by rfl))
    · exact semInstantiate_spec.mpr ⟨rfl, by simp, checked, by simp [arrows, substTy]⟩
    · rfl
    · simp

/-- Result's two constructors each take the payload indicated by their tag. -/
private theorem resultBranch_typed (wf : WellFormedTypes T)
    (checked : checkTy T vs (.adt RESULT [e, a]) = .ok ()) (success : Bool)
    (payload : HasTypeVal T G vs v (if success then a else e)) :
    HasTypeVal T G vs (.adt ⟨RESULT, if success then 1 else 0⟩ [v]) (.adt RESULT [e, a]) := by
  have args := (checkTy_adt_spec checked).choose_spec.2.2
  cases success <;>
    apply HasTypeVal.adt (scheme := ⟨[0, 1], .fun (.var _) (.adt RESULT [.var 0, .var 1])⟩)
      (inputTypes := [_]) (canonicalCtor wf checked (by rfl))
  all_goals first
    | exact semInstantiate_spec.mpr ⟨rfl, args,
        checkTy_fun_iff.mpr ⟨HasTypeVal_result_checked payload, checked⟩,
        by simp [arrows, substTy, substOfList, List.lookup]⟩
    | rfl
    | simpa using payload

/-- The wrappers correspond to the exact number of Option and Result layers
    expected by the caller, including both layers of a non-blocking receive. -/
inductive Shape where
  | payload
  | optional (inside : Shape)
  | taskResult

def Shape.type : Shape → CoreType → CoreType
  | .payload, a => a
  | .optional shape, a => .adt OPTION [shape.type a]
  | .taskResult, a => .adt RESULT [.adt TASK_ERROR [], a]

def Shape.Data : Shape → Type
  | .payload => RuntimeValue
  | .optional shape => Option shape.Data
  | .taskResult => Except TaskFailure RuntimeValue

def Shape.encode : (s : Shape) → s.Data → RuntimeValue
  | .payload, value => value
  | .optional s, data => optionValue (data.map s.encode)
  | .taskResult, .ok value => .adt ⟨RESULT, 1⟩ [value]
  | .taskResult, .error failure => .adt ⟨RESULT, 0⟩ [failure.value]

def PayloadTyped (T : TypeEnv) (G : GlobalEnv) (vs : List Nat) (a : CoreType) :
    (s : Shape) → s.Data → Prop
  | .payload, value | .taskResult, .ok value => HasTypeVal T G vs value a
  | .taskResult, .error _ | .optional _, none => True
  | .optional s, some data => PayloadTyped T G vs a s data

private theorem encode_typed (wf : WellFormedTypes T) (shape : Shape) (data : shape.Data)
    (checked : checkTy T vs (shape.type a) = .ok ()) (payload : PayloadTyped T G vs a shape data) :
    HasTypeVal T G vs (shape.encode data) (shape.type a) := by
  induction shape with
  | payload => exact payload
  | optional s ih =>
    cases data with
    | none => exact optionNone_typed wf checked
    | some d =>
      have inner := (checkTy_adt_spec checked).choose_spec.2.2 (s.type a) (by simp)
      exact optionSome_typed wf checked (ih d inner payload)
  | taskResult =>
    cases data with
    | ok v => exact resultBranch_typed wf checked true payload
    | error failure =>
      have errorTy := (checkTy_adt_spec checked).choose_spec.2.2 (.adt TASK_ERROR []) (by simp)
      exact resultBranch_typed wf checked false (taskFailure_typed wf errorTy failure)

inductive Request where
  | awaitTask | withScope | recv | tryRecv | select | trySelect

def Request.op : Request → String
  | .awaitTask => "task-await"
  | .withScope => "with-scope"
  | .recv => "chan-recv"
  | .tryRecv => "chan-try-recv"
  | .select => "select"
  | .trySelect => "try-select"

def Request.input : Request → CoreType → CoreType
  | .awaitTask, a => .task a
  | .withScope, a => .fun (.prim .scope) a
  | .recv, a | .tryRecv, a => .chan a
  | .select, a | .trySelect, a => .vec (.selectArm a)

def Request.shape : Request → Shape
  | .awaitTask | .withScope => .taskResult
  | .recv | .trySelect => .optional .payload
  | .tryRecv => .optional (.optional .payload)
  | .select => .payload

/-- A parked call keeps the inferred type instance and the continuation that
    consumes its result. Registering the call inverts its verified ABI. -/
structure ParkedCall (T : TypeEnv) (generation : GenTable) (q : Request)
    (values : List RuntimeValue) (k : List Frame) (final : CoreType) where
  vars : List Nat
  payloadType : CoreType
  call : TypedPrimitiveCall T generation.schemes vars q.op values (q.shape.type payloadType)
  arguments : HasTypeValues T generation.schemes vars values [q.input payloadType]
  checked : checkTy T vars (q.shape.type payloadType) = .ok ()
  continuation : HasTypeCont T generation.schemes k vars (q.shape.type payloadType) final

theorem park_call (q : Request)
    (call : TypedPrimitiveCall T generation.schemes vs q.op values result)
    (cont : HasTypeCont T generation.schemes k vs result final) :
    ∃ p : ParkedCall T generation q values k final,
      p.vars = vs ∧ q.shape.type p.payloadType = result := by
  obtain ⟨args, count, _, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [q.input (.var 0)])
      (output := q.shape.type (.var 0)) (by cases q <;> rfl) (by cases q <;> rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  have input : HasTypeValues T generation.schemes vs values [q.input a] := by
    cases q <;> simpa [Request.input, substTy, substOfList] using typed
  have output : result = q.shape.type a := by
    cases q <;> simpa [Request.shape, Shape.type, substTy, substOfList] using eq
  rw [output] at checked cont call
  exact ⟨⟨vs, a, call, input, checked, cont⟩, rfl, output.symm⟩

/-- The host supplies the transferred payload or callback value at the saved
    instance. Core wraps it and resumes exactly the saved continuation. -/
theorem resume_typed (wf : WellFormedTypes T) (parked : ParkedCall T g q values k final)
    (data : q.shape.Data) (payload : PayloadTyped T g.schemes parked.vars parked.payloadType q.shape data) :
    HasTypeState T g (.returnValue (q.shape.encode data) k) final :=
  .returnValue (encode_typed wf _ data parked.checked payload) parked.continuation

/-- The submitted arm IDs index scheduler-owned handlers. The scheduler may
    permute the probe order at each poll for fair tie-breaking. -/
structure Selection where
  now : Nat
  channels : ConcurrencyChannels.Store (fun _ => RuntimeValue)
  arm : Nat → ConcurrencyChannels.Arm (fun _ => RuntimeValue) RuntimeValue
  submitted : List Nat
  probeOrder : List Nat
  permutation : probeOrder.Perm submitted

def Selection.arguments (s : Selection) : List RuntimeValue :=
  [.vec (s.submitted.map RuntimeValue.selectArm)]

def Selection.poll (s : Selection) :=
  ConcurrencyChannels.selectOne s.now s.channels (s.probeOrder.map s.arm)

def Selection.answer (s : Selection) : Option RuntimeValue :=
  s.poll.map fun (_, choice) => choice.value

def CanComplete (q : Request) (values : List RuntimeValue) : q.shape.Data → Prop :=
  match q with
  | .select => fun v => ∃ s : Selection, values = s.arguments ∧ s.answer = some v
  | .trySelect => fun v => ∃ s : Selection, values = s.arguments ∧ s.answer = v
  | _ => fun _ => True

/-- The host cannot pick another instantiation or continuation when it
    completes an already-registered request. -/
inductive Step (T : TypeEnv) (generation : GenTable) (final : CoreType) :
    MachineState → MachineState → Prop where
  | complete (parked : ParkedCall T generation q values k final) (data : q.shape.Data) :
      CanComplete q values data →
      PayloadTyped T generation.schemes parked.vars parked.payloadType q.shape data →
      Step T generation final (.primitive q.op values k) (.returnValue (q.shape.encode data) k)

theorem step_preservation (wf : WellFormedTypes T) (step : Step T generation final before after) :
    HasTypeState T generation after final := by
  cases step with
  | complete parked data _ payload => exact resume_typed wf parked data payload

theorem empty_select_cannot_complete (value : RuntimeValue) :
    ¬ CanComplete .select [.vec []] value ∧ ¬ CanComplete .trySelect [.vec []] (some value) := by
  have empty : ¬ ∃ s : Selection, [.vec []] = s.arguments ∧ s.answer = some value := by
    rintro ⟨s, args, ready⟩
    simp only [Selection.arguments, List.cons.injEq, RuntimeValue.vec.injEq, and_true] at args
    have nil : s.submitted = [] := List.map_eq_nil_iff.mp args.symm
    have order : s.probeOrder = [] := by simpa [nil] using s.permutation
    simp [Selection.answer, Selection.poll, order, ConcurrencyChannels.selectOne] at ready
  exact ⟨empty, empty⟩

end GneissCore.ConcurrencyHost
