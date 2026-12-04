import GneissCore.StateTyping
import GneissCore.RuntimeFootprint

/-! The ordinary CEK typing rules forget source annotations when they type
erased code. These certificates retain a source derivation and its footprint
for each saved expression, capture, primitive instance, and frame. All
certificates describe the old generation alone. -/
namespace GneissCore.Concurrency.State

structure Support where
  nominal : TypeId → Prop
  global : DefId → Prop

structure Agrees (s : Support) (old next : GenTable) : Prop where
  closed : NominallyClosed old.types s.nominal
  types : ∀ id, s.nominal id → typeDecl old.types id = typeDecl next.types id
  defs : ∀ id, s.global id → lookup id old.schemes = lookup id next.schemes

structure Checked (g : GenTable) (s : Support) (vs : List Nat) (ty : CoreType) : Prop where
  ok : checkTy g.types vs ty = .ok ()
  within : TypesWithin s.nominal ty

structure Value (g : GenTable) (s : Support) (vs : List Nat) (v : RuntimeValue) (ty : CoreType) :
    Prop where
  source : FootprintedValue g.types g.schemes s.nominal vs v ty
  roots : ∀ id, RuntimeTypeRoots g.schemes v ty id → s.nominal id
  defs : ∀ id, v.UsesDef id → s.global id

structure Source (g : GenTable) (s : Support) (locals : Locals) (vs : List Nat)
    (e : CoreExpr) (ty : CoreType) : Prop where
  typed : HasType g.types g.schemes locals vs e ty
  types : ∀ id, SourceTypeFootprint g.types g.schemes locals e id → s.nominal id
  defs : ∀ id, e.UsesDef id → s.global id

/-- Environments may contain entries beyond the lexical context needed by
the current expression. Their runtime handles and pinned code are also live. -/
def CoversEnv (g : GenTable) (s : Support) (env : RuntimeEnv) : Prop :=
  ∀ entry ∈ env, (∀ id, RuntimeTypeRoots g.schemes entry.2 (.prim .unit) id → s.nominal id) ∧
    (∀ id, entry.2.UsesDef id → s.global id)

structure Environment (g : GenTable) (s : Support) (vs : List Nat)
    (env : RuntimeEnv) (locals : Locals) : Prop where
  covers : CoversEnv g s env
  bindings : ∀ localId scheme, lookup localId locals = some scheme →
    ∃ v, lookup localId env = some v ∧ Value g s (scheme.vars ++ vs) v scheme.body

def Code (g : GenTable) (s : Support) (vs : List Nat) (env : RuntimeEnv)
    (e : ErasedExpr) (ty : CoreType) : Prop :=
  ∃ locals source, LocalsClosed vs locals ∧ Environment g s vs env locals ∧
    Source g s locals vs source ty ∧ erase source = e

def Call (g : GenTable) (s : Support) (vs : List Nat) (op : String)
    (values : List RuntimeValue) (ty : CoreType) : Prop :=
  ∃ scheme args inputs, primSignature op = some scheme ∧
    semInstantiate g.types vs scheme args = .ok (arrows inputs ty) ∧
    (∀ id, scheme.body.UsesType id ∨ (∃ a ∈ args, a.UsesType id) → s.nominal id) ∧
    values.length = inputs.length ∧ values.length = (primitiveArity op).getD 0 ∧
    ∀ pair ∈ values.zip inputs, Value g s vs pair.1 pair.2

private theorem Checked.move (h : Checked g s vs t) (agree : Agrees s g next) :
    checkTy next.types vs t = .ok () :=
  (checkTy_footprint_transport _ _ _ _ (fun id used => agree.types id (h.within id used))).symm.trans h.ok

private theorem Value.move (h : Value g s vs v t) (agree : Agrees s g next) :
    HasTypeVal next.types next.schemes vs v t :=
  h.source.transport agree.closed agree.types (fun id used => agree.defs id (h.defs id used))

private theorem Source.move (h : Source g s locals vs e t) (agree : Agrees s g next) :
    HasType next.types next.schemes locals vs e t :=
  HasType_footprint_transport h.typed (fun id used => agree.types id (h.types id used))
    (fun id used => agree.defs id (h.defs id used))

private theorem Environment.move (h : Environment g s vs env locals) (agree : Agrees s g next) :
    HasTypeEnv next.types next.schemes vs env locals := by
  intro localId scheme found
  obtain ⟨v, hv, typed⟩ := h.bindings _ _ found
  exact ⟨v, hv, typed.move agree⟩

private theorem Code.move (h : Code g s vs env e t) (agree : Agrees s g next) :
    HasTypeCode next.types next.schemes vs env e t := by
  obtain ⟨locals, source, closed, captured, body, erased⟩ := h
  exact ⟨locals, source, closed, captured.move agree, body.move agree, erased⟩

private theorem Call.move (h : Call g s vs op values t) (agree : Agrees s g next) :
    TypedPrimitiveCall next.types next.schemes vs op values t := by
  obtain ⟨scheme, args, inputs, found, inst, within, arity, count, vals⟩ := h
  have same := semInstantiate_footprint_transport vs scheme args
    (fun id used => agree.types id (within id used))
  exact ⟨scheme, args, inputs, found, same.symm.trans inst, arity, count,
    fun pair hp => (vals pair hp).move agree⟩

inductive SavedFrame (g : GenTable) (s : Support) :
    Frame → List Nat → CoreType → List Nat → CoreType → Prop where
  | appFunction : Code g s vs env argument a →
      SavedFrame g s (.appFunction argument env) vs (.fun a b) vs b
  | appArgument : Value g s vs function (.fun a b) →
      SavedFrame g s (.appArgument function) vs a vs b
  | globalArgument : Value g s vs argument a →
      SavedFrame g s (.globalArgument argument) vs (.fun a b) vs b
  | letBinding : LocalsClosed vs locals → Environment g s vs env locals →
      extendVars vs params = .ok innerVars → Checked g s innerVars a →
      bindLocal locals localId ⟨params, a⟩ = .ok inner →
      Source g s inner vs body b → Checked g s vs b →
      SavedFrame g s (.letBinding localId (erase body) env) innerVars a vs b
  | conditional : Code g s vs env yes a → Code g s vs env no a →
      SavedFrame g s (.conditional yes no env) vs (.prim .bool) vs a
  | caseArms : LocalsClosed vs locals → Environment g s vs env locals →
      Checked g s vs a → Checked g s vs b →
      exhaustive g.types a arms fallback = .ok () →
      (∀ arm ∈ arms, ∀ id, arm.AnnotationUsesType id → s.nominal id) →
      (∀ arm ∈ arms, semArmLocals g.types vs locals a arm = .ok (semArmEnv g.types vs locals a arm)) →
      (∀ arm ∈ arms, Source g s (semArmEnv g.types vs locals a arm) vs (armBody arm) b) →
      (∀ body, fallback = some body → Source g s locals vs body b) →
      SavedFrame g s (.caseArms (arms.map eraseArm) (fallback.map erase) env) vs a vs b
  | vectorElement : CoversEnv g s env → Checked g s vs a →
      (∀ value ∈ done, Value g s vs value a) →
      (∀ expression ∈ remaining, Code g s vs env expression a) →
      SavedFrame g s (.vectorElement done remaining env) vs a vs (.vec a)
  | mappedElement : Checked g s vs b →
      Value g s vs function (.fun a b) →
      (∀ value ∈ remaining, Value g s vs value a) →
      (∀ value ∈ done, Value g s vs value b) →
      SavedFrame g s (.mappedElement function remaining done) vs b vs (.vec b)
  | foldFunction : Value g s vs function (.fun a (.fun b a)) →
      Value g s vs element b → (∀ value ∈ remaining, Value g s vs value b) →
      SavedFrame g s (.foldFunction function element remaining) vs (.fun b a) vs a
  | foldResult : Value g s vs function (.fun a (.fun b a)) →
      (∀ value ∈ remaining, Value g s vs value b) →
      SavedFrame g s (.foldResult function remaining) vs a vs a
  | generatedElement : Checked g s vs a →
      Value g s vs function (.fun (.prim .int) a) → next ≤ count →
      (∀ value ∈ done, Value g s vs value a) →
      SavedFrame g s (.generatedElement function next count done) vs a vs (.vec a)

/-- A continuation relates its current scope/type to a closed result type. -/
inductive Continuation (g : GenTable) (s : Support) :
    List Frame → List Nat → CoreType → CoreType → Prop where
  | nil : Continuation g s [] [] result result
  | cons : SavedFrame g s frame src input dst output →
      Continuation g s rest dst output result →
      Continuation g s (frame :: rest) src input result

/-- Each constructor records the old typing witnesses for one machine state. -/
inductive Certificate (g : GenTable) (s : Support) :
    MachineState → CoreType → Prop where
  | eval : Code g s vs env code a →
      Continuation g s k vs a result →
      Certificate g s (.eval code env k) result
  | returnValue : Value g s vs value a →
      Continuation g s k vs a result →
      Certificate g s (.returnValue value k) result
  | apply : Value g s vs function (.fun a b) →
      Value g s vs argument a →
      Continuation g s k vs b result →
      Certificate g s (.apply function argument k) result
  | primitive : Call g s vs op args a →
      Continuation g s k vs a result →
      Certificate g s (.primitive op args k) result
  | vector : CoversEnv g s env → Checked g s vs a →
      (∀ value ∈ done, Value g s vs value a) →
      (∀ expression ∈ remaining, Code g s vs env expression a) →
      Continuation g s k vs (.vec a) result →
      Certificate g s (.vector done remaining env k) result
  | mapValues : Checked g s vs b →
      Value g s vs function (.fun a b) →
      (∀ value ∈ remaining, Value g s vs value a) →
      (∀ value ∈ done, Value g s vs value b) →
      Continuation g s k vs (.vec b) result →
      Certificate g s (.mapValues function remaining done k) result
  | foldValues : Value g s vs function (.fun a (.fun b a)) →
      Value g s vs accumulator a →
      (∀ value ∈ remaining, Value g s vs value b) →
      Continuation g s k vs a result →
      Certificate g s (.foldValues function accumulator remaining k) result
  | generateValues : Checked g s vs a →
      Value g s vs function (.fun (.prim .int) a) → next ≤ count →
      (∀ value ∈ done, Value g s vs value a) →
      Continuation g s k vs (.vec a) result →
      Certificate g s (.generateValues function next count done k) result
  | trap : Certificate g s (.trap reason) result

private theorem SavedFrame.move (h : SavedFrame g s f vs a ws b) (agree : Agrees s g next) :
    HasTypeFrame next.types next.schemes f vs a ws b := by
  cases h with
  | appFunction code => exact .appFunction (code.move agree)
  | appArgument value => exact .appArgument (value.move agree)
  | globalArgument value => exact .globalArgument (value.move agree)
  | letBinding closed env extended input bound body output =>
    exact .letBinding closed (env.move agree) extended (input.move agree) bound
      (body.move agree) (output.move agree)
  | conditional yes no => exact .conditional (yes.move agree) (no.move agree)
  | caseArms closed env input output exhaust annotations locals branches fallback =>
    have same (arm) (member : arm ∈ _) := fun id (used : _ ∨ arm.AnnotationUsesType id) =>
      agree.types id (used.elim (input.within id) (annotations arm member id))
    refine .caseArms closed (env.move agree) (input.move agree) (output.move agree)
      ((exhaustive_footprint_transport _ _ _ (fun id used =>
        agree.types id (input.within id used))).symm.trans exhaust) ?_ ?_
      (fun body present => (fallback body present).move agree)
    · intro arm member
      rw [← semArmEnv_footprint_transport _ _ _ _ (same arm member),
        ← semArmLocals_footprint_transport _ _ _ _ (same arm member)]
      exact locals arm member
    · intro arm member
      rw [← semArmEnv_footprint_transport _ _ _ _ (same arm member)]
      exact (branches arm member).move agree
  | vectorElement _ input done remaining =>
    exact .vectorElement (input.move agree) (fun v h => (done v h).move agree)
      (fun e h => (remaining e h).move agree)
  | mappedElement output f remaining done =>
    exact .mappedElement (output.move agree) (f.move agree)
      (fun v h => (remaining v h).move agree) (fun v h => (done v h).move agree)
  | foldFunction f x remaining =>
    exact .foldFunction (f.move agree) (x.move agree) (fun v h => (remaining v h).move agree)
  | foldResult f remaining =>
    exact .foldResult (f.move agree) (fun v h => (remaining v h).move agree)
  | generatedElement input f count done =>
    exact .generatedElement (input.move agree) (f.move agree) count (fun v h => (done v h).move agree)

private theorem Continuation.move (h : Continuation g s k vs a result) (agree : Agrees s g next) :
    HasTypeCont next.types next.schemes k vs a result := by
  induction h with
  | nil => exact .nil
  | cons frame _ ih => exact .cons (frame.move agree) ih

/-- Every CEK control and continuation transports, including parked primitive
calls, pending case/let frames and partially evaluated higher-order primitives. -/
theorem Certificate.transport (h : Certificate g s state result) (agree : Agrees s g next) :
    HasTypeState next.types next state result := by
  cases h with
  | eval code k => exact .eval (code.move agree) (k.move agree)
  | returnValue value k => exact .returnValue (value.move agree) (k.move agree)
  | apply f x k => exact .apply (f.move agree) (x.move agree) (k.move agree)
  | primitive call k => exact .primitive (call.move agree) (k.move agree)
  | vector _ input done remaining k =>
    exact .vector (input.move agree) (fun v h => (done v h).move agree)
      (fun e h => (remaining e h).move agree) (k.move agree)
  | mapValues output f remaining done k =>
    exact .mapValues (output.move agree) (f.move agree) (fun v h => (remaining v h).move agree)
      (fun v h => (done v h).move agree) (k.move agree)
  | foldValues f acc remaining k =>
    exact .foldValues (f.move agree) (acc.move agree) (fun v h => (remaining v h).move agree)
      (k.move agree)
  | generateValues input f count done k =>
    exact .generateValues (input.move agree) (f.move agree) count (fun v h => (done v h).move agree)
      (k.move agree)
  | trap => exact .trap

/-- A conservative certificate is always available. A smaller source
footprint permits unrelated changes at the same safepoint. -/
def allIds : Support := ⟨fun _ => True, fun _ => True⟩

private theorem checked_all (h : checkTy g.types vs t = .ok ()) : Checked g allIds vs t :=
  ⟨h, fun _ _ => trivial⟩

private theorem value_all (h : HasTypeVal g.types g.schemes vs v t) : Value g allIds vs v t :=
  ⟨h.footprinted_all, fun _ _ => trivial, fun _ _ => trivial⟩

private theorem source_all (h : HasType g.types g.schemes l vs e t) : Source g allIds l vs e t :=
  ⟨h, fun _ _ => trivial, fun _ _ => trivial⟩

private theorem covers_all (g : GenTable) (env : RuntimeEnv) : CoversEnv g allIds env :=
  fun _ _ => ⟨fun _ _ => trivial, fun _ _ => trivial⟩

private theorem env_all (h : HasTypeEnv g.types g.schemes vs env l) : Environment g allIds vs env l := by
  refine ⟨covers_all _ _, ?_⟩
  intro localId scheme found
  obtain ⟨v, hv, typed⟩ := h localId scheme found
  exact ⟨v, hv, value_all typed⟩

private theorem code_all (h : HasTypeCode g.types g.schemes vs env e t) : Code g allIds vs env e t := by
  obtain ⟨l, src, closed, captured, body, erased⟩ := h
  exact ⟨l, src, closed, env_all captured, source_all body, erased⟩

private theorem call_all (h : TypedPrimitiveCall g.types g.schemes vs op values t) :
    Call g allIds vs op values t := by
  obtain ⟨scheme, args, inputs, found, inst, arity, count, vals⟩ := h
  exact ⟨scheme, args, inputs, found, inst, fun _ _ => trivial, arity, count,
    fun pair hp => value_all (vals pair hp)⟩

private theorem frame_all (h : HasTypeFrame g.types g.schemes f vs a ws b) :
    SavedFrame g allIds f vs a ws b := by
  cases h with
  | appFunction c => exact .appFunction (code_all c)
  | appArgument f => exact .appArgument (value_all f)
  | globalArgument v => exact .globalArgument (value_all v)
  | letBinding closed env extended input bound body output =>
    exact .letBinding closed (env_all env) extended (checked_all input) bound
      (source_all body) (checked_all output)
  | conditional yes no => exact .conditional (code_all yes) (code_all no)
  | caseArms closed env input output exhaust locals branches fallback =>
    exact .caseArms closed (env_all env) (checked_all input) (checked_all output) exhaust
      (fun _ _ _ _ => trivial) locals (fun a h => source_all (branches a h))
      (fun b h => source_all (fallback b h))
  | vectorElement input done remaining =>
    exact .vectorElement (covers_all _ _) (checked_all input) (fun v h => value_all (done v h))
      (fun e h => code_all (remaining e h))
  | mappedElement output f remaining done =>
    exact .mappedElement (checked_all output) (value_all f) (fun v h => value_all (remaining v h))
      (fun v h => value_all (done v h))
  | foldFunction f x remaining =>
    exact .foldFunction (value_all f) (value_all x) (fun v h => value_all (remaining v h))
  | foldResult f remaining =>
    exact .foldResult (value_all f) (fun v h => value_all (remaining v h))
  | generatedElement input f count done =>
    exact .generatedElement (checked_all input) (value_all f) count (fun v h => value_all (done v h))

private theorem cont_all (h : HasTypeCont g.types g.schemes k vs a t) :
    Continuation g allIds k vs a t := by
  induction h with
  | nil => exact .nil
  | cons frame _ ih => exact .cons (frame_all frame) ih

/-- Completeness for ordinary CEK typing, including arbitrary caller stacks
and the type-variable scopes of polymorphic bindings. -/
theorem certificate_complete (h : HasTypeState g.types g state t) :
    Certificate g allIds state t := by
  cases h with
  | eval c k => exact .eval (code_all c) (cont_all k)
  | returnValue v k => exact .returnValue (value_all v) (cont_all k)
  | apply f x k => exact .apply (value_all f) (value_all x) (cont_all k)
  | primitive call k => exact .primitive (call_all call) (cont_all k)
  | vector input done remaining k =>
    exact .vector (covers_all _ _) (checked_all input) (fun v h => value_all (done v h))
      (fun e h => code_all (remaining e h)) (cont_all k)
  | mapValues output f remaining done k =>
    exact .mapValues (checked_all output) (value_all f) (fun v h => value_all (remaining v h))
      (fun v h => value_all (done v h)) (cont_all k)
  | foldValues f acc remaining k =>
    exact .foldValues (value_all f) (value_all acc) (fun v h => value_all (remaining v h))
      (cont_all k)
  | generateValues input f count done k =>
    exact .generateValues (checked_all input) (value_all f) count (fun v h => value_all (done v h))
      (cont_all k)
  | trap => exact .trap

/-- A suspended conditional needs neither global nor nominal entries when
its pending branches and current Boolean value are closed literals. -/
theorem conditional_empty_footprint (g : GenTable) :
    Certificate g ⟨fun _ => False, fun _ => False⟩
      (.returnValue (.lit (.bool true)) [.conditional (.lit (.int 1)) (.lit (.int 2)) []])
      (.prim .int) := by
  let s : Support := ⟨fun _ => False, fun _ => False⟩
  have branch (n : Int) : Code g s [] [] (.lit (.int n)) (.prim .int) := by
    refine ⟨[], .lit (.int n), (by simp [LocalsClosed]), ⟨(by simp [CoversEnv]), ?_⟩,
      ⟨.lit, ?_, ?_⟩, by simp [erase]⟩
    · intro id scheme found; simp [lookup] at found
    · intro id used
      induction used with
      | root used => simp [SourceTypeRoots, CoreExpr.UsesType, CoreExpr.UsesDef] at used
      | field _ _ _ _ _ ih => exact ih
    · simp [CoreExpr.UsesDef]
  refine .returnValue ⟨.lit, ?_, ?_⟩ (.cons (.conditional (branch 1) (branch 2)) .nil)
  · simp [RuntimeTypeRoots, RuntimeValue.UsesNominal, RuntimeValue.UsesDef, Literal.ty, CoreType.UsesType]
  · simp [RuntimeValue.UsesDef]

end GneissCore.Concurrency.State
