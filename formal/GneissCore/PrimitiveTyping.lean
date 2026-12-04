import GneissCore.ValueTyping
import GneissCore.SemanticTyping

namespace GneissCore

theorem checkTy_fun_iff : checkTy T vs (.fun a b) = .ok () ↔
    checkTy T vs a = .ok () ∧ checkTy T vs b = .ok () := by
  simp only [checkTy, bind, Except.bind]
  cases ha : checkTy T vs a <;> simp_all

theorem checkTy_arrows_result (inputs : List CoreType)
    (h : checkTy T vs (arrows inputs result) = .ok ()) : checkTy T vs result = .ok () := by
  induction inputs with
  | nil => exact h
  | cons a rest ih => exact ih ((checkTy_fun_iff.mp h).2)

theorem HasType_result_checked (h : HasType T G L vs expr ty) : checkTy T vs ty = .ok () := by
  induction h with
  | lit => cases ‹Literal› <;> simp [checkTy, Literal.ty]
  | localVar _ inst | globalVar _ inst | ctor _ inst | prim _ inst =>
    exact (semInstantiate_spec.mp inst).2.2.1
  | lam checked _ _ ih => exact checkTy_fun_iff.mpr ⟨checked, ih⟩
  | app _ _ ih _ => exact (checkTy_fun_iff.mp ih).2
  | letExpr _ _ _ _ _ checked _ _ => exact checked
  | letRec _ _ _ checked _ _ => exact checked
  | ifExpr _ _ _ _ ih _ => exact ih
  | caseExpr _ checked _ _ _ _ _ _ _ _ => exact checked
  | vecLit checked _ _ => simpa only [checkTy] using checked

theorem HasTypeVal_result_checked (h : HasTypeVal T G vs value ty) : checkTy T vs ty = .ok () := by
  induction h with
  | lit => cases ‹Literal› <;> simp [checkTy, Literal.ty]
  | bytes | scope => simp [checkTy]
  | chan checked | task checked | selectArm checked => simpa only [checkTy] using checked
  | globalVal _ inst => exact (semInstantiate_spec.mp inst).2.2.1
  | closure _ code _ _ _ => exact HasType_result_checked code
  | recClosure _ code _ _ _ _ _ member _ eq _ =>
    rw [← eq]
    exact HasType_result_checked (code _ member)
  | ctor _ inst _ _ _ | prim _ inst _ _ _ _ | adt _ inst _ _ _ =>
    exact checkTy_arrows_result _ (semInstantiate_spec.mp inst).2.2.1
  | vec checked _ _ | intMap checked _ _ | strMap checked _ _ => simpa only [checkTy] using checked

theorem HasTypeVal_int_canonical (h : HasTypeVal T G vs v (.prim .int)) :
    ∃ value : Int, v = .lit (.int value) := by
  cases v with
  | lit l => cases l <;> cases h; exact ⟨_, rfl⟩
  | _ => cases h

theorem HasTypeVal_bool_canonical (h : HasTypeVal T G vs v (.prim .bool)) :
    ∃ value : Bool, v = .lit (.bool value) := by
  cases v with
  | lit l => cases l <;> cases h; exact ⟨_, rfl⟩
  | _ => cases h

theorem HasTypeVal_unit_canonical (h : HasTypeVal T G vs v (.prim .unit)) :
    v = .lit .unit := by
  cases v with
  | lit l => cases l <;> cases h; exact rfl
  | _ => cases h

theorem HasTypeVal_char_canonical (h : HasTypeVal T G vs v (.prim .char)) :
    ∃ value : Char, v = .lit (.char value) := by
  cases v with
  | lit l => cases l <;> cases h; exact ⟨_, rfl⟩
  | _ => cases h

theorem HasTypeVal_string_canonical (h : HasTypeVal T G vs v (.prim .string)) :
    ∃ value : String, v = .lit (.string value) := by
  cases v with
  | lit l => cases l <;> cases h; exact ⟨_, rfl⟩
  | _ => cases h

theorem HasTypeVal_bytes_canonical (h : HasTypeVal T G vs v (.prim .bytes)) :
    ∃ contents : ByteArray, v = .bytes contents := by
  cases v with
  | lit l => cases l <;> cases h
  | bytes contents => exact ⟨contents, rfl⟩
  | _ => cases h

theorem HasTypeVal_vec_canonical (h : HasTypeVal T G vs v (.vec a)) :
    ∃ values, v = .vec values ∧ ∀ value ∈ values, HasTypeVal T G vs value a := by
  cases v with
  | lit l => cases l <;> cases h
  | vec values => cases h with | vec _ hv => exact ⟨values, rfl, hv⟩
  | _ => cases h

theorem HasTypeVal_intMap_canonical (h : HasTypeVal T G vs v (.intMap a)) :
    ∃ values, v = .intMap values ∧ ∀ entry ∈ values, HasTypeVal T G vs entry.2 a := by
  cases v with
  | lit l => cases l <;> cases h
  | intMap values => cases h with | intMap _ hv => exact ⟨values, rfl, hv⟩
  | _ => cases h

theorem HasTypeVal_strMap_canonical (h : HasTypeVal T G vs v (.strMap a)) :
    ∃ values, v = .strMap values ∧ ∀ entry ∈ values, HasTypeVal T G vs entry.2 a := by
  cases v with
  | lit l => cases l <;> cases h
  | strMap values => cases h with | strMap _ hv => exact ⟨values, rfl, hv⟩
  | _ => cases h

/-- A saturated ABI call has exactly the primitive's declared runtime arity,
    even when its instantiated result is itself a function. -/
def TypedPrimitiveCall (T : TypeEnv) (G : GlobalEnv) (vs : List Nat)
    (op : String) (values : List RuntimeValue) (result : CoreType) : Prop :=
  ∃ scheme args inputs,
    primSignature op = some scheme ∧
    semInstantiate T vs scheme args = .ok (arrows inputs result) ∧
    values.length = inputs.length ∧
    values.length = (primitiveArity op).getD 0 ∧
    ∀ pair ∈ values.zip inputs, HasTypeVal T G vs pair.1 pair.2

/-- The leaf primitive relation returns a well-typed value or a defined trap. -/
def HasTypeOutcome (T : TypeEnv) (G : GlobalEnv) (vs : List Nat)
    (result : CoreType) : PrimOutcome → Prop
  | .val value => HasTypeVal T G vs value result
  | .trap _ => True

theorem checkTy_adt_spec {id : TypeId} (h : checkTy T vs (.adt id args) = .ok ()) :
    ∃ decl, typeDecl T id = some decl ∧ args.length = decl.params.length ∧
      ∀ arg ∈ args, checkTy T vs arg = .ok () := by
  simp only [checkTy, bind, Except.bind] at h
  cases hd : typeDecl T id with
  | none => simp [hd, Option.toExcept] at h
  | some decl =>
    simp only [hd, Option.toExcept] at h
    cases ha : (args.length == decl.params.length) with
    | false => simp [require, ha] at h
    | true =>
      simp only [require, ha, ↓reduceIte] at h
      refine ⟨decl, rfl, ?_, ?_⟩
      · simpa using ha
      · intro arg member
        exact (list_forM_ok_iff _ _).mp h ⟨arg, member⟩ (List.mem_attach _ _)

theorem optionNone_typed (wf : WellFormedTypes T) (checked : checkTy T vs (.adt OPTION [a]) = .ok ()) :
    HasTypeVal T G vs (optionValue none) (.adt OPTION [a]) := by
  obtain ⟨decl, found, arity, args⟩ := checkTy_adt_spec checked
  have layout := wf.2.2 ⟨OPTION, "Option", [0],
    [⟨⟨OPTION, 0⟩, "None", []⟩, ⟨⟨OPTION, 1⟩, "Some", [.var 0]⟩]⟩
    (by simp [preludeTypes]) decl found
  have scheme : semCtorScheme T ⟨OPTION, 0⟩ = .ok ⟨[0], .adt OPTION [.var 0]⟩ := by
    simp only [semCtorScheme, found, Option.toExcept, bind, Except.bind]
    rw [layout.1, layout.2]
    rfl
  apply HasTypeVal.adt (args := [a]) (inputTypes := []) scheme
  · apply semInstantiate_spec.mpr
    refine ⟨rfl, ?_, checked, ?_⟩
    · exact args
    · simp [substTy, substOfList, arrows]
  · rfl
  · simp

theorem optionSome_typed (wf : WellFormedTypes T) (checked : checkTy T vs (.adt OPTION [a]) = .ok ())
    (typed : HasTypeVal T G vs value a) :
    HasTypeVal T G vs (optionValue (some value)) (.adt OPTION [a]) := by
  obtain ⟨decl, found, arity, args⟩ := checkTy_adt_spec checked
  have layout := wf.2.2 ⟨OPTION, "Option", [0],
    [⟨⟨OPTION, 0⟩, "None", []⟩, ⟨⟨OPTION, 1⟩, "Some", [.var 0]⟩]⟩
    (by simp [preludeTypes]) decl found
  have scheme : semCtorScheme T ⟨OPTION, 1⟩ = .ok ⟨[0], .fun (.var 0) (.adt OPTION [.var 0])⟩ := by
    simp only [semCtorScheme, found, Option.toExcept, bind, Except.bind]
    rw [layout.1, layout.2]
    rfl
  apply HasTypeVal.adt (args := [a]) (inputTypes := [a]) scheme
  · apply semInstantiate_spec.mpr
    refine ⟨rfl, args, ?_, ?_⟩
    · exact checkTy_fun_iff.mpr ⟨args a (by simp), checked⟩
    · simp [substTy, substOfList, arrows]
  · rfl
  · simpa using typed

theorem optionValue_typed (wf : WellFormedTypes T)
    (checked : checkTy T vs (.adt OPTION [a]) = .ok ())
    (typed : ∀ value, values = some value → HasTypeVal T G vs value a) :
    HasTypeVal T G vs (optionValue values) (.adt OPTION [a]) := by
  cases values with
  | none => exact optionNone_typed wf checked
  | some value => exact optionSome_typed wf checked (typed value rfl)

theorem resultOk_typed (wf : WellFormedTypes T) (checked : checkTy T vs (.adt RESULT [.prim .string, a]) = .ok ())
    (typed : HasTypeVal T G vs value a) :
    HasTypeVal T G vs (resultValue (.ok value)) (.adt RESULT [.prim .string, a]) := by
  obtain ⟨decl, found, arity, args⟩ := checkTy_adt_spec checked
  have layout := wf.2.2 ⟨RESULT, "Result", [0, 1],
    [⟨⟨RESULT, 0⟩, "Err", [.var 0]⟩, ⟨⟨RESULT, 1⟩, "Ok", [.var 1]⟩]⟩
    (by simp [preludeTypes]) decl found
  have scheme : semCtorScheme T ⟨RESULT, 1⟩ =
      .ok ⟨[0, 1], .fun (.var 1) (.adt RESULT [.var 0, .var 1])⟩ := by
    simp only [semCtorScheme, found, Option.toExcept, bind, Except.bind]
    rw [layout.1, layout.2]
    rfl
  apply HasTypeVal.adt (args := [.prim .string, a]) (inputTypes := [a]) scheme
  · apply semInstantiate_spec.mpr
    refine ⟨rfl, args, ?_, ?_⟩
    · exact checkTy_fun_iff.mpr ⟨args a (by simp), checked⟩
    · simp [substTy, substOfList, arrows, List.lookup]
  · rfl
  · simpa using typed

theorem resultError_typed (wf : WellFormedTypes T) (checked : checkTy T vs (.adt RESULT [.prim .string, a]) = .ok ())
    (message : String) :
    HasTypeVal T G vs (resultValue (.error message)) (.adt RESULT [.prim .string, a]) := by
  obtain ⟨decl, found, arity, args⟩ := checkTy_adt_spec checked
  have layout := wf.2.2 ⟨RESULT, "Result", [0, 1],
    [⟨⟨RESULT, 0⟩, "Err", [.var 0]⟩, ⟨⟨RESULT, 1⟩, "Ok", [.var 1]⟩]⟩
    (by simp [preludeTypes]) decl found
  have scheme : semCtorScheme T ⟨RESULT, 0⟩ =
      .ok ⟨[0, 1], .fun (.var 0) (.adt RESULT [.var 0, .var 1])⟩ := by
    simp only [semCtorScheme, found, Option.toExcept, bind, Except.bind]
    rw [layout.1, layout.2]
    rfl
  apply HasTypeVal.adt (args := [.prim .string, a]) (inputTypes := [.prim .string]) scheme
  · apply semInstantiate_spec.mpr
    refine ⟨rfl, args, ?_, ?_⟩
    · exact checkTy_fun_iff.mpr ⟨args (.prim .string) (by simp), checked⟩
    · simp [substTy, substOfList, arrows, List.lookup]
  · rfl
  · simp only [List.zip_cons_cons, List.zip_nil_right, List.mem_singleton, forall_eq]
    exact HasTypeVal.lit

theorem pairValue_typed (wf : WellFormedTypes T) (checked : checkTy T vs (.adt PAIR [a, b]) = .ok ())
    (left : HasTypeVal T G vs x a) (right : HasTypeVal T G vs y b) :
    HasTypeVal T G vs (.adt ⟨PAIR, 0⟩ [x, y]) (.adt PAIR [a, b]) := by
  obtain ⟨decl, found, arity, args⟩ := checkTy_adt_spec checked
  have layout := wf.2.2 ⟨PAIR, "Pair", [0, 1],
    [⟨⟨PAIR, 0⟩, "Pair", [.var 0, .var 1]⟩]⟩
    (by simp [preludeTypes]) decl found
  have scheme : semCtorScheme T ⟨PAIR, 0⟩ =
      .ok ⟨[0, 1], .fun (.var 0) (.fun (.var 1) (.adt PAIR [.var 0, .var 1]))⟩ := by
    simp only [semCtorScheme, found, Option.toExcept, bind, Except.bind]
    rw [layout.1, layout.2]
    rfl
  apply HasTypeVal.adt (args := [a, b]) (inputTypes := [a, b]) scheme
  · apply semInstantiate_spec.mpr
    refine ⟨rfl, args, ?_, ?_⟩
    · exact checkTy_fun_iff.mpr ⟨args a (by simp), checkTy_fun_iff.mpr ⟨args b (by simp), checked⟩⟩
    · simp [substTy, substOfList, arrows, List.lookup]
  · rfl
  · simpa using And.intro left right

/-- Pointwise argument typing makes runtime arity explicit. -/
inductive HasTypeValues (T : TypeEnv) (G : GlobalEnv) (vs : List Nat) :
    List RuntimeValue → List CoreType → Prop where
  | nil : HasTypeValues T G vs [] []
  | cons : HasTypeVal T G vs value ty → HasTypeValues T G vs values tys →
      HasTypeValues T G vs (value :: values) (ty :: tys)

theorem HasTypeValues_of_zip (count : values.length = tys.length)
    (typed : ∀ pair ∈ values.zip tys, HasTypeVal T G vs pair.1 pair.2) :
    HasTypeValues T G vs values tys := by
  induction values generalizing tys with
  | nil => cases tys with
    | nil => exact .nil
    | cons _ _ => simp at count
  | cons value values ih => cases tys with
    | nil => simp at count
    | cons ty tys =>
      apply HasTypeValues.cons (typed (value, ty) (by simp))
      apply ih (by simpa using count)
      intro pair member
      exact typed pair (by simp [member])

theorem substTy_arrows (σ : Nat → CoreType) (inputs : List CoreType) (result : CoreType) :
    substTy σ (arrows inputs result) = arrows (inputs.map (substTy σ)) (substTy σ result) := by
  induction inputs with
  | nil => rfl
  | cons input inputs ih => simp [arrows, substTy] at ih ⊢; exact ih

theorem arrows_injective_of_length (count : inputs.length = inputs'.length)
    (eq : arrows inputs result = arrows inputs' result') :
    inputs = inputs' ∧ result = result' := by
  induction inputs generalizing inputs' with
  | nil => cases inputs' with
    | nil => exact ⟨rfl, eq⟩
    | cons _ _ => simp at count
  | cons input inputs ih => cases inputs' with
    | nil => simp at count
    | cons input' inputs' =>
      have parts : input = input' ∧ arrows inputs result = arrows inputs' result' :=
        CoreType.fun.inj eq
      obtain ⟨tail, resultEq⟩ := ih (by simpa using count) parts.2
      exact ⟨by rw [parts.1, tail], resultEq⟩

/-- Exact ABI inversion, valid for every primitive signature and every type
    instance. The declared arity prevents accidentally consuming function-valued
    results as additional primitive arguments. -/
theorem TypedPrimitiveCall_signature
    (signature : primSignature op = some ⟨vars, arrows inputs output⟩)
    (arity : primitiveArity op = some inputs.length)
    (call : TypedPrimitiveCall T G vs op values result) :
    ∃ args, vars.length = args.length ∧
      (∀ arg ∈ args, checkTy T vs arg = .ok ()) ∧
      result = substTy (substOfList (vars.zip args)) output ∧
      checkTy T vs result = .ok () ∧
      HasTypeValues T G vs values (inputs.map (substTy (substOfList (vars.zip args)))) := by
  obtain ⟨scheme, args, actualInputs, found, inst, count, saturated, typed⟩ := call
  have hs : scheme = ⟨vars, arrows inputs output⟩ := Option.some.inj (found.symm.trans signature)
  subst scheme
  have spec := semInstantiate_spec.mp inst
  have shape := spec.2.2.2
  rw [substTy_arrows] at shape
  have counts : actualInputs.length = (inputs.map (substTy (substOfList (vars.zip args)))).length := by
    rw [List.length_map, ← count]
    simpa [arity] using saturated
  obtain ⟨inputEq, resultEq⟩ := arrows_injective_of_length counts shape
  refine ⟨args, spec.1, spec.2.1, resultEq, checkTy_arrows_result actualInputs spec.2.2.1, ?_⟩
  rw [← inputEq]
  exact HasTypeValues_of_zip count typed

theorem abiShape (ty : CoreType) : arrows (abiInputs ty) (abiOutput ty) = ty := by
  cases ty with
  | «fun» a b => simpa [arrows, abiInputs, abiOutput] using congrArg (CoreType.fun a) (abiShape b)
  | _ => rfl

theorem abiLength (ty : CoreType) : arrowArity ty = (abiInputs ty).length := by
  cases ty with
  | «fun» a b => simp [arrowArity, abiInputs, abiLength b, Nat.add_comm]
  | _ => rfl

theorem HasTypeVal_abiTag (typed : HasTypeVal T G vs value ty) :
    ty.abiTag = some value.abiTag := by
  cases typed <;> first | rfl | cases ‹Literal› <;> rfl

private theorem abiArg_of_instance (ty : CoreType) (σ : Nat → CoreType)
    (typed : HasTypeVal T G vs v (substTy σ ty)) : AbiArg ty v := by
  cases ty with
  | vec a =>
    obtain ⟨elems, rfl, each⟩ := HasTypeVal_vec_canonical (by simpa only [substTy] using typed)
    exact ⟨elems, rfl, fun elem mem => abiArg_of_instance a σ (each elem mem)⟩
  | _ =>
    intro tag known
    have actual := HasTypeVal_abiTag typed
    simp_all [CoreType.abiTag, substTy]
termination_by sizeOf ty

private theorem abiArgs_from_call (inputs : List CoreType) (σ : Nat → CoreType)
    (typed : HasTypeValues T G vs values (inputs.map (substTy σ))) : AbiArgsMatch values inputs := by
  induction inputs generalizing values with
  | nil => cases typed; exact .nil
  | cons t ts ih =>
    cases typed with
    | cons head rest =>
      exact .cons (abiArg_of_instance t σ head) (ih rest)

/-- The saturated call carries the scheduler's exact runtime argument tags
    even when its result type instantiates to another function. -/
theorem schedulerArgs_of_typed (member : op ∈ concurrencyOps)
    (call : TypedPrimitiveCall T G vs op values result) : SchedulerArgs op values := by
  have witness := call
  obtain ⟨scheme, _, _, found, _⟩ := witness
  have signature : primSignature op = some ⟨scheme.vars, arrows (abiInputs scheme.body)
      (abiOutput scheme.body)⟩ := by simpa only [abiShape] using found
  have arity : primitiveArity op = some (abiInputs scheme.body).length := by
    simp [primitiveArity, found, abiLength]
  obtain ⟨args, _, _, _, _, typed⟩ := TypedPrimitiveCall_signature signature arity call
  exact ⟨member, scheme, found, abiArgs_from_call _ _ typed⟩

end GneissCore
