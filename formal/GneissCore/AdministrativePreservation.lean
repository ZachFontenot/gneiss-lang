import GneissCore.StateTyping
import GneissCore.PrimitiveSoundness

namespace GneissCore

theorem preservation_functionReady
    (typed : HasTypeState T G (.returnValue f (.appFunction x env :: k)) ty) :
    HasTypeState T G (.eval x env (.appArgument f :: k)) ty := by
  cases typed with
  | returnValue valueTyped continuation =>
    cases continuation with
    | cons frame rest => cases frame with
      | appFunction argument => exact .eval argument (.cons (.appArgument valueTyped) rest)

theorem preservation_argumentReady
    (typed : HasTypeState T G (.returnValue x (.appArgument f :: k)) ty) :
    HasTypeState T G (.apply f x k) ty := by
  cases typed with
  | returnValue argument continuation =>
    cases continuation with
    | cons frame rest => cases frame with
      | appArgument function => exact .apply function argument rest

theorem preservation_globalReady
    (typed : HasTypeState T G (.returnValue f (.globalArgument x :: k)) ty) :
    HasTypeState T G (.apply f x k) ty := by
  cases typed with
  | returnValue function continuation =>
    cases continuation with
    | cons frame rest => cases frame with
      | globalArgument argument => exact .apply function argument rest

theorem preservation_ifTrue
    (typed : HasTypeState T G (.returnValue (.lit (.bool true)) (.conditional yes no env :: k)) ty) :
    HasTypeState T G (.eval yes env k) ty := by
  cases typed with
  | returnValue valueTyped continuation =>
    cases continuation with
    | cons frame rest => cases frame with
      | conditional yesTyped noTyped => exact .eval yesTyped rest

theorem preservation_ifFalse
    (typed : HasTypeState T G (.returnValue (.lit (.bool false)) (.conditional yes no env :: k)) ty) :
    HasTypeState T G (.eval no env k) ty := by
  cases typed with
  | returnValue valueTyped continuation =>
    cases continuation with
    | cons frame rest => cases frame with
      | conditional yesTyped noTyped => exact .eval noTyped rest

theorem preservation_vectorDone
    (typed : HasTypeState T G (.vector done [] env k) ty) :
    HasTypeState T G (.returnValue (.vec done.reverse) k) ty := by
  cases typed with
  | vector checked values expressions continuation =>
    exact .returnValue (.vec checked (fun value member => values value (by simpa using member))) continuation

theorem preservation_vectorNext
    (typed : HasTypeState T G (.vector done (expr :: remaining) env k) ty) :
    HasTypeState T G (.eval expr env (.vectorElement done remaining env :: k)) ty := by
  cases typed with
  | vector checked values expressions continuation =>
    exact .eval (expressions expr (by simp))
      (.cons (.vectorElement checked values (fun expression mem => expressions expression (by simp [mem]))) continuation)

theorem preservation_vectorReady
    (typed : HasTypeState T G (.returnValue value (.vectorElement done remaining env :: k)) ty) :
    HasTypeState T G (.vector (value :: done) remaining env k) ty := by
  cases typed with
  | returnValue valueTyped continuation =>
    cases continuation with
    | cons frame rest => cases frame with
      | vectorElement checked values expressions =>
        exact .vector checked (by intro v mem; rcases List.mem_cons.mp mem with rfl | mem; exact valueTyped; exact values v mem)
          expressions rest

theorem preservation_mapDone
    (typed : HasTypeState T G (.mapValues f [] done k) ty) :
    HasTypeState T G (.returnValue (.vec done.reverse) k) ty := by
  cases typed with
  | mapValues checked function remaining values continuation =>
    exact .returnValue (.vec checked (fun value member => values value (by simpa using member))) continuation

theorem preservation_mapNext
    (typed : HasTypeState T G (.mapValues f (value :: remaining) done k) ty) :
    HasTypeState T G (.apply f value (.mappedElement f remaining done :: k)) ty := by
  cases typed with
  | mapValues checked function values doneTyped continuation =>
    exact .apply function (values value (by simp))
      (.cons (.mappedElement checked function (fun v mem => values v (by simp [mem])) doneTyped) continuation)

theorem preservation_mapReady
    (typed : HasTypeState T G (.returnValue value (.mappedElement f remaining done :: k)) ty) :
    HasTypeState T G (.mapValues f remaining (value :: done) k) ty := by
  cases typed with
  | returnValue valueTyped continuation =>
    cases continuation with
    | cons frame rest => cases frame with
      | mappedElement checked function remainingTyped values =>
        exact .mapValues checked function remainingTyped
          (by intro v mem; rcases List.mem_cons.mp mem with rfl | mem; exact valueTyped; exact values v mem) rest

theorem preservation_foldDone
    (typed : HasTypeState T G (.foldValues f accumulator [] k) ty) :
    HasTypeState T G (.returnValue accumulator k) ty := by
  cases typed with
  | foldValues function accumulatorTyped values continuation => exact .returnValue accumulatorTyped continuation

theorem preservation_foldNext
    (typed : HasTypeState T G (.foldValues f accumulator (value :: remaining) k) ty) :
    HasTypeState T G (.apply f accumulator (.foldFunction f value remaining :: k)) ty := by
  cases typed with
  | foldValues function accumulatorTyped values continuation =>
    exact .apply function accumulatorTyped
      (.cons (.foldFunction function (values value (by simp)) (fun v mem => values v (by simp [mem]))) continuation)

theorem preservation_foldFunctionReady
    (typed : HasTypeState T G (.returnValue step (.foldFunction f value remaining :: k)) ty) :
    HasTypeState T G (.apply step value (.foldResult f remaining :: k)) ty := by
  cases typed with
  | returnValue stepTyped continuation =>
    cases continuation with
    | cons frame rest => cases frame with
      | foldFunction function valueTyped remainingTyped =>
        exact .apply stepTyped valueTyped (.cons (.foldResult function remainingTyped) rest)

theorem preservation_foldReady
    (typed : HasTypeState T G (.returnValue accumulator (.foldResult f remaining :: k)) ty) :
    HasTypeState T G (.foldValues f accumulator remaining k) ty := by
  cases typed with
  | returnValue accumulatorTyped continuation =>
    cases continuation with
    | cons frame rest => cases frame with
      | foldResult function remainingTyped => exact .foldValues function accumulatorTyped remainingTyped rest

theorem preservation_generateDone
    (typed : HasTypeState T G (.generateValues f count count done k) ty) :
    HasTypeState T G (.returnValue (.vec done.reverse) k) ty := by
  cases typed with
  | generateValues checked function bounds values continuation =>
    exact .returnValue (.vec checked (fun value member => values value (by simpa using member))) continuation

theorem preservation_generateNext
    (typed : HasTypeState T G (.generateValues f next count done k) ty)
    (more : next < count) :
    HasTypeState T G (.apply f (.lit (.int next)) (.generatedElement f (next + 1) count done :: k)) ty := by
  cases typed with
  | generateValues checked function bounds values continuation =>
    exact .apply function .lit (.cons (.generatedElement checked function (by omega) values) continuation)

theorem preservation_generateReady
    (typed : HasTypeState T G (.returnValue value (.generatedElement f next count done :: k)) ty) :
    HasTypeState T G (.generateValues f next count (value :: done) k) ty := by
  cases typed with
  | returnValue valueTyped continuation =>
    cases continuation with
    | cons frame rest => cases frame with
      | generatedElement checked function bounds values =>
        exact .generateValues checked function bounds
          (by intro v mem; rcases List.mem_cons.mp mem with rfl | mem; exact valueTyped; exact values v mem) rest

@[simp] theorem erase_caseExpr (scrutinee : CoreExpr) (a b : CoreType)
    (arms : List CoreCaseArm) (fallback : Option CoreExpr) :
    erase (.caseExpr scrutinee a b arms fallback) =
      .caseExpr (erase scrutinee) (arms.map eraseArm) (fallback.map erase) := by
  cases fallback <;> simp [erase]

/-- Generic captured typing supplies both lookup totality and the exact scheme
    witness needed when a lambda becomes a runtime closure. -/
theorem HasTypeEnv.total {id : LocalId} (typed : HasTypeEnv T G vs env locals)
    (found : lookup id locals = some scheme) : ∃ value, lookup id env = some value := by
  obtain ⟨value, foundValue, _⟩ := typed id scheme found
  exact ⟨value, foundValue⟩

theorem HasTypeEnv.capture {id : LocalId} (typed : HasTypeEnv T G vs env locals)
    (found : lookup id locals = some scheme) (foundValue : lookup id env = some value) :
    HasTypeVal T G (scheme.vars ++ vs) value scheme.body := by
  obtain ⟨stored, storedFound, storedTyped⟩ := typed id scheme found
  have equal := Option.some.inj (storedFound.symm.trans foundValue)
  exact equal ▸ storedTyped

theorem preservation_literal
    (typed : HasTypeState T G (.eval (.lit literal) env k) ty) :
    HasTypeState T G (.returnValue (.lit literal) k) ty := by
  cases typed with
  | eval code continuation =>
    obtain ⟨locals, source, closed, captured, sourceTyped, erased⟩ := code
    cases source <;> simp [erase] at erased
    case lit value =>
      subst value
      cases sourceTyped
      exact .returnValue .lit continuation

theorem preservation_lambda
    (typed : HasTypeState T G (.eval (.lam param body) env k) ty) :
    HasTypeState T G (.returnValue (.closure param body env) k) ty := by
  cases typed with
  | eval code continuation =>
    obtain ⟨locals, source, closed, captured, sourceTyped, erased⟩ := code
    cases source <;> simp [erase] at erased
    case lam sourceParam input sourceBody =>
      obtain ⟨rfl, rfl⟩ := erased
      cases sourceTyped with
      | lam checked bound bodyTyped =>
        exact .returnValue (.closure closed (.lam checked bound bodyTyped)
          (fun _ _ found => captured.total found)
          (fun _ _ _ found foundValue => captured.capture found foundValue)) continuation

theorem preservation_application
    (typed : HasTypeState T G (.eval (.app f x) env k) ty) :
    HasTypeState T G (.eval f env (.appFunction x env :: k)) ty := by
  cases typed with
  | eval code continuation =>
    obtain ⟨locals, source, closed, captured, sourceTyped, erased⟩ := code
    cases source <;> simp [erase] at erased
    case app sourceFunction sourceArgument =>
      obtain ⟨rfl, rfl⟩ := erased
      cases sourceTyped with
      | app function argument =>
        exact .eval ⟨locals, sourceFunction, closed, captured, function, rfl⟩
          (.cons (.appFunction ⟨locals, sourceArgument, closed, captured, argument, rfl⟩) continuation)

theorem preservation_conditional {cond : ErasedExpr}
    (typed : HasTypeState T G (.eval (.ifExpr cond yes no) env k) ty) :
    HasTypeState T G (.eval cond env (.conditional yes no env :: k)) ty := by
  cases typed with
  | eval code continuation =>
    obtain ⟨locals, source, closed, captured, sourceTyped, erased⟩ := code
    cases source <;> simp [erase] at erased
    case ifExpr sourceCondition sourceYes sourceNo =>
      obtain ⟨rfl, rfl, rfl⟩ := erased
      cases sourceTyped with
      | ifExpr condition yesTyped noTyped =>
        exact .eval ⟨locals, sourceCondition, closed, captured, condition, rfl⟩
          (.cons (.conditional ⟨locals, sourceYes, closed, captured, yesTyped, rfl⟩
            ⟨locals, sourceNo, closed, captured, noTyped, rfl⟩) continuation)

theorem preservation_vectorLiteral
    (typed : HasTypeState T G (.eval (.vecLit elements) env k) ty) :
    HasTypeState T G (.vector [] elements env k) ty := by
  cases typed with
  | eval code continuation =>
    obtain ⟨locals, source, closed, captured, sourceTyped, erased⟩ := code
    cases source <;> simp [erase] at erased
    case vecLit elementType sourceElements =>
      subst elements
      cases sourceTyped with
      | vecLit checked elementsTyped =>
        refine .vector checked (by simp) ?_ continuation
        intro expr member
        obtain ⟨source, sourceMember, rfl⟩ := List.mem_map.mp member
        exact ⟨locals, source, closed, captured, elementsTyped source sourceMember, rfl⟩

theorem preservation_caseExpr
    (typed : HasTypeState T G (.eval (.caseExpr scrutinee arms fallback) env k) ty) :
    HasTypeState T G (.eval scrutinee env (.caseArms arms fallback env :: k)) ty := by
  cases typed with
  | eval code continuation =>
    obtain ⟨locals, source, closed, captured, sourceTyped, erased⟩ := code
    cases source <;> simp [erase] at erased
    case caseExpr sourceScrutinee a b sourceArms sourceFallback =>
      obtain ⟨rfl, rfl, rfl⟩ := erased
      cases sourceTyped with
      | caseExpr checkedInput checkedOutput scrutineeTyped exhaust armLocals armsTyped fallbackTyped =>
        exact .eval ⟨locals, sourceScrutinee, closed, captured, scrutineeTyped, rfl⟩
          (.cons (.caseArms closed captured checkedInput checkedOutput exhaust armLocals armsTyped fallbackTyped) continuation)

theorem progress_vector (done : List RuntimeValue) (remaining : List ErasedExpr)
    (env : RuntimeEnv) (k : List Frame) :
    ∃ next, MachineStep G (.vector done remaining env k) next := by
  cases remaining with
  | nil => exact ⟨_, .vectorDone⟩
  | cons expr remaining => exact ⟨_, .vectorNext⟩

theorem progress_mapValues (f : RuntimeValue) (remaining done : List RuntimeValue) (k : List Frame) :
    ∃ next, MachineStep G (.mapValues f remaining done k) next := by
  cases remaining with
  | nil => exact ⟨_, .mapDone⟩
  | cons value remaining => exact ⟨_, .mapNext⟩

theorem progress_foldValues (f accumulator : RuntimeValue) (remaining : List RuntimeValue) (k : List Frame) :
    ∃ next, MachineStep G (.foldValues f accumulator remaining k) next := by
  cases remaining with
  | nil => exact ⟨_, .foldDone⟩
  | cons value remaining => exact ⟨_, .foldNext⟩

theorem progress_generateValues
    (typed : HasTypeState T G (.generateValues f index count done k) ty) :
    ∃ next, MachineStep G (.generateValues f index count done k) next := by
  cases typed with
  | generateValues checked function bounds values continuation =>
    by_cases equal : index = count
    · subst index; exact ⟨_, .generateDone⟩
    · exact ⟨_, .generateNext (by omega)⟩

theorem preservation_mapStart
    (typed : HasTypeState T G (.primitive "vec-map" [f, .vec values] k) ty) :
    HasTypeState T G (.mapValues f values [] k) ty := by
  cases typed with
  | primitive call continuation =>
    obtain ⟨args, _, _, resultEq, checked, valuesTyped⟩ :=
      TypedPrimitiveCall_signature (vars := [0, 1])
        (inputs := [.fun (.var 0) (.var 1), .vec (.var 0)]) (output := .vec (.var 1))
        (by rfl) (by rfl) call
    simp only [List.map_cons, List.map_nil, substTy] at resultEq valuesTyped
    cases resultEq
    cases valuesTyped with
    | cons function rest => cases rest with
      | cons vector rest =>
        cases vector with
        | vec elementChecked elements =>
          exact .mapValues (by simpa only [checkTy] using checked) function elements (by simp) continuation

private theorem subst_callbackResult (op : VecScan) (σ : Nat → CoreType) (b : CoreType) :
    substTy σ (op.callbackResult b) = op.callbackResult (substTy σ b) := by
  cases op <;> simp [VecScan.callbackResult, substTy]

private theorem subst_scanResult (op : VecScan) (σ : Nat → CoreType) (a b : CoreType) :
    substTy σ (op.resultType a b) = op.resultType (substTy σ a) (substTy σ b) := by
  cases op <;> simp [VecScan.resultType, substTy]

theorem preservation_scanStart {op : VecScan}
    (typed : HasTypeState T G (.primitive op.name [f, .vec values] k) ty) :
    HasTypeState T G (.scanValues op f values [] k) ty := by
  cases typed with
  | primitive call continuation =>
    let vars : List Nat := match op with | .filterMap => [0, 1] | _ => [0]
    obtain ⟨args, _, _, resultEq, checked, valuesTyped⟩ :=
      TypedPrimitiveCall_signature (vars := vars)
        (inputs := [.fun (.var 0) (op.callbackResult (.var 1)), .vec (.var 0)])
        (output := op.resultType (.var 0) (.var 1))
        (by cases op <;> rfl) (by cases op <;> rfl) call
    simp only [List.map_cons, List.map_nil, substTy, subst_callbackResult, subst_scanResult]
      at resultEq valuesTyped
    rw [resultEq] at checked continuation
    cases valuesTyped with
    | cons function rest => cases rest with
      | cons vector _ => cases vector with
        | vec _ inputs =>
          exact .scanValues ⟨checked, function, inputs, by simp⟩ continuation

theorem preservation_scanNext
    (typed : HasTypeState T G (.scanValues op f (value :: remaining) done k) ty) :
    HasTypeState T G (.apply f value (.scannedElement op f value remaining done :: k)) ty := by
  cases typed with
  | scanValues scan cont =>
    have valueTyped := scan.inputs value (by simp)
    exact .apply scan.function valueTyped
      (.cons (.scannedElement { scan with inputs := fun v mem => scan.inputs v (by simp [mem]) }
        valueTyped) cont)

theorem preservation_scanDone (wf : WellFormedTypes T) {op : VecScan}
    (typed : HasTypeState T G (.scanValues op f [] done k) ty) :
    HasTypeState T G (.returnValue (op.finish done) k) ty := by
  cases typed with
  | scanValues scan cont =>
    apply HasTypeState.returnValue _ cont
    cases op with
    | filter | filterMap =>
      exact .vec (by simpa [VecScan.resultType, checkTy] using scan.resultChecked) (fun v mem => scan.outputs v (by simpa using mem))
    | any | all => exact .lit
    | find => exact optionNone_typed wf scan.resultChecked

private theorem TypedScan.keep (scan : TypedScan T G vs op f remaining done a b)
    (typed : HasTypeVal T G vs v (op.outputElement a b)) :
    TypedScan T G vs op f remaining (v :: done) a b := by
  refine { scan with outputs := ?_ }
  intro x mem
  rcases List.mem_cons.mp mem with rfl | rest
  · exact typed
  · exact scan.outputs x rest

theorem progress_scanValues (op : VecScan) (f : RuntimeValue) (remaining done : List RuntimeValue)
    (k : List Frame) : ∃ next, MachineStep G (.scanValues op f remaining done k) next := by
  cases remaining with
  | nil => exact ⟨_, .scanDone⟩
  | cons value rest => exact ⟨_, .scanNext⟩

theorem progress_scanReady (wf : WellFormedTypes T) {op : VecScan}
    (typed : HasTypeVal T G vs reply (op.callbackResult b)) :
    ∃ next, MachineStep generation (.returnValue reply (.scannedElement op f element remaining done :: k)) next := by
  cases op with
  | filterMap =>
    rcases HasTypeVal_option_canonical wf typed with rfl | ⟨v, rfl, _⟩
    · exact ⟨_, .scanReady .filterNone⟩
    · exact ⟨_, .scanReady .filterSome⟩
  | filter | any | all | find =>
    obtain ⟨v, rfl⟩ := HasTypeVal_bool_canonical typed
    first
    | exact ⟨_, .scanReady (.filter v)⟩
    | exact ⟨_, .scanReady (.any v)⟩
    | exact ⟨_, .scanReady (.all v)⟩
    | exact ⟨_, .scanReady (.find v)⟩

theorem preservation_scanReady (wf : WellFormedTypes T)
    (typed : HasTypeState T G (.returnValue reply (.scannedElement op f element remaining done :: k)) ty)
    (response : ScanResponse f element remaining done k op reply next) :
    HasTypeState T G next ty := by
  cases typed with
  | returnValue replyTyped continuation =>
    cases continuation with
    | cons frame rest => cases frame with
      | scannedElement scan elementTyped =>
        cases response with
        | filter keep =>
          cases keep with
          | false => exact .scanValues scan rest
          | true => exact .scanValues (scan.keep elementTyped) rest
        | filterNone => exact .scanValues scan rest
        | filterSome =>
          rcases HasTypeVal_option_canonical wf replyTyped with impossible | ⟨v, same, vTyped⟩
          · cases impossible
          · cases same
            exact .scanValues (scan.keep vTyped) rest
        | any found => cases found with
          | false => exact .scanValues scan rest
          | true => exact .returnValue .lit rest
        | all holds => cases holds with
          | false => exact .returnValue .lit rest
          | true => exact .scanValues scan rest
        | find found => cases found with
          | false => exact .scanValues scan rest
          | true => exact .returnValue (optionSome_typed wf scan.resultChecked elementTyped) rest

theorem preservation_foldStart
    (typed : HasTypeState T G (.primitive "vec-fold" [f, accumulator, .vec values] k) ty) :
    HasTypeState T G (.foldValues f accumulator values k) ty := by
  cases typed with
  | primitive call continuation =>
    obtain ⟨args, _, _, resultEq, _, valuesTyped⟩ :=
      TypedPrimitiveCall_signature (vars := [0, 1])
        (inputs := [.fun (.var 1) (.fun (.var 0) (.var 1)), .var 1, .vec (.var 0)]) (output := .var 1)
        (by rfl) (by rfl) call
    simp only [List.map_cons, List.map_nil, substTy] at resultEq valuesTyped
    cases resultEq
    cases valuesTyped with
    | cons function rest => cases rest with
      | cons accumulatorTyped rest => cases rest with
        | cons vector rest =>
          cases vector with
          | vec elementChecked elements => exact .foldValues function accumulatorTyped elements continuation

theorem preservation_generateStart
    (typed : HasTypeState T G (.primitive "vec-from-fn" [.lit (.int count), f] k) ty) :
    HasTypeState T G (.generateValues f 0 count.toNat [] k) ty := by
  cases typed with
  | primitive call continuation =>
    obtain ⟨args, _, _, resultEq, checked, valuesTyped⟩ :=
      TypedPrimitiveCall_signature (vars := [0])
        (inputs := [.prim .int, .fun (.prim .int) (.var 0)]) (output := .vec (.var 0))
        (by rfl) (by rfl) call
    simp only [List.map_cons, List.map_nil, substTy] at resultEq valuesTyped
    cases resultEq
    cases valuesTyped with
    | cons countTyped rest => cases rest with
      | cons function rest =>
        exact .generateValues (by simpa only [checkTy] using checked) function (by omega) (by simp) continuation

/-- A leaf primitive's checked ABI result reuses the existing continuation. -/
theorem preservation_primitiveValue
    (wellTyped : WellTypedGeneration T generation)
    (typed : HasTypeState T generation (.primitive op args k) ty)
    (step : PrimStep op args (.val value)) :
    HasTypeState T generation (.returnValue value k) ty := by
  cases typed with
  | primitive call continuation =>
    exact .returnValue (primStep_preservation wellTyped.1 call step) continuation

end GneissCore
