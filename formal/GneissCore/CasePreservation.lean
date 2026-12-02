import GneissCore.ApplicationPreservation

namespace GneissCore

private def bindField (T : TypeEnv) (vs : List Nat) (σ : Nat → CoreType)
    (locals : Locals) (entry : (LocalId × CoreType) × CoreType) : Except String Locals := do
  checkTy T vs entry.1.2
  require (entry.1.2 == substTy σ entry.2) "Core type mismatch"
  bindLocal locals entry.1.1 (.mono entry.1.2)

private theorem bind_fields_typed {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {σ : Nat → CoreType} {binders : List (LocalId × CoreType)} {fields : List CoreType}
    {values : List RuntimeValue} {locals inner : Locals} {env : RuntimeEnv}
    (count : binders.length = fields.length)
    (typed : HasTypeValues T G vs values (fields.map (substTy σ)))
    (run : (binders.zip fields).foldlM (bindField T vs σ) locals = .ok inner)
    (closed : LocalsClosed vs locals) (environment : HasTypeEnv T G vs env locals) :
    LocalsClosed vs inner ∧ HasTypeEnv T G vs
      (((binders.map Prod.fst).zip values).foldl (fun env entry => entry :: env) env) inner := by
  induction binders generalizing fields values locals env with
  | nil =>
    cases fields with
    | cons _ _ => simp at count
    | nil =>
      cases typed
      simp only [List.zip_nil_left, List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at run
      subst inner
      exact ⟨closed, environment⟩
  | cons binder binders ih =>
    cases fields with
    | nil => simp at count
    | cons field fields =>
      cases typed with | cons valueTyped valuesTyped =>
        rename_i value values
        simp only [List.zip_cons_cons, List.foldlM_cons, bind, Except.bind] at run
        cases first : bindField T vs σ locals (binder, field) with
        | error message => simp only [first] at run; cases run
        | ok next =>
          simp only [first] at run
          simp only [bindField, bind, Except.bind] at first
          cases checked : checkTy T vs binder.2 with
          | error message => simp only [checked] at first; cases first
          | ok checkedUnit =>
            cases checkedUnit
            simp only [checked] at first
            cases equal : require (binder.2 == substTy σ field) "Core type mismatch" with
            | error message => simp only [equal] at first; cases first
            | ok checkedUnit =>
              cases checkedUnit
              have same : binder.2 = substTy σ field := by simpa [require] using equal
              simp only [equal] at first
              have nextClosed := closed.bind (checkTy_closed _ checked) first
              have nextEnvironment : HasTypeEnv T G vs ((binder.1, value) :: env) next := by
                rw [bindLocal_result first]
                exact environment.cons (scheme := .mono binder.2) (same.symm ▸ valueTyped)
              simpa only [List.map_cons, List.zip_cons_cons, List.foldl_cons] using
                ih (by simpa using count) valuesTyped run nextClosed nextEnvironment

private theorem matched_arm_typed {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {value : RuntimeValue} {a b : CoreType} {arm : CoreCaseArm}
    {locals inner : Locals} {env captured : RuntimeEnv} {body : ErasedExpr}
    (typed : HasTypeVal T G vs value a)
    (closed : LocalsClosed vs locals) (environment : HasTypeEnv T G vs env locals)
    (checked : semArmLocals T vs locals a arm = .ok inner)
    (bodyTyped : HasType T G inner vs (armBody arm) b)
    (matched : matchArm value env (eraseArm arm) = some (body, captured)) :
    HasTypeCode T G vs captured body b := by
  cases arm with
  | lit expected source =>
    have same : locals = inner := by
      simp only [semArmLocals, bind, Except.bind] at checked
      cases gate : require (expected.ty == a) "Core type mismatch" with
      | error message => simp only [gate] at checked; cases checked
      | ok checkedUnit => simpa only [gate, pure, Except.pure, Except.ok.injEq] using checked
    subst inner
    cases value <;> simp only [eraseArm, matchArm] at matched <;> try contradiction
    split at matched
    · cases matched
      exact ⟨locals, source, closed, environment, bodyTyped, rfl⟩
    · contradiction
  | ctor id binders source =>
    cases value <;> simp only [eraseArm, matchArm] at matched <;> try contradiction
    rename_i actual values
    split at matched
    · rename_i matching
      have identity : actual = id ∧ binders.length = values.length := by simpa using matching
      obtain ⟨rfl, matchCount⟩ := identity
      cases matched
      cases typed with
      | adt schemeFound inst count fieldsTyped =>
        rename_i scheme args inputs
        obtain ⟨decl, ctor, declFound, ctorFound, rfl⟩ := semCtorScheme_layout schemeFound
        have shape := (semInstantiate_spec.mp inst).2.2.2
        rw [substTy_arrows] at shape
        simp only [substTy] at shape
        have lengths := arrows_nominal_length shape
        have inputEq := (arrows_injective_of_length lengths shape).1
        have binderCount : binders.length = ctor.fields.length := by
          have lengthEq := congrArg List.length inputEq
          simp only [List.length_map] at lengthEq
          omega
        have checkedFold :
            (binders.zip ctor.fields).foldlM
              (bindField T vs (substOfList (decl.params.zip args))) locals = .ok inner := by
          unfold bindField
          simpa [semArmLocals, declFound, ctorFound, binderCount, require, TypeScheme.mono,
            bind, Except.bind, Option.toExcept] using checked
        have typedValues := HasTypeValues_of_zip count fieldsTyped
        rw [inputEq] at typedValues
        obtain ⟨innerClosed, innerEnvironment⟩ :=
          bind_fields_typed binderCount typedValues checkedFold closed environment
        exact ⟨inner, source, innerClosed, innerEnvironment, bodyTyped, rfl⟩
    · contradiction

private theorem selected_source_arm {arms : List CoreCaseArm}
    (selected : selectArm value env (arms.map eraseArm) = some result) :
    ∃ arm ∈ arms, matchArm value env (eraseArm arm) = some result := by
  induction arms with
  | nil => simp [selectArm] at selected
  | cons arm arms ih =>
    simp only [List.map_cons, selectArm] at selected
    cases matched : matchArm value env (eraseArm arm) with
    | none =>
      obtain ⟨source, member, found⟩ := ih (by simpa only [matched] using selected)
      exact ⟨source, List.mem_cons_of_mem _ member, found⟩
    | some output =>
      have equal : output = result := by simpa only [matched, Option.some.injEq] using selected
      exact ⟨arm, List.mem_cons_self, equal ▸ matched⟩

/-- Selected constructor fields rebuild the source-checked local environment in
    declared order; literal arms retain the original environment. -/
theorem preservation_caseSelected
    (typed : HasTypeState T generation (.returnValue value (.caseArms arms fallback env :: k)) result)
    (selected : selectArm value env arms = some (body, inner)) :
    HasTypeState T generation (.eval body inner k) result := by
  cases typed with
  | returnValue valueTyped continuation =>
    cases continuation with
    | cons frame continuation =>
      cases frame with
      | caseArms closed environment checkInput checkOutput covered checks bodies defaults =>
        obtain ⟨arm, member, matched⟩ := selected_source_arm selected
        exact .eval (matched_arm_typed valueTyped closed environment (checks arm member)
          (bodies arm member) matched) continuation

private theorem default_frame_code
    (frame : HasTypeFrame T G (.caseArms arms fallback env) src a dst b)
    (found : fallback = some body) : HasTypeCode T G dst env body b := by
  cases frame with
  | caseArms closed environment checkInput checkOutput covered checks bodies defaults =>
    obtain ⟨source, sourceFound, sourceEq⟩ := Option.map_eq_some_iff.mp found
    exact ⟨_, source, closed, environment, defaults source sourceFound, sourceEq⟩

/-- A default arm executes in the unchanged lexical environment. -/
theorem preservation_caseDefault
    (typed : HasTypeState T generation (.returnValue value (.caseArms arms (some body) env :: k)) result) :
    HasTypeState T generation (.eval body env k) result := by
  cases typed with
  | returnValue valueTyped continuation =>
    cases continuation with
    | cons frame continuation =>
      exact .eval (default_frame_code frame rfl) continuation

end GneissCore
