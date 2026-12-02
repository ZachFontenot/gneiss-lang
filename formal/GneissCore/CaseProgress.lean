import GneissCore.MachineProgress

namespace GneissCore

private def scanArms (arms : List CoreCaseArm) (state : List CtorId × List Literal) :
    Except String (List CtorId × List Literal) :=
  forIn arms state fun arm state => match arm with
  | .ctor id _ _ => do
    require (!state.1.contains id) "duplicate Core constructor arm"
    pure (.yield (id :: state.1, state.2))
  | .lit lit _ => do
    require (!state.2.contains lit) "duplicate Core literal arm"
    pure (.yield (state.1, lit :: state.2))

private theorem scanArms_spec {arms : List CoreCaseArm} {ctors resultC : List CtorId}
    {lits resultL : List Literal}
    (uniqueC : ctors.Nodup) (uniqueL : lits.Nodup)
    (scanned : scanArms arms (ctors, lits) = .ok (resultC, resultL)) :
    resultC.Nodup ∧ resultL.Nodup ∧
      (∀ id, id ∈ resultC ↔ id ∈ ctors ∨ ∃ binders body, .ctor id binders body ∈ arms) ∧
      (∀ lit, lit ∈ resultL ↔ lit ∈ lits ∨ ∃ body, .lit lit body ∈ arms) := by
  induction arms generalizing ctors lits with
  | nil =>
    simp only [scanArms, List.forIn_nil] at scanned
    obtain ⟨rfl, rfl⟩ := scanned
    exact ⟨uniqueC, uniqueL, by simp, by simp⟩
  | cons arm arms ih =>
    cases arm with
    | ctor id binders body =>
      simp only [scanArms, List.forIn_cons, bind, Except.bind] at scanned
      cases allowed : require (!ctors.contains id) "duplicate Core constructor arm" with
      | error message => simp only [allowed] at scanned; cases scanned
      | ok value =>
        cases value
        have fresh : id ∉ ctors := by simpa [require] using allowed
        have tail : scanArms arms (id :: ctors, lits) = .ok (resultC, resultL) := by
          simpa only [scanArms, allowed, pure, Except.pure, bind, Except.bind] using scanned
        obtain ⟨uc, ul, mc, ml⟩ := ih (List.nodup_cons.mpr ⟨fresh, uniqueC⟩) uniqueL tail
        refine ⟨uc, ul, ?_, ?_⟩
        · intro target
          simpa [List.mem_cons, exists_or, or_assoc, or_left_comm, or_comm] using mc target
        · intro target
          simpa using ml target
    | lit lit body =>
      simp only [scanArms, List.forIn_cons, bind, Except.bind] at scanned
      cases allowed : require (!lits.contains lit) "duplicate Core literal arm" with
      | error message => simp only [allowed] at scanned; cases scanned
      | ok value =>
        cases value
        have fresh : lit ∉ lits := by simpa [require] using allowed
        have tail : scanArms arms (ctors, lit :: lits) = .ok (resultC, resultL) := by
          simpa only [scanArms, allowed, pure, Except.pure, bind, Except.bind] using scanned
        obtain ⟨uc, ul, mc, ml⟩ := ih uniqueC (List.nodup_cons.mpr ⟨fresh, uniqueL⟩) tail
        refine ⟨uc, ul, ?_, ?_⟩
        · intro target
          simpa using mc target
        · intro target
          simpa [List.mem_cons, exists_or, or_assoc, or_left_comm, or_comm] using ml target

private theorem subset_reverse {α : Type} [DecidableEq α] {xs ys : List α}
    (unique : xs.Nodup) (subset : xs ⊆ ys) (count : xs.length = ys.length) : ys ⊆ xs := by
  intro x member
  apply Classical.byContradiction
  intro absent
  have smaller : xs ⊆ ys.erase x := by
    intro y present
    exact (List.mem_erase_of_ne (by intro eq; subst y; exact absent present)).mpr (subset present)
  have bound := unique.length_le_of_subset smaller
  have erased : (ys.erase x).length = ys.length - 1 := by rw [List.length_erase]; simp [member]
  have positive := List.length_pos_of_mem member
  omega

private theorem selected_of_member {arm : ErasedCaseArm} {arms : List ErasedCaseArm}
    (member : arm ∈ arms) (matched : matchArm value env arm = some result) :
    ∃ selected, selectArm value env arms = some selected := by
  induction arms with
  | nil => cases member
  | cons head tail ih =>
    simp only [selectArm]
    cases found : matchArm value env head with
    | some selected => exact ⟨selected, rfl⟩
    | none =>
      rcases List.mem_cons.mp member with rfl | member
      · rw [found] at matched; cases matched
      · exact ih member

private theorem checked_ctor_arm {id : CtorId}
    (checked : semArmLocals T vs locals (.adt nominal args) (.ctor id binders body) = .ok inner) :
    nominal = id.ty ∧ ∃ decl ctor,
      typeDecl T nominal = some decl ∧
      decl.ctors.find? (fun c => c.id == id) = some ctor ∧ binders.length = ctor.fields.length := by
  simp only [semArmLocals, bind, Except.bind] at checked
  cases gate : require (nominal == id.ty) "wrong Core constructor arm" with
  | error message => simp only [gate] at checked; cases checked
  | ok checkedUnit =>
    cases checkedUnit
    have nominalEq : nominal = id.ty := by simpa [require] using gate
    simp only [gate] at checked
    cases declFound : typeDecl T nominal with
    | none => simp [declFound, Option.toExcept] at checked
    | some decl =>
      simp only [declFound, Option.toExcept] at checked
      cases ctorFound : decl.ctors.find? (fun c => c.id == id) with
      | none => simp [ctorFound] at checked
      | some ctor =>
        simp only [ctorFound] at checked
        cases gateCount : require (binders.length == ctor.fields.length) "Core case field count mismatch" with
        | error message => simp only [gateCount] at checked; cases checked
        | ok checkedUnit =>
          cases checkedUnit
          exact ⟨nominalEq, decl, ctor, rfl, ctorFound, by simpa [require] using gateCount⟩

theorem case_select_progress {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {value : RuntimeValue} {a : CoreType} {arms : List CoreCaseArm}
    {fallback : Option CoreExpr} {locals : Locals} (env : RuntimeEnv)
    (typed : HasTypeVal T G vs value a)
    (covered : exhaustive T a arms fallback = .ok ())
    (armChecks : ∀ arm ∈ arms, semArmLocals T vs locals a arm = .ok (semArmEnv T vs locals a arm)) :
    (∃ selected, selectArm value env (arms.map eraseArm) = some selected) ∨ fallback.isSome := by
  cases fallback with
  | some body => exact Or.inr rfl
  | none =>
    apply Or.inl
    unfold exhaustive at covered
    change (scanArms arms ([], []) >>= _) = .ok () at covered
    cases scanned : scanArms arms ([], []) with
    | error message => simp only [scanned, bind, Except.bind] at covered; cases covered
    | ok state =>
      obtain ⟨ctors, lits⟩ := state
      simp only [scanned, bind, Except.bind] at covered
      obtain ⟨uniqueC, _, ctorMembers, litMembers⟩ := scanArms_spec (by simp) (by simp) scanned
      simp only [List.not_mem_nil, false_or] at ctorMembers litMembers
      have valueTyped := typed
      cases typed <;> try { simp at covered }
      case lit literal =>
        have member : literal ∈ lits := by
          cases literal <;> simp [Literal.ty, require, pure, Except.pure] at covered ⊢
          case bool value => cases value <;> simp_all
          case unit => exact covered
        obtain ⟨body, armMember⟩ := (litMembers literal).mp member
        apply selected_of_member (result := (erase body, env))
          (List.mem_map.mpr ⟨.lit literal body, armMember, rfl⟩)
        simp [eraseArm, matchArm]
      case adt scheme args inputTypes values id schemeFound inst count fields =>
        obtain ⟨decl, ctor, declFound, ctorFound, _⟩ := semCtorScheme_layout schemeFound
        have total : ctors.length = decl.ctors.length := by
          simpa [declFound, Option.toExcept, require, pure, Except.pure] using covered
        have subset : ctors ⊆ decl.ctors.map CoreCtorDecl.id := by
          intro candidate member
          obtain ⟨binders, body, armMember⟩ := (ctorMembers candidate).mp member
          obtain ⟨_, otherDecl, otherCtor, otherFound, otherCtorFound, _⟩ :=
            checked_ctor_arm (armChecks _ armMember)
          have sameDecl : otherDecl = decl := Option.some.inj (otherFound.symm.trans declFound)
          subst otherDecl
          exact List.mem_map.mpr ⟨otherCtor, List.mem_of_find?_eq_some otherCtorFound,
            by simpa using List.find?_some otherCtorFound⟩
        have actualMember : id ∈ decl.ctors.map CoreCtorDecl.id :=
          List.mem_map.mpr ⟨ctor, List.mem_of_find?_eq_some ctorFound,
            by simpa using List.find?_some ctorFound⟩
        have present := subset_reverse uniqueC subset (by simpa using total) actualMember
        obtain ⟨binders, body, armMember⟩ := (ctorMembers id).mp present
        obtain ⟨_, armDecl, armCtor, armDeclFound, armCtorFound, armCount⟩ :=
          checked_ctor_arm (armChecks _ armMember)
        have runtimeCount := typed_constructor_full_arity valueTyped
        have armArity : constructorArity T id = some binders.length := by
          simp [constructorArity, armDeclFound, armCtorFound, armCount]
        have sameCount : binders.length = values.length := Option.some.inj (armArity.symm.trans runtimeCount)
        apply selected_of_member
          (result := (erase body, ((binders.map Prod.fst).zip values).foldl (fun env entry => entry :: env) env))
          (List.mem_map.mpr ⟨.ctor id binders body, armMember, rfl⟩)
        simp [eraseArm, matchArm, sameCount]

/-- An exhaustive checked case either selects a tag/arity-correct arm or takes
    the source default. No runtime type-error trap is introduced. -/
theorem case_frame_progress {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {value : RuntimeValue} {a : CoreType} {arms : List CoreCaseArm}
    {fallback : Option CoreExpr} {locals : Locals}
    (generation : GenTable) (env : RuntimeEnv) (k : List Frame)
    (typed : HasTypeVal T G vs value a)
    (covered : exhaustive T a arms fallback = .ok ())
    (armChecks : ∀ arm ∈ arms, semArmLocals T vs locals a arm = .ok (semArmEnv T vs locals a arm)) :
    ∃ next, MachineStep generation
      (.returnValue value (.caseArms (arms.map eraseArm) (fallback.map erase) env :: k)) next := by
  cases selected : selectArm value env (arms.map eraseArm) with
  | some result =>
    obtain ⟨body, inner⟩ := result
    exact ⟨_, .caseSelected selected⟩
  | none =>
    rcases case_select_progress env typed covered armChecks with ⟨result, found⟩ | present
    · rw [selected] at found; cases found
    · cases fallback with
      | none => cases present
      | some body => exact ⟨_, .caseDefault selected⟩

end GneissCore
