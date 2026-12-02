import GneissCore.MachineProgress
import GneissCore.ValueSubstitution

namespace GneissCore

theorem WellFormedTypes.wellScoped (valid : WellFormedTypes T) : WellScopedTypeEnv T := by
  intro nominal decl found ctor ctorMem field fieldMem
  have member : decl ∈ T := List.mem_of_find?_eq_some found
  exact checkTy_closed _ ((valid.2.1 decl member).2.2.2 ctor ctorMem |>.2 field fieldMem)

theorem WellTypedGeneration.globals_closed (valid : WellTypedGeneration T generation)
    (found : lookup name generation.schemes = some scheme) : TyClosedIn scheme.vars scheme.body := by
  obtain ⟨entry, entryFound, rfl⟩ := lookup_mapped_schemes found
  exact checkTy_closed _ (valid.2.2 name entry entryFound).2.1

/-- Generic capture typing is stable under extending the local value table. -/
theorem HasTypeEnv.cons (environmentTyped : HasTypeEnv T G vs environment locals)
    (valueTyped : HasTypeVal T G (scheme.vars ++ vs) value scheme.body) :
    HasTypeEnv T G vs ((localId, value) :: environment) ((localId, scheme) :: locals) := by
  intro query foundScheme found
  by_cases same : localId == query
  · simp [lookup, same] at found
    subst foundScheme
    exact ⟨value, by simp [lookup, same], valueTyped⟩
  · simp only [lookup, List.find?_cons, same] at found
    obtain ⟨captured, capturedFound, capturedTyped⟩ := environmentTyped query foundScheme found
    exact ⟨captured, by simpa only [lookup, List.find?_cons, same] using capturedFound, capturedTyped⟩

/-- Applying a pinned closure restores its checked lexical environment. -/
theorem preservation_applyClosure
    (typed : HasTypeState T generation (.apply (.closure param body captures) argument k) result) :
    HasTypeState T generation (.eval body ((param, argument) :: captures) k) result := by
  cases typed with
  | apply function argumentTyped continuation =>
    rename_i vs a b
    cases function with
    | closure localsClosed code total captureTyped =>
      rename_i locals source
      have envTyped : HasTypeEnv T generation.schemes vs captures locals := by
        intro localId scheme found
        obtain ⟨value, valueFound⟩ := total localId scheme found
        exact ⟨value, valueFound, captureTyped localId scheme value found valueFound⟩
      cases code with
      | lam checked bound bodyTyped =>
        apply HasTypeState.eval (a := _) (vs := _)
        · refine ⟨_, _, localsClosed.bind (checkTy_closed _ checked) bound, ?_, bodyTyped, rfl⟩
          rw [bindLocal_result bound]
          exact envTyped.cons (scheme := .mono _) argumentTyped
        · exact continuation

theorem arrows_append (inputs suffix : List CoreType) (output : CoreType) :
    arrows (inputs ++ suffix) output = arrows inputs (arrows suffix output) := by
  simp [arrows, List.foldr_append]

theorem typed_zip_snoc (count : values.length = inputs.length)
    (typed : ∀ pair ∈ values.zip inputs, HasTypeVal T G vs pair.1 pair.2)
    (argument : HasTypeVal T G vs value input) :
    ∀ pair ∈ (values ++ [value]).zip (inputs ++ [input]), HasTypeVal T G vs pair.1 pair.2 := by
  intro pair member
  rw [List.zip_append count] at member
  rcases List.mem_append.mp member with old | last
  · exact typed pair old
  · simpa using (show pair = (value, input) from by simpa using last) ▸ argument

theorem arrowArity_subst_le (σ : Nat → CoreType) (ty : CoreType) :
    arrowArity ty ≤ arrowArity (substTy σ ty) := by
  cases ty with
  | «fun» a b => simpa [substTy, arrowArity] using arrowArity_subst_le σ b
  | _ => simp [substTy, arrowArity]
termination_by sizeOf ty

theorem arrowArity_arrows (inputs : List CoreType) (output : CoreType) :
    arrowArity (arrows inputs output) = inputs.length + arrowArity output := by
  induction inputs with
  | nil => simp [arrows]
  | cons input inputs ih =>
    change 1 + arrowArity (arrows inputs output) = (inputs.length + 1) + arrowArity output
    rw [ih]
    omega

theorem fun_of_arrowArity_pos (positive : 0 < arrowArity ty) :
    ∃ a b, ty = .fun a b := by
  cases ty <;> simp_all [arrowArity]

theorem preservation_applyPrimitiveFull
    (typed : HasTypeState T generation (.apply (.prim op values) argument k) result)
    (full : primitiveArity op = some (values.length + 1)) :
    HasTypeState T generation (.primitive op (values ++ [argument]) k) result := by
  cases typed with
  | apply function argumentTyped continuation =>
    cases function with
    | prim signature inst count unsaturated fields =>
      rename_i scheme args inputs
      apply HasTypeState.primitive (k := k) (vs := _) _ continuation
      refine ⟨scheme, args, inputs ++ [_], signature, ?_, ?_, ?_, typed_zip_snoc count fields argumentTyped⟩
      · simpa [arrows, List.foldr_append] using inst
      · simpa using count
      · simp [full]

theorem preservation_applyPrimitivePartial
    (typed : HasTypeState T generation (.apply (.prim op values) argument k) result)
    (found : primitiveArity op = some arity) (underfull : values.length + 1 < arity) :
    HasTypeState T generation (.returnValue (.prim op (values ++ [argument])) k) result := by
  cases typed with
  | apply function argumentTyped continuation =>
    rename_i vs a b
    cases function with
    | prim signature inst count unsaturated fields =>
      rename_i scheme args inputs
      have declared : arity = arrowArity scheme.body := by simpa [primitiveArity, signature] using found.symm
      have shape := (semInstantiate_spec.mp inst).2.2.2
      have more := arrowArity_subst_le (substOfList (scheme.vars.zip args)) scheme.body
      rw [← shape, arrowArity_arrows] at more
      have positive : 0 < arrowArity b := by simp only [arrowArity] at more; omega
      obtain ⟨c, d, rfl⟩ := fun_of_arrowArity_pos positive
      apply HasTypeState.returnValue (k := k) _ continuation
      apply HasTypeVal.prim signature (args := args) (inputTypes := inputs ++ [a])
      · simpa [arrows, List.foldr_append] using inst
      · simpa using count
      · simpa [found] using underfull
      · exact typed_zip_snoc count fields argumentTyped

theorem substOfList_zip_self {params : List Nat} {args : List CoreType} (unique : params.Nodup) (count : params.length = args.length) :
    params.map (substOfList (params.zip args)) = args := by
  induction params generalizing args with
  | nil => cases args <;> simp_all
  | cons param params ih =>
    cases args with
    | nil => simp at count
    | cons arg args =>
      have tailUnique := (List.nodup_cons.mp unique).2
      have absent := (List.nodup_cons.mp unique).1
      simp only [List.zip_cons_cons, List.map_cons]
      congr 1
      · simp [substOfList]
      · calc
          params.map (substOfList ((param, arg) :: params.zip args)) =
              params.map (substOfList (params.zip args)) := by
            apply List.map_congr_left
            intro v member
            have different : (v == param) = false := by
              apply beq_eq_false_iff_ne.mpr
              intro equal
              exact absent (equal ▸ member)
            simp only [substOfList, List.lookup, different]
          _ = args := ih tailUnique (by simpa using count)

theorem semCtorScheme_instantiated {ctorId : CtorId}
    (valid : WellFormedTypes T) (schemeFound : semCtorScheme T ctorId = .ok scheme)
    (inst : semInstantiate T vs scheme args = .ok ty) :
    ∃ fields, constructorArity T ctorId = some fields.length ∧
      ty = arrows fields (.adt ctorId.ty args) := by
  obtain ⟨decl, ctor, declFound, ctorFound, rfl⟩ := semCtorScheme_layout schemeFound
  have spec := semInstantiate_spec.mp inst
  let σ := substOfList (decl.params.zip args)
  refine ⟨ctor.fields.map (substTy σ), ?_, ?_⟩
  · simp [constructorArity, declFound, ctorFound]
  · rw [spec.2.2.2, substTy_arrows]
    have unique := (valid.2.1 decl (List.mem_of_find?_eq_some declFound)).1
    have self := substOfList_zip_self unique spec.1
    simp only [σ, substTy, List.map_map, Function.comp_def, self]

theorem preservation_applyConstructorPartial {ctorId : CtorId}
    (valid : WellTypedGeneration T generation)
    (typed : HasTypeState T generation (.apply (.ctor ctorId values) argument k) result)
    (found : constructorArity generation.types ctorId = some arity)
    (underfull : values.length + 1 < arity) :
    HasTypeState T generation (.returnValue (.ctor ctorId (values ++ [argument])) k) result := by
  cases typed with
  | apply function argumentTyped continuation =>
    rename_i vs a b
    cases function with
    | ctor scheme inst count fields =>
      rename_i signature args inputs
      obtain ⟨allFields, arityFound, shape⟩ := semCtorScheme_instantiated valid.1 scheme inst
      have fieldCount : arity = allFields.length := by simpa [valid.2.1, arityFound] using found.symm
      have arrowCount := congrArg arrowArity shape
      simp only [arrowArity_arrows, arrowArity] at arrowCount
      have positive : 0 < arrowArity b := by omega
      obtain ⟨c, d, rfl⟩ := fun_of_arrowArity_pos positive
      apply HasTypeState.returnValue (k := k) _ continuation
      apply HasTypeVal.ctor scheme (args := args) (inputTypes := inputs ++ [a])
      · simpa [arrows, List.foldr_append] using inst
      · simpa using count
      · exact typed_zip_snoc count fields argumentTyped

theorem preservation_applyConstructorFull {ctorId : CtorId}
    (valid : WellTypedGeneration T generation)
    (typed : HasTypeState T generation (.apply (.ctor ctorId values) argument k) result)
    (full : constructorArity generation.types ctorId = some (values.length + 1)) :
    HasTypeState T generation (.returnValue (.adt ctorId (values ++ [argument])) k) result := by
  cases typed with
  | apply function argumentTyped continuation =>
    rename_i vs a b
    cases function with
    | ctor scheme inst count fields =>
      rename_i signature args inputs
      obtain ⟨allFields, arityFound, shape⟩ := semCtorScheme_instantiated valid.1 scheme inst
      have fieldCount : (inputs ++ [a]).length = allFields.length := by
        simpa [valid.2.1, arityFound, count] using full.symm
      have shape' : arrows (inputs ++ [a]) b = arrows allFields (.adt ctorId.ty args) := by
        simpa [arrows, List.foldr_append] using shape
      have output := (arrows_injective_of_length fieldCount shape').2
      subst b
      apply HasTypeState.returnValue (k := k) _ continuation
      apply HasTypeVal.adt scheme (args := args) (inputTypes := inputs ++ [a])
      · simpa [arrows, List.foldr_append] using inst
      · simpa using count
      · exact typed_zip_snoc count fields argumentTyped

theorem HasTypeCode.constructor {ctorId : CtorId}
    (typed : HasTypeCode T G vs environment (.ctor ctorId) ty) :
    ∃ scheme args, semCtorScheme T ctorId = .ok scheme ∧ semInstantiate T vs scheme args = .ok ty := by
  obtain ⟨locals, source, closed, environmentTyped, sourceTyped, erased⟩ := typed
  cases source <;> (try simp only [erase, ErasedExpr.ctor.injEq] at erased) <;> try cases erased
  case ctor args => cases sourceTyped with | ctor scheme inst => exact ⟨_, _, scheme, inst⟩
  case caseExpr scrutinee a b arms fallback => cases fallback <;> simp [erase] at erased

theorem HasTypeCode.primitive
    (typed : HasTypeCode T G vs environment (.prim op) ty) :
    ∃ scheme args, primSignature op = some scheme ∧ semInstantiate T vs scheme args = .ok ty := by
  obtain ⟨locals, source, closed, environmentTyped, sourceTyped, erased⟩ := typed
  cases source <;> (try simp only [erase, ErasedExpr.prim.injEq] at erased) <;> try cases erased
  case prim args => cases sourceTyped with | prim signature inst => exact ⟨_, _, signature, inst⟩
  case caseExpr scrutinee a b arms fallback => cases fallback <;> simp [erase] at erased

theorem preservation_constructorNullary {ctorId : CtorId}
    (valid : WellTypedGeneration T generation)
    (typed : HasTypeState T generation (.eval (.ctor ctorId) env k) result)
    (arity : constructorArity generation.types ctorId = some 0) :
    HasTypeState T generation (.returnValue (.adt ctorId []) k) result := by
  cases typed with
  | eval code continuation =>
    obtain ⟨scheme, args, schemeFound, inst⟩ := code.constructor
    obtain ⟨fields, fieldArity, shape⟩ := semCtorScheme_instantiated valid.1 schemeFound inst
    have empty : fields = [] := List.eq_nil_of_length_eq_zero (by simpa [valid.2.1, fieldArity] using arity)
    subst fields
    simp only [arrows, List.foldr_nil] at shape
    subst_vars
    exact .returnValue (.adt (inputTypes := []) schemeFound inst rfl (by simp)) continuation

theorem preservation_constructorFunction {ctorId : CtorId}
    (valid : WellTypedGeneration T generation)
    (typed : HasTypeState T generation (.eval (.ctor ctorId) env k) result)
    (arity : constructorArity generation.types ctorId = some (n + 1)) :
    HasTypeState T generation (.returnValue (.ctor ctorId []) k) result := by
  cases typed with
  | eval code continuation =>
    obtain ⟨scheme, args, schemeFound, inst⟩ := code.constructor
    obtain ⟨fields, fieldArity, shape⟩ := semCtorScheme_instantiated valid.1 schemeFound inst
    have count : fields.length = n + 1 := by simpa [valid.2.1, fieldArity] using arity
    cases fields with
    | nil => simp at count
    | cons field fields =>
      simp only [arrows, List.foldr_cons] at shape
      subst_vars
      exact .returnValue (.ctor (inputTypes := []) schemeFound inst rfl (by simp)) continuation

theorem preservation_primitiveNullary
    (typed : HasTypeState T generation (.eval (.prim op) env k) result)
    (arity : primitiveArity op = some 0) :
    HasTypeState T generation (.primitive op [] k) result := by
  cases typed with
  | eval code continuation =>
    obtain ⟨scheme, args, signature, inst⟩ := code.primitive
    exact .primitive ⟨scheme, args, [], signature, inst, rfl, by simp [arity], by simp⟩ continuation

theorem preservation_primitiveFunction
    (typed : HasTypeState T generation (.eval (.prim op) env k) result)
    (arity : primitiveArity op = some (n + 1)) :
    HasTypeState T generation (.returnValue (.prim op []) k) result := by
  cases typed with
  | eval code continuation =>
    rename_i vs ty
    obtain ⟨scheme, args, signature, inst⟩ := code.primitive
    have count : arrowArity scheme.body = n + 1 := by simpa [primitiveArity, signature] using arity
    have more := arrowArity_subst_le (substOfList (scheme.vars.zip args)) scheme.body
    rw [← (semInstantiate_spec.mp inst).2.2.2] at more
    obtain ⟨a, b, shape⟩ := fun_of_arrowArity_pos (ty := ty) (by omega)
    subst ty
    exact .returnValue (.prim (inputTypes := []) signature inst rfl (by simp [arity]) (by simp)) continuation

theorem GenTable.lookup_schemes (generation : GenTable) (name : DefId) :
    lookup name generation.schemes = (lookup name generation.entries).map GenEntry.scheme := by
  simp only [GenTable.schemes, lookup, List.find?_map, Option.map_map, Function.comp_def]

theorem HasTypeCode.global {name : DefId}
    (typed : HasTypeCode T G vs environment (.globalVar name) ty) :
    ∃ scheme args, lookup name G = some scheme ∧ semInstantiate T vs scheme args = .ok ty := by
  obtain ⟨locals, source, closed, environmentTyped, sourceTyped, erased⟩ := typed
  cases source <;> (try simp only [erase, ErasedExpr.globalVar.injEq] at erased) <;> try cases erased
  case globalVar args => cases sourceTyped with | globalVar found inst => exact ⟨_, _, found, inst⟩
  case caseExpr scrutinee a b arms fallback => cases fallback <;> simp [erase] at erased

theorem preservation_globalFunction {name : DefId}
    (typed : HasTypeState T generation (.eval (.globalVar name) env k) result)
    (found : lookup name generation.entries = some entry)
    (function : isFunctionType entry.scheme.body = true) :
    HasTypeState T generation (.returnValue (.globalVal name) k) result := by
  cases typed with
  | eval code continuation =>
    rename_i vs resultTy
    obtain ⟨scheme, args, schemeFound, inst⟩ := code.global
    have same : entry.scheme = scheme := by
      simpa [GenTable.lookup_schemes, found] using schemeFound
    rw [← same] at inst
    have shape := (semInstantiate_spec.mp inst).2.2.2
    have resultFunction : ∃ a b, resultTy = CoreType.fun a b := by
      cases bodyEq : entry.scheme.body <;> simp only [bodyEq, isFunctionType] at function
      all_goals try contradiction
      simp only [bodyEq, substTy] at shape
      exact ⟨_, _, shape⟩
    obtain ⟨a, b, equal⟩ := resultFunction
    rw [equal] at inst continuation
    apply HasTypeState.returnValue _ continuation
    exact .globalVal (by rw [GenTable.lookup_schemes, found]; rfl) inst

end GneissCore
