import GneissCore.StateTyping

set_option linter.unusedSimpArgs false
namespace GneissCore

theorem lookup_mapped_schemes {generation : GenTable}
    (found : lookup name generation.schemes = some scheme) :
    ∃ entry, lookup name generation.entries = some entry ∧ entry.scheme = scheme := by
  have h : ∃ pair, generation.entries.find? (fun p => p.1 == name) = some pair ∧ pair.2.scheme = scheme := by
    simpa [GenTable.schemes, lookup, List.find?_map, Function.comp_def] using found
  obtain ⟨⟨key, entry⟩, pairFound, schemeEq⟩ := h
  exact ⟨entry, by simp [lookup, pairFound], schemeEq⟩

theorem semCtorScheme_layout {id : CtorId}
    (found : semCtorScheme T id = .ok scheme) :
    ∃ decl ctor, typeDecl T id.ty = some decl ∧
      decl.ctors.find? (fun c => c.id == id) = some ctor ∧
      scheme = ⟨decl.params, arrows ctor.fields (.adt id.ty (decl.params.map CoreType.var))⟩ := by
  simp only [semCtorScheme, bind, Except.bind] at found
  cases declFound : typeDecl T id.ty with
  | none => simp [declFound, Option.toExcept] at found
  | some decl =>
    simp only [declFound, Option.toExcept] at found
    cases ctorFound : decl.ctors.find? (fun c => c.id == id) with
    | none => simp [ctorFound, Option.toExcept] at found
    | some ctor =>
      simp only [ctorFound, Option.toExcept, pure, Except.pure, Except.ok.injEq] at found
      exact ⟨decl, ctor, rfl, ctorFound, found.symm⟩

theorem arrows_function_prefix_lt
    (equal : arrows xs (.fun a b) = arrows ys (.adt nominal args)) : xs.length < ys.length := by
  induction xs generalizing ys with
  | nil => cases ys with
    | nil => cases equal
    | cons _ _ => simp
  | cons x xs ih => cases ys with
    | nil => cases equal
    | cons y ys =>
      have tail := (CoreType.fun.inj equal).2
      simpa using ih tail

theorem arrows_nominal_length {id : TypeId}
    (equal : arrows xs (.adt id args) = arrows ys (.adt other otherArgs)) :
    xs.length = ys.length := by
  induction xs generalizing ys with
  | nil => cases ys with
    | nil => rfl
    | cons _ _ => cases equal
  | cons x xs ih => cases ys with
    | nil => cases equal
    | cons y ys => simpa using ih (CoreType.fun.inj equal).2

theorem typed_constructor_partial_arity {id : CtorId}
    (typed : HasTypeVal T G vs (.ctor id values) (.fun a b)) :
    ∃ arity, constructorArity T id = some arity ∧ values.length < arity := by
  cases typed with
  | ctor scheme inst count fields =>
    obtain ⟨decl, ctor, declFound, ctorFound, rfl⟩ := semCtorScheme_layout scheme
    refine ⟨ctor.fields.length, ?_, ?_⟩
    · simp [constructorArity, declFound, ctorFound]
    · have shape := (semInstantiate_spec.mp inst).2.2.2
      rw [substTy_arrows] at shape
      simp only [substTy] at shape
      have length := arrows_function_prefix_lt shape
      simpa [count, List.length_map] using length

theorem typed_constructor_full_arity {id : CtorId}
    (typed : HasTypeVal T G vs (.adt id values) (.adt id.ty args)) :
    constructorArity T id = some values.length := by
  cases typed with
  | adt scheme inst count fields =>
    obtain ⟨decl, ctor, declFound, ctorFound, rfl⟩ := semCtorScheme_layout scheme
    have shape := (semInstantiate_spec.mp inst).2.2.2
    rw [substTy_arrows] at shape
    simp only [substTy] at shape
    have length := arrows_nominal_length shape
    have equal : values.length = ctor.fields.length := by simpa [count] using length
    simp [constructorArity, declFound, ctorFound, equal]

theorem typed_recursive_body
    (typed : HasTypeVal T G vs (.recClosure selected group captures) (.fun a b)) :
    ∃ param body, recursiveBody group selected = some (.lam param body) := by
  cases typed with
  | recClosure closed code lambdas unique fresh total capturesTyped member ident ty =>
    unfold recursiveBody
    rename_i locals bindings binding
    cases found : (List.map eraseBinding bindings).find? (fun b => match b with | .mk candidate _ => candidate == selected) with
    | none =>
      have absent := List.find?_eq_none.mp found (eraseBinding binding) (List.mem_map.mpr ⟨binding, member, rfl⟩)
      cases binding
      simp [eraseBinding, CoreRecBinding.id] at ident absent
      simp [ident] at absent
    | some chosen =>
      obtain ⟨source, sourceMem, sourceEq⟩ := List.mem_map.mp (List.mem_of_find?_eq_some found)
      obtain ⟨param, input, body, rhsEq⟩ := lambdas source sourceMem
      cases source with
      | mk localId sourceTy rhs =>
        simp only [CoreRecBinding.rhs] at rhsEq
        subst rhs
        subst chosen
        exact ⟨param, erase body, by simp [eraseBinding, erase]⟩

theorem apply_progress (wellTyped : WellTypedGeneration T generation)
    (typed : HasTypeVal T generation.schemes vs function (.fun a b)) :
    ∃ next, MachineStep generation (.apply function argument continuation) next := by
  cases function with
  | lit literal => cases literal <;> cases typed
  | globalVal name =>
    cases typed with
    | globalVal found inst =>
      obtain ⟨entry, entryFound, _⟩ := lookup_mapped_schemes found
      exact ⟨_, .applyGlobal entryFound⟩
  | closure param body captures => exact ⟨_, .applyClosure⟩
  | recClosure selected group captures =>
    obtain ⟨param, body, found⟩ := typed_recursive_body typed
    exact ⟨_, .applyRecursive found⟩
  | ctor ctorId args =>
    obtain ⟨arity, found, underfull⟩ := typed_constructor_partial_arity typed
    rw [← wellTyped.2.1] at found
    by_cases full : arity = args.length + 1
    · exact ⟨_, .applyConstructorFull (full ▸ found)⟩
    · exact ⟨_, .applyConstructorPartial found (by omega)⟩
  | prim op args =>
    cases typed with
    | prim signature inst count unsaturated fields =>
      rename_i scheme instArgs inputTypes
      have found : primitiveArity op = some (arrowArity scheme.body ) := by
        simp [primitiveArity, signature]
      have underfull : args.length < arrowArity scheme.body := by simpa [found] using unsaturated
      by_cases full : arrowArity scheme.body = args.length + 1
      · exact ⟨_, .applyPrimitiveFull (full ▸ found)⟩
      · exact ⟨_, .applyPrimitivePartial found (by omega)⟩
  | scope _ | chan _ | task _ | selectArm _ | bytes _ | adt _ _ | vec _ | intMap _ | strMap _ => cases typed

theorem eval_progress (wellTyped : WellTypedGeneration T generation)
    (typed : HasTypeCode T generation.schemes vs environment expression ty) :
    ∃ next, MachineStep generation (.eval expression environment continuation) next := by
  obtain ⟨locals, source, closed, envTyped, sourceTyped, rfl⟩ := typed
  cases sourceTyped with
  | lit => simp only [erase]; exact ⟨_, .literal⟩
  | localVar found inst =>
    simp only [erase]
    obtain ⟨value, valueFound, _⟩ := envTyped _ _ found
    exact ⟨_, .localVar valueFound⟩
  | globalVar found inst =>
    simp only [erase]
    obtain ⟨entry, entryFound, _⟩ := lookup_mapped_schemes found
    cases hf : isFunctionType entry.scheme.body with
    | true => exact ⟨_, .globalFunction entryFound hf⟩
    | false => exact ⟨_, .globalConstant entryFound hf⟩
  | ctor scheme inst =>
    rename_i sourceScheme instArgs ctorId
    simp only [erase]
    obtain ⟨decl, ctor, declFound, ctorFound, schemeEq⟩ := semCtorScheme_layout scheme
    have arity : constructorArity generation.types ctorId = some ctor.fields.length := by
      simp [wellTyped.2.1, constructorArity, declFound, ctorFound]
    cases count : ctor.fields.length with
    | zero => exact ⟨_, .constructorNullary (by simpa [count] using arity)⟩
    | succ n => exact ⟨_, .constructorFunction (by simpa [count] using arity)⟩
  | prim signature inst =>
    rename_i op scheme args
    simp only [erase]
    have arity : primitiveArity op = some (arrowArity scheme.body) := by simp [primitiveArity, signature]
    cases count : arrowArity scheme.body with
    | zero => exact ⟨_, .primitiveNullary (by simpa [count] using arity)⟩
    | succ n => exact ⟨_, .primitiveFunction (by simpa [count] using arity)⟩
  | lam => simp only [erase]; exact ⟨_, .lambda⟩
  | app => simp only [erase]; exact ⟨_, .application⟩
  | letExpr => simp only [erase]; exact ⟨_, .letExpr⟩
  | letRec => simp only [erase]; exact ⟨_, .letRec⟩
  | ifExpr => simp only [erase]; exact ⟨_, .conditional⟩
  | @caseExpr _ _ _ _ _ _ fallback _ _ _ _ _ _ _ =>
    cases fallback <;> simp only [erase] <;> exact ⟨_, .caseExpr⟩
  | vecLit => simp only [erase]; exact ⟨_, .vectorLiteral⟩

end GneissCore
