import GneissCore.Soundness
import GneissCore.ModulesElaborate

namespace GneissCore.Modules.Examples

def intOrd : ModPath := .canonical (.root "IntOrd")
def intOrdAlias : ModPath := .alias intOrd
def revIntOrd : ModPath := .canonical (.root "RevIntOrd")
def makeMap : ModPath := .canonical (.root "MakeMap")
def mapLayout : List (List CoreType) := [[.prim .int]]
def intMapKey : NominalKey := appKey makeMap intOrd "Map" 0 mapLayout
def revMapKey : NominalKey := appKey makeMap revIntOrd "Map" 0 mapLayout

/-- A finite, explicitly collision-free allocation into the real Core TypeId. -/
def mapAllocation : Allocation where
  keys := [intMapKey, revMapKey]
  allocate := fun key => if key = intMapKey then 99 else 100
  collisionFree := by
    intro a ha b hb same
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha hb
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl
    · rfl
    · simp [intMapKey, revMapKey, appKey, canonicalPath, makeMap, intOrd, revIntOrd] at same
    · simp [intMapKey, revMapKey, appKey, canonicalPath, makeMap, intOrd, revIntOrd] at same
    · rfl

theorem makeMap_alias_identity :
    mapAllocation.allocate (appKey makeMap intOrdAlias "Map" 0 mapLayout) =
      mapAllocation.allocate intMapKey :=
  applicative_alias_eq mapAllocation makeMap intOrd "Map" 0 mapLayout

theorem makeMap_distinct_orderings :
    mapAllocation.allocate intMapKey ≠ mapAllocation.allocate revMapKey := by
  apply applicative_distinct_args_ne mapAllocation makeMap intOrd revIntOrd "Map" 0 mapLayout
  · simp [mapAllocation, intMapKey]
  · simp [mapAllocation, revMapKey]
  · decide

def compareScheme : TypeScheme := .mono (.fun (.prim .int) (.fun (.prim .int) (.prim .int)))

def intConstructor : TypeConstructor := ⟨0, .prim .int⟩
def ord : Sig := .structureSig [("t", ⟨0, none, []⟩)] [("compare", compareScheme)] []
def intOrdSignature : Sig := .structureSig [("t", ⟨0, some intConstructor, []⟩)] [("compare", compareScheme)] []

theorem ord_where_int :
    ∃ refined, refineWhere ord "t" intConstructor = some refined ∧
      Exposes refined (.equation "t" intConstructor) :=
  where_refinement_preserves_eq _ _ _ _ ⟨0, none, []⟩ _ rfl rfl rfl

def abstractMap : TypeComponent := ⟨0, none, []⟩
def concreteMap : TypeComponent := ⟨0, some ⟨0, .adt 99 []⟩, ["Map"]⟩

theorem sealed_map_hides_constructors :
    (∀ representation, ¬ ExposesEquation (opaqueComponent concreteMap abstractMap) representation) ∧
    (∀ name, ¬ ExposesConstructor (opaqueComponent concreteMap abstractMap) name) :=
  opaque_sealing_hides_rep concreteMap abstractMap rfl

/-- Bind's parameterized component is a template, never a Core HKT variable. -/
def bindSignature : Sig := .structureSig [("m", ⟨1, none, []⟩)] [] []
def optionConstructor : TypeConstructor := ⟨1, .adt OPTION [.var 0]⟩

theorem bind_option_refinement :
    ∃ refined, refineWhere bindSignature "m" optionConstructor = some refined ∧
      Exposes refined (.equation "m" optionConstructor) :=
  where_refinement_preserves_eq _ _ _ _ ⟨1, none, []⟩ _ rfl rfl rfl

theorem option_component_applied :
    optionConstructor.apply [.prim .int] = some (.adt OPTION [.prim .int]) := by
  simp [TypeConstructor.apply, optionConstructor, substTy, substOfList]

theorem option_component_rejects_zero_arguments : optionConstructor.apply [] = none := by
  decide

/-- Concrete backend layouts for the two distinct comparator modules. -/
def mapTypes : TypeEnv :=
  [⟨99, "Map", [], [⟨⟨99, 0⟩, "Map", [.prim .int]⟩]⟩,
   ⟨100, "Map", [], [⟨⟨100, 0⟩, "Map", [.prim .int]⟩]⟩]

def compareBody (answer : Int) : CoreExpr := .lam 0 (.prim .int) (.lam 1 (.prim .int) (.lit (.int answer)))
def comparatorGeneration (answer : Int) : GenTable :=
  ⟨mapTypes, [("IntOrd.compare", ⟨compareBody answer, compareScheme⟩),
    ("RevIntOrd.compare", ⟨compareBody (-1), compareScheme⟩)]⟩
def retainedMap : RuntimeValue := .adt ⟨99, 0⟩ [.lit (.int 7)]
def mapType : CoreType := .adt 99 []

theorem retained_map_typed (answer : Int) :
    HasTypeVal mapTypes (comparatorGeneration answer).schemes [] retainedMap mapType := by
  apply HasTypeVal.adt (scheme := .mono (.fun (.prim .int) mapType))
    (args := []) (inputTypes := [.prim .int])
  · rfl
  · simp [semInstantiate, mapType, mapTypes, TypeScheme.mono, require,
      checkTy, typeDecl, substTy, arrows] <;> rfl
  · rfl
  · intro pair mem
    simp only [List.zip_cons_cons, List.zip_nil_right, List.mem_singleton] at mem
    subst pair
    exact .lit

theorem map_types_well_formed : WellFormedTypes mapTypes := by
  simp [WellFormedTypes, mapTypes, preludeTypes, OPTION, RESULT, PAIR,
    FIBER_ERROR, CHAN_ERROR, SELECT_CASE, SELECT_RESULT, ENV,
    typeDecl, checkTy]

theorem comparator_body_typed (T : TypeEnv) (G : GlobalEnv) (answer : Int) :
    HasType T G [] [] (compareBody answer) compareScheme.body := by
  apply HasType.lam (inner := [(0, .mono (.prim .int))]) (by simp [checkTy]) (by rfl)
  apply HasType.lam (inner := [(1, .mono (.prim .int)), (0, .mono (.prim .int))])
    (by simp [checkTy]) (by rfl)
  exact .lit

theorem comparator_generation_well_typed (answer : Int) :
    WellTypedGeneration mapTypes (comparatorGeneration answer) := by
  refine ⟨map_types_well_formed, rfl, ?_⟩
  intro id entry found
  obtain ⟨pair, member, equal⟩ := lookup_mem found
  simp only [comparatorGeneration, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl <;> subst entry
  all_goals
    exact ⟨by simp [compareScheme, TypeScheme.mono],
      by simp [compareScheme, TypeScheme.mono, checkTy] <;> rfl,
      comparator_body_typed _ _ _⟩


/-- A genuine body edit, with the same active DefId and scheme. -/
theorem comparator_edit_compatible :
    CompatibleUpdate mapTypes mapTypes (comparatorGeneration 0).schemes
      (comparatorGeneration 1).schemes retainedMap mapType :=
  CompatibleUpdate.refl (retained_map_typed 0)

theorem comparator_edit_preserves_map :
    HasTypeVal mapTypes (comparatorGeneration 1).schemes [] retainedMap mapType :=
  live_update_preservation (retained_map_typed 0) comparator_edit_compatible

/-- Hostile replacement under the old identity; the retained tag remains 99. -/
def changedMapTypes : TypeEnv :=
  [⟨99, "Map", [], [⟨⟨99, 0⟩, "Map", [.prim .bool]⟩]⟩]

theorem map_layout_change_rejected :
    ¬ CompatibleUpdate mapTypes changedMapTypes (comparatorGeneration 0).schemes
      (comparatorGeneration 1).schemes retainedMap mapType := by
  intro compatible
  have same := compatible.type_agreement
    (TypeFootprint.root (Or.inl (show mapType.UsesType 99 from by
      simp [mapType, CoreType.UsesType])))
  have fields := congrArg (fun d => d.map (fun decl => decl.ctors.map CoreCtorDecl.fields)) same
  simp [mapTypes, changedMapTypes, typeDecl] at fields

/-- Correctly allocating a new key cannot silently retype a retained old tag. -/
def reallocatedMapTypes : TypeEnv :=
  [⟨101, "Map", [], [⟨⟨101, 0⟩, "Map", [.prim .bool]⟩]⟩]

theorem map_reallocation_requires_repair :
    ¬ CompatibleUpdate mapTypes reallocatedMapTypes (comparatorGeneration 0).schemes
      (comparatorGeneration 1).schemes retainedMap mapType := by
  intro compatible
  have same := compatible.type_agreement
    (TypeFootprint.root (Or.inl (show mapType.UsesType 99 from by
      simp [mapType, CoreType.UsesType])))
  simp [mapTypes, reallocatedMapTypes, typeDecl] at same

def mapDeclaration : NominalDecl := ⟨"Map", [], [("Map", [.prim .int])]⟩
def makeMapDefinition : FunctorDef :=
  ⟨makeMap, ord, fun _ => .nominal mapDeclaration .empty⟩
def intOrdReference : ModuleRef := ⟨intOrd, intOrdSignature⟩
def revOrdReference : ModuleRef := ⟨revIntOrd, intOrdSignature⟩
def aliasReference : ModuleRef := ⟨intOrdAlias, intOrdSignature⟩

def comparatorStructure (answer : Int) (id : String := "IntOrd.compare") : StructureBody :=
  .manifest "t" intConstructor
    (.value (fun _ _ => ⟨"compare", id, compareScheme, compareBody answer⟩) .empty)

def moduleProgram (answer : Int) : ModProg :=
  ⟨mapAllocation,
    [(.root "IntOrd", .structure (comparatorStructure answer)),
     (.root "RevIntOrd", .structure (comparatorStructure (-1) "RevIntOrd.compare")),
     (.root "IntOrdAlias", .alias intOrdReference),
     (.root "MakeMap", .functor makeMapDefinition),
     (.root "ForwardMap", .app makeMapDefinition intOrdReference),
     (.root "ReverseMap", .app makeMapDefinition revOrdReference)]⟩

theorem elaborated_map_types (answer : Int) :
    (elaborateProg (moduleProgram answer)).types = mapTypes := by
  simp [elaborateProg, ModProg.fragment, moduleProgram, ModExpr.lower, comparatorStructure,
    StructureBody.lower, Fragment.append, makeMapDefinition, mapDeclaration, NominalDecl.lower,
    NominalDecl.key, mapAllocation, intMapKey, revMapKey, appKey, canonicalPath,
    intOrdReference, revOrdReference, makeMap, intOrd, revIntOrd, mapLayout, mapTypes]

theorem elaborated_compare_schemes (answer : Int) :
    (generationOf (elaborateProg (moduleProgram answer))).schemes =
      (comparatorGeneration answer).schemes := by
  rw [elaborate_globals]
  rfl

theorem elaborated_body_edit_preserves_map :
    CompatibleUpdate (elaborateProg (moduleProgram 0)).types
      (elaborateProg (moduleProgram 1)).types
      (generationOf (elaborateProg (moduleProgram 0))).schemes
      (generationOf (elaborateProg (moduleProgram 1))).schemes retainedMap mapType ∧
    HasTypeVal (elaborateProg (moduleProgram 1)).types
      (generationOf (elaborateProg (moduleProgram 1))).schemes [] retainedMap mapType := by
  simp only [elaborated_map_types, elaborated_compare_schemes]
  exact ⟨comparator_edit_compatible, comparator_edit_preserves_map⟩

theorem elaborated_alias_instance_same :
    (ModExpr.app makeMapDefinition aliasReference).lower mapAllocation (.root "AliasMap") =
      (ModExpr.app makeMapDefinition intOrdReference).lower mapAllocation (.root "ForwardMap") := rfl

theorem intOrd_matches_ord : SigSub intOrdSignature ord := by
  apply sigSub_structure
  · intro name expected found
    simp only [lookup, List.find?] at found
    split at found
    · have nameEq : name = "t" := (eq_of_beq ‹("t" == name) = true›).symm
      subst name
      have expectedEq : expected = ⟨0, none, []⟩ := (Option.some.inj found).symm
      subst expected
      exact ⟨⟨0, some intConstructor, []⟩, rfl, componentSub_hides_rep _⟩
    · simp at found
  · intro name scheme found
    exact found
  · intro name expected found
    simp [lookup] at found

private theorem comparator_structure_typed (allocation : Allocation) (T : TypeEnv)
    (G : GlobalEnv) (owner : CanonicalPath) (answer : Int) (id : String) :
    BodyTyped allocation T G owner (comparatorStructure answer id) := by
  apply BodyTyped.manifest (by simp [intConstructor, checkTy])
  apply BodyTyped.value
  · refine ⟨by simp [compareScheme, TypeScheme.mono], ?_, comparator_body_typed _ _ _, ?_⟩
    · simp [compareScheme, TypeScheme.mono, checkTy] <;> rfl
    · refine ⟨[], ?_⟩
      simp [valueDependencies, recordType, expressionUses, compareScheme, compareBody,
        TypeScheme.mono, require, dependencyRefs, MAX_CORE_DEPTH, typeDepth, collectTypeIds]
      rfl
  · exact .empty

theorem module_program_well_typed (answer : Int) : WellTypedModProg (moduleProgram answer) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · have equal : (moduleProgram answer).fragment.types = mapTypes := elaborated_map_types answer
    rw [equal]
    exact map_types_well_formed
  · change (["IntOrd.compare", "RevIntOrd.compare"] : List String).Nodup
    decide
  · change ([CanonicalPath.root "IntOrd", .root "RevIntOrd", .root "IntOrdAlias",
        .root "MakeMap", .root "ForwardMap", .root "ReverseMap"]).Nodup
    decide
  · intro binding member
    simp only [moduleProgram, List.mem_cons, List.not_mem_nil, or_false] at member
    rcases member with rfl | rfl | rfl | rfl | rfl | rfl
    · exact .structure (comparator_structure_typed _ _ _ _ _ _)
    · exact .structure (comparator_structure_typed _ _ _ _ _ _)
    · exact .alias
    · exact .functor
    · apply ModuleTyped.app intOrd_matches_ord
      apply BodyTyped.nominal
      · change intMapKey ∈ mapAllocation.keys
        simp [mapAllocation]
      · rfl
      · exact .empty
    · apply ModuleTyped.app intOrd_matches_ord
      apply BodyTyped.nominal
      · change revMapKey ∈ mapAllocation.keys
        simp [mapAllocation]
      · rfl
      · exact .empty

theorem elaborated_generation_well_typed (answer : Int) :
    WellTypedGeneration (elaborateProg (moduleProgram answer)).types
      (generationOf (elaborateProg (moduleProgram answer))) :=
  elaborate_sound (module_program_well_typed answer)

private instance : DecidableEq (Except String Unit) := fun a b =>
  match a, b with
  | .ok _, .ok _ => isTrue rfl
  | .error a, .error b => decidable_of_iff (a = b) (by simp)
  | .ok _, .error _ => isFalse (by intro h; cases h)
  | .error _, .ok _ => isFalse (by intro h; cases h)

theorem initial_module_program_verifies : verifyProgram (elaborateProg (moduleProgram 0)) = .ok () := by
  decide +kernel

theorem edited_module_program_verifies : verifyProgram (elaborateProg (moduleProgram 1)) = .ok () := by
  decide +kernel

/-- The view theorem is about the actual module-expression sealing operation,
    not only its component-level helper. Hidden layouts remain in Core. -/
theorem sealed_expression_hides_map :
    let expression := ModExpr.seal (.app makeMapDefinition intOrdReference)
      (.structureSig [("Map", abstractMap)] [] [])
    let view := expression.signature mapAllocation (.root "SealedMap")
    (∀ representation, ¬ Exposes view (.equation "Map" representation)) ∧
    (∀ constructor, ¬ Exposes view (.constructor "Map" constructor)) := by
  exact opaque_signature_hides_rep [("Map", abstractMap)] [] [] "Map" abstractMap rfl rfl

end GneissCore.Modules.Examples
