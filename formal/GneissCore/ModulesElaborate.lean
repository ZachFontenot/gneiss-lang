import GneissCore.Modules
import GneissCore.Program
import GneissCore.Soundness

namespace GneissCore.Modules

/-- Resolved value syntax uses the existing explicitly typed Core expression
    language. Module/type name resolution precedes this calculus; no new runtime
    expression or higher-kinded Core type is introduced. -/
structure ValueDecl where
  name : String
  id : DefId
  scheme : TypeScheme
  body : CoreExpr

structure NominalDecl where
  name : String
  params : List Nat
  ctors : List (String × List CoreType)

def NominalDecl.key (owner : CanonicalPath) (decl : NominalDecl) : NominalKey :=
  ⟨owner, decl.name, decl.params.length, decl.ctors.map Prod.snd⟩

def NominalDecl.lower (allocation : Allocation) (owner : CanonicalPath)
    (decl : NominalDecl) : CoreTypeDecl :=
  let id := allocation.allocate (decl.key owner)
  { id, name := decl.name, params := decl.params,
    ctors := decl.ctors.zipIdx |>.map fun (ctor, tag) =>
      { id := ⟨id, tag⟩, name := ctor.1, fields := ctor.2 } }

/-- A finite resolved structure template. A value template receives the owner
    path and allocation table, so instantiated global and nominal references can
    be specialized without adding runtime module records. -/
inductive StructureBody where
  | empty
  | nominal (decl : NominalDecl) (rest : StructureBody)
  | manifest (name : String) (constructor : TypeConstructor) (rest : StructureBody)
  | value (decl : Allocation → CanonicalPath → ValueDecl) (rest : StructureBody)
  | nested (name : String) (body rest : StructureBody)

structure Fragment where
  types : List CoreTypeDecl := []
  values : List ValueDecl := []

def Fragment.append (a b : Fragment) : Fragment :=
  ⟨a.types ++ b.types, a.values ++ b.values⟩

def StructureBody.lower (allocation : Allocation) (owner : CanonicalPath) :
    StructureBody → Fragment
  | .empty => {}
  | .nominal decl rest =>
    let result := rest.lower allocation owner
    {result with types := decl.lower allocation owner :: result.types}
  | .manifest _ _ rest => rest.lower allocation owner
  | .value decl rest =>
    let result := rest.lower allocation owner
    {result with values := decl allocation owner :: result.values}
  | .nested name body rest =>
    (body.lower allocation (.child owner name)).append (rest.lower allocation owner)

/-- The actual structure signature is computed from its declarations. -/
def StructureBody.signature (allocation : Allocation) (owner : CanonicalPath) :
    StructureBody → Sig
  | .empty => .structureSig [] [] []
  | .nominal decl rest =>
    match rest.signature allocation owner with
    | .structureSig types values substructures =>
      .structureSig ((decl.name, ⟨decl.params.length,
        some ⟨decl.params.length, .adt (allocation.allocate (decl.key owner))
          (decl.params.map CoreType.var)⟩, decl.ctors.map Prod.fst⟩) :: types) values substructures
    | .functorSig parameter body => .functorSig parameter body
  | .manifest name constructor rest =>
    match rest.signature allocation owner with
    | .structureSig types values substructures =>
      .structureSig ((name, ⟨constructor.arity, some constructor, []⟩) :: types) values substructures
    | .functorSig parameter body => .functorSig parameter body
  | .value decl rest =>
    match rest.signature allocation owner with
    | .structureSig types values substructures =>
      let value := decl allocation owner
      .structureSig types ((value.name, value.scheme) :: values) substructures
    | .functorSig parameter body => .functorSig parameter body
  | .nested name body rest =>
    match rest.signature allocation owner with
    | .structureSig types values substructures =>
      .structureSig types values
        ((name, body.signature allocation (.child owner name)) :: substructures)
    | .functorSig parameter body => .functorSig parameter body

/-- References are resolved imports, not string lookups. Linking must establish
    their signature against the referenced declaration before this calculus. -/
structure ModuleRef where
  path : ModPath
  signature : Sig

/-- First-order static functors specialize finite bodies at canonical argument
    paths. The body may select argument global names and realized Core types. -/
structure FunctorDef where
  path : ModPath
  parameter : Sig
  body : CanonicalPath → StructureBody

inductive ModExpr where
  | structure (body : StructureBody)
  | alias (target : ModuleRef)
  | functor (definition : FunctorDef)
  | app (definition : FunctorDef) (argument : ModuleRef)
  | ascribe (body : ModExpr) (signature : Sig)
  | seal (body : ModExpr) (signature : Sig)

def ModExpr.lower (allocation : Allocation) (owner : CanonicalPath) : ModExpr → Fragment
  | .structure body => body.lower allocation owner
  | .alias _ | .functor _ => {}
  | .app definition argument =>
    (definition.body (canonicalPath argument.path)).lower allocation
      (.app (canonicalPath definition.path) (canonicalPath argument.path))
  | .ascribe body _ | .seal body _ => body.lower allocation owner

/-- Export views are compile-time information. Opaque views deliberately use
    precisely the requested signature; the hidden Core declarations still exist. -/
def ModExpr.signature (allocation : Allocation) (owner : CanonicalPath) : ModExpr → Sig
  | .structure body => body.signature allocation owner
  | .alias target => target.signature
  | .functor definition => .functorSig definition.parameter
      ((definition.body owner).signature allocation owner)
  | .app definition argument =>
    (definition.body (canonicalPath argument.path)).signature allocation
      (.app (canonicalPath definition.path) (canonicalPath argument.path))
  | .ascribe body signature => transparentSignature (body.signature allocation owner) signature
  | .seal _ signature => signature

structure ModProg where
  allocation : Allocation
  modules : List (CanonicalPath × ModExpr)

def ModProg.fragment (program : ModProg) : Fragment :=
  program.modules.foldr (fun (owner, expression) rest =>
    (expression.lower program.allocation owner).append rest) {}

def Fragment.globals (fragment : Fragment) : GlobalEnv :=
  fragment.values.map (fun value => (value.id, value.scheme))

/-- Dependency sets are exactly the collector's IDs, with duplicates erased.
    Every referenced global is annotated with the active declared scheme. -/
def dependencyRefs (globals : GlobalEnv) (uses : DependencyUses) : List DepRef :=
  uses.types.eraseDups.map DepRef.typeRef ++
    uses.defs.eraseDups.map (fun id =>
      .defRef id ((lookup id globals).getD (.mono (.prim .unit))))

theorem dependencyRefs_type_exact (globals : GlobalEnv) (uses : DependencyUses)
    (id : TypeId) :
    DepRef.typeRef id ∈ dependencyRefs globals uses ↔ id ∈ uses.types := by
  simp [dependencyRefs]

theorem dependencyRefs_def_exact (globals : GlobalEnv) (uses : DependencyUses)
    (id : DefId) (scheme : TypeScheme) :
    DepRef.defRef id scheme ∈ dependencyRefs globals uses ↔
      id ∈ uses.defs ∧ (lookup id globals).getD (.mono (.prim .unit)) = scheme := by
  simp only [dependencyRefs, List.mem_append, List.mem_map, List.mem_eraseDups,
    DepRef.defRef.injEq]
  constructor
  · intro member
    rcases member with ⟨a, _, impossible⟩ | ⟨a, member, eq, schemeEq⟩
    · cases impossible
    · subst a; exact ⟨member, schemeEq⟩
  · intro ⟨member, schemeEq⟩
    exact Or.inr ⟨id, member, rfl, schemeEq⟩

def valueDependencies (types : TypeEnv) (globals : GlobalEnv) (value : ValueDecl) :
    Except String (List DepRef) := do
  let uses ← recordType {} value.scheme.body
  let uses ← expressionUses MAX_CORE_DEPTH types globals [] value.body uses
  for id in uses.defs do
    require (lookup id globals).isSome "unknown module global dependency"
  pure (dependencyRefs globals uses)

/-- Invalid resolved syntax has a deterministic output too, but receives no
    soundness certificate. The well-typed judgment below requires successful
    dependency collection for every value. -/
def ValueDecl.lower (types : TypeEnv) (globals : GlobalEnv) (value : ValueDecl) : CoreDef :=
  { id := value.id, scheme := value.scheme, body := value.body,
    deps := (valueDependencies types globals value).toOption.getD [] }

def elaborateProg (program : ModProg) : CoreProgram :=
  let fragment := program.fragment
  { types := fragment.types,
    defs := fragment.values.map (ValueDecl.lower fragment.types fragment.globals) }

def generationOf (program : CoreProgram) : GenTable :=
  { types := program.types,
    entries := program.defs.map fun value =>
      (value.id, {body := value.body, scheme := value.scheme}) }

/-- Local source typing premises are attached to value declarations, rather
    than assuming validity of the resulting Core program. -/
def ValueTyped (T : TypeEnv) (G : GlobalEnv) (value : ValueDecl) : Prop :=
  value.scheme.vars.Nodup ∧ checkTy T value.scheme.vars value.scheme.body = .ok () ∧
  HasType T G [] value.scheme.vars value.body value.scheme.body ∧
  ∃ deps, valueDependencies T G value = .ok deps

inductive BodyTyped (allocation : Allocation) (T : TypeEnv) (G : GlobalEnv) :
    CanonicalPath → StructureBody → Prop where
  | empty : BodyTyped allocation T G owner .empty
  | nominal : decl.key owner ∈ allocation.keys →
      decl.params = List.range decl.params.length →
      BodyTyped allocation T G owner rest →
      BodyTyped allocation T G owner (.nominal decl rest)
  | manifest : checkTy T (List.range constructor.arity) constructor.body = .ok () →
      BodyTyped allocation T G owner rest →
      BodyTyped allocation T G owner (.manifest name constructor rest)
  | value : ValueTyped T G (decl allocation owner) →
      BodyTyped allocation T G owner rest →
      BodyTyped allocation T G owner (.value decl rest)
  | nested : BodyTyped allocation T G (.child owner name) body →
      BodyTyped allocation T G owner rest →
      BodyTyped allocation T G owner (.nested name body rest)

inductive ModuleTyped (allocation : Allocation) (T : TypeEnv) (G : GlobalEnv) :
    CanonicalPath → ModExpr → Prop where
  | structure : BodyTyped allocation T G owner body →
      ModuleTyped allocation T G owner (.structure body)
  | alias : ModuleTyped allocation T G owner (.alias target)
  | functor : ModuleTyped allocation T G owner (.functor definition)
  | app : SigSub argument.signature definition.parameter →
      BodyTyped allocation T G
        (.app (canonicalPath definition.path) (canonicalPath argument.path))
        (definition.body (canonicalPath argument.path)) →
      ModuleTyped allocation T G owner (.app definition argument)
  | ascribe : ModuleTyped allocation T G owner body →
      SigSub (body.signature allocation owner) signature →
      ModuleTyped allocation T G owner (.ascribe body signature)
  | seal : ModuleTyped allocation T G owner body →
      SigSub (body.signature allocation owner) signature →
      ModuleTyped allocation T G owner (.seal body signature)

/-- Global declaration-layout checking remains at the unchanged Core boundary.
    Expression typing is syntax-directed in ModuleTyped/BodyTyped. -/
structure WellTypedModProg (program : ModProg) : Prop where
  types : WellFormedTypes program.fragment.types
  uniqueDefIds : (program.fragment.values.map ValueDecl.id).Nodup
  uniqueModulePaths : (program.modules.map Prod.fst).Nodup
  declarations : ∀ binding ∈ program.modules,
    ModuleTyped program.allocation program.fragment.types program.fragment.globals
      binding.1 binding.2

private theorem body_values_typed (typed : BodyTyped allocation T G owner body) :
    ∀ value ∈ (body.lower allocation owner).values, ValueTyped T G value := by
  induction typed with
  | empty => simp [StructureBody.lower]
  | nominal _ _ _ ih => exact ih
  | manifest _ _ ih => exact ih
  | value head _ ih =>
    intro value member
    simp only [StructureBody.lower, List.mem_cons] at member
    rcases member with rfl | member
    · exact head
    · exact ih value member
  | nested _ _ bodyIH restIH =>
    intro value member
    simp only [StructureBody.lower, Fragment.append, List.mem_append] at member
    exact member.elim (bodyIH value) (restIH value)

private theorem module_values_typed (typed : ModuleTyped allocation T G owner expression) :
    ∀ value ∈ (expression.lower allocation owner).values, ValueTyped T G value := by
  induction typed with
  | «structure» body => exact body_values_typed body
  | alias => simp [ModExpr.lower]
  | functor => simp [ModExpr.lower]
  | app _ body => exact body_values_typed body
  | ascribe _ _ ih => exact ih
  | «seal» _ _ ih => exact ih

private theorem fragment_values_typed (typed : WellTypedModProg program) :
    ∀ value ∈ program.fragment.values,
      ValueTyped program.fragment.types program.fragment.globals value := by
  have general : ∀ bindings : List (CanonicalPath × ModExpr),
      (∀ binding ∈ bindings, ModuleTyped program.allocation program.fragment.types
        program.fragment.globals binding.1 binding.2) →
      ∀ value ∈ (bindings.foldr (fun (owner, expression) rest =>
        (expression.lower program.allocation owner).append rest) ({} : Fragment)).values,
        ValueTyped program.fragment.types program.fragment.globals value := by
    intro bindings
    induction bindings with
    | nil => simp
    | cons binding bindings ih =>
      intro all value member
      simp only [List.foldr, Fragment.append, List.mem_append] at member
      rcases member with member | member
      · exact module_values_typed (all binding (by simp)) value member
      · exact ih (fun binding mem => all binding (by simp [mem])) value member
  exact general program.modules typed.declarations

/-- A well-typed source never takes ValueDecl.lower's failure fallback. Together
    with dependencyRefs_*_exact this gives minimal collector-based dependencies. -/
theorem elaborate_definition_dependencies (typed : WellTypedModProg program)
    (definition : CoreDef) (member : definition ∈ (elaborateProg program).defs) :
    ∃ source deps, source ∈ program.fragment.values ∧
      valueDependencies program.fragment.types program.fragment.globals source = .ok deps ∧
      definition = source.lower program.fragment.types program.fragment.globals ∧
      definition.deps = deps := by
  obtain ⟨source, sourceMember, equal⟩ := List.mem_map.mp member
  subst definition
  obtain ⟨deps, accepted⟩ := (fragment_values_typed typed source sourceMember).2.2.2
  refine ⟨source, deps, sourceMember, accepted, rfl, ?_⟩
  simp [ValueDecl.lower, accepted, Except.toOption]

/-- Alias spelling cannot affect specialization, including value bodies and
    dependency-bearing global references, not just the allocated type identity. -/
theorem applicative_alias_elaboration_eq (allocation : Allocation) (owner : CanonicalPath)
    (definition : FunctorDef) (argument : ModuleRef) :
    (ModExpr.app definition {argument with path := .alias argument.path}).lower allocation owner =
      (ModExpr.app definition argument).lower allocation owner := rfl

theorem sealing_erases (allocation : Allocation) (owner : CanonicalPath)
    (body : ModExpr) (signature : Sig) :
    (ModExpr.seal body signature).lower allocation owner = body.lower allocation owner := rfl

theorem elaborate_globals (program : ModProg) :
    (generationOf (elaborateProg program)).schemes = program.fragment.globals := by
  simp [generationOf, elaborateProg, GenTable.schemes, Fragment.globals, ValueDecl.lower,
    List.map_map, Function.comp_def]

/-- Flattening and static application produce the existing semantic generation
    judgment. No output typing judgment is a premise. -/
theorem elaborate_sound (typed : WellTypedModProg program) :
    WellTypedGeneration (elaborateProg program).types
      (generationOf (elaborateProg program)) := by
  refine ⟨typed.types, rfl, ?_⟩
  intro id entry found
  obtain ⟨pair, member, pairEq⟩ := lookup_mem found
  simp only [generationOf, elaborateProg, List.map_map, Function.comp_def,
    List.mem_map] at member
  obtain ⟨value, member, equal⟩ := member
  have source := fragment_values_typed typed value member
  have entryEq : entry = {body := value.body, scheme := value.scheme} := by
    rw [← equal] at pairEq
    exact pairEq.symm
  rw [entryEq]
  refine ⟨source.1, source.2.1, ?_⟩
  rw [elaborate_globals]
  exact source.2.2.1

/-- Same layouts and global schemes permit arbitrary replacement code bodies.
    This derives the actual compatibility relation from source metadata equality. -/
theorem value_body_edit_compatible
    (typed : HasTypeVal oldProgram.types (generationOf oldProgram).schemes [] value ty)
    (types : oldProgram.types = newProgram.types)
    (schemes : (generationOf oldProgram).schemes = (generationOf newProgram).schemes) :
    CompatibleUpdate oldProgram.types newProgram.types
      (generationOf oldProgram).schemes (generationOf newProgram).schemes value ty := by
  rw [← types, ← schemes]
  exact CompatibleUpdate.refl typed

/-- A replacement implementation with unchanged module identity/layouts and
    schemes derives both compatibility and preservation; no compatibility premise
    is assumed. The separate publication check is elaborate_sound. -/
theorem functor_argument_body_edit_preservation
    (typed : HasTypeVal (elaborateProg oldProgram).types
      (generationOf (elaborateProg oldProgram)).schemes [] value ty)
    (types : (elaborateProg oldProgram).types = (elaborateProg newProgram).types)
    (schemes : (generationOf (elaborateProg oldProgram)).schemes =
      (generationOf (elaborateProg newProgram)).schemes) :
    CompatibleUpdate (elaborateProg oldProgram).types (elaborateProg newProgram).types
      (generationOf (elaborateProg oldProgram)).schemes
      (generationOf (elaborateProg newProgram)).schemes value ty ∧
    HasTypeVal (elaborateProg newProgram).types
      (generationOf (elaborateProg newProgram)).schemes [] value ty := by
  have compatible := value_body_edit_compatible typed types schemes
  exact ⟨compatible, live_update_preservation typed compatible⟩

/-- This statement composes with footprint-local edits as well: only declarations
    reachable from the retained functor instance must agree. -/
theorem functor_instance_live_update_preservation
    (typed : HasTypeVal (elaborateProg oldProgram).types
      (generationOf (elaborateProg oldProgram)).schemes [] value ty)
    (compatible : CompatibleUpdate (elaborateProg oldProgram).types
      (elaborateProg newProgram).types
      (generationOf (elaborateProg oldProgram)).schemes
      (generationOf (elaborateProg newProgram)).schemes value ty) :
    HasTypeVal (elaborateProg newProgram).types
      (generationOf (elaborateProg newProgram)).schemes [] value ty :=
  live_update_preservation typed compatible

/-- Changing/removing the declaration of the result's nominal identity cannot be
    a compatible edit, including the layout-hashed allocation of a new TypeId. -/
theorem functor_layout_change_rejected {id : TypeId}
    (changed : typeDecl oldTypes id ≠ typeDecl newTypes id) :
    ¬ CompatibleUpdate oldTypes newTypes oldGlobals newGlobals value (.adt id args) := by
  intro compatible
  apply changed
  apply compatible.type_agreement
  apply TypeFootprint.root
  exact Or.inl (by simp [CoreType.UsesType])

end GneissCore.Modules
