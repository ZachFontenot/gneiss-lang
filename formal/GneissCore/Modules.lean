import GneissCore.Program

namespace GneissCore.Modules

/-- Resolved module identity. Application retains both operands, not merely the
    argument's realized type components. Alias spelling never occurs here. -/
inductive CanonicalPath where
  | root (name : String)
  | child (parent : CanonicalPath) (name : String)
  | app (functorPath argumentPath : CanonicalPath)
  deriving DecidableEq, Repr

/-- Resolution has already ruled out cyclic aliases. -/
inductive ModPath where
  | canonical (path : CanonicalPath)
  | alias (target : ModPath)
  deriving Repr

def canonicalPath : ModPath → CanonicalPath
  | .canonical path => path
  | .alias target => canonicalPath target

/-- Constructor order and field order are significant; fields are normalized
    Core types. Parameter count records even unused/phantom parameters. -/
structure NominalKey where
  owner : CanonicalPath
  name : String
  arity : Nat
  layout : List (List CoreType)
  deriving DecidableEq, Repr

/-- Collision freedom is required only for the finite compilation universe.
    An injective map from *all* paths to Core's UInt64 would be impossible.
    Allocation failure/collision detection belongs to elaboration admission. -/
structure Allocation where
  keys : List NominalKey
  allocate : NominalKey → TypeId
  collisionFree : ∀ a, a ∈ keys → ∀ b, b ∈ keys → allocate a = allocate b → a = b

def appKey (F P : ModPath) (name : String) (arity : Nat)
    (layout : List (List CoreType)) : NominalKey :=
  ⟨.app (canonicalPath F) (canonicalPath P), name, arity, layout⟩

theorem canonicalPath_alias (P : ModPath) :
    canonicalPath (.alias P) = canonicalPath P := rfl

theorem applicative_alias_eq (allocation : Allocation) (F P : ModPath)
    (name : String) (arity : Nat) (layout : List (List CoreType)) :
    allocation.allocate (appKey F (.alias P) name arity layout) =
      allocation.allocate (appKey F P name arity layout) := rfl

theorem applicative_canonical_eq (allocation : Allocation) (F A B : ModPath)
    (same : canonicalPath A = canonicalPath B)
    (name : String) (arity : Nat) (layout : List (List CoreType)) :
    allocation.allocate (appKey F A name arity layout) =
      allocation.allocate (appKey F B name arity layout) := by
  simp only [appKey, same]

theorem applicative_distinct_args_ne (allocation : Allocation) (F A B : ModPath)
    (name : String) (arity : Nat) (layout : List (List CoreType))
    (aPresent : appKey F A name arity layout ∈ allocation.keys)
    (bPresent : appKey F B name arity layout ∈ allocation.keys)
    (different : canonicalPath A ≠ canonicalPath B) :
    allocation.allocate (appKey F A name arity layout) ≠
      allocation.allocate (appKey F B name arity layout) := by
  intro same
  have keyEq := allocation.collisionFree _ aPresent _ bPresent same
  have ownerEq := congrArg NominalKey.owner keyEq
  exact different (CanonicalPath.app.inj ownerEq).2

theorem nominal_layout_change_ne (allocation : Allocation) (owner : CanonicalPath)
    (name : String) (arity : Nat) (oldLayout newLayout : List (List CoreType))
    (oldPresent : ⟨owner, name, arity, oldLayout⟩ ∈ allocation.keys)
    (newPresent : ⟨owner, name, arity, newLayout⟩ ∈ allocation.keys)
    (different : oldLayout ≠ newLayout) :
    allocation.allocate ⟨owner, name, arity, oldLayout⟩ ≠
      allocation.allocate ⟨owner, name, arity, newLayout⟩ := by
  intro same
  exact different (congrArg NominalKey.layout
    (allocation.collisionFree _ oldPresent _ newPresent same))

/-- A first-order type constructor is a Core type template with positional
    variables 0 ... arity-1. It is not a Core value or a higher-kinded variable. -/
structure TypeConstructor where
  arity : Nat
  body : CoreType
  deriving DecidableEq, Repr

def TypeConstructor.apply (constructor : TypeConstructor) (args : List CoreType) :
    Option CoreType :=
  if args.length = constructor.arity then
    some (substTy (substOfList ((List.range constructor.arity).zip args)) constructor.body)
  else none

/-- Manifest equations have already been normalized to Core templates. The
    module checker must establish scoping and matching arity before admission. -/
structure TypeComponent where
  arity : Nat
  manifest : Option TypeConstructor := none
  constructors : List String := []
  deriving DecidableEq, Repr

def TypeComponent.WellFormed (component : TypeComponent) : Prop :=
  ∀ constructor, component.manifest = some constructor → constructor.arity = component.arity

/-- Elaborated signatures. Value schemes are in manifest-equation normal form:
    two surface schemes match exactly when these Core schemes agree. Nested
    structures and invariant higher-order functor signatures remain static. -/
inductive Sig where
  | structureSig (types : List (String × TypeComponent))
      (values : List (String × TypeScheme)) (nested : List (String × Sig))
  | functorSig (parameter result : Sig)

/-- Observable capabilities of a signature. Abstract declarations expose arity
    but no representation equation or constructors. -/
inductive SigFact where
  | typeArity (name : String) (arity : Nat)
  | equation (name : String) (constructor : TypeConstructor)
  | value (name : String) (scheme : TypeScheme)
  | constructor (typeName constructorName : String)
  | nested (name : String) (fact : SigFact)
  | functorShape (parameter result : Sig)

inductive Exposes : Sig → SigFact → Prop where
  | typeArity (found : lookup name types = some component) :
      Exposes (.structureSig types values nested) (.typeArity name component.arity)
  | equation (found : lookup name types = some component)
      (manifest : component.manifest = some constructor) :
      Exposes (.structureSig types values nested) (.equation name constructor)
  | value (found : lookup name values = some scheme) :
      Exposes (.structureSig types values nested) (.value name scheme)
  | constructor (found : lookup name types = some component)
      (manifest : component.manifest = some representation)
      (exported : constructorName ∈ component.constructors) :
      Exposes (.structureSig types values nested) (.constructor name constructorName)
  | nested (found : lookup name nested = some signature) (exposed : Exposes signature fact) :
      Exposes (.structureSig types values nested) (.nested name fact)
  | functorShape : Exposes (.functorSig parameter result) (.functorShape parameter result)

/-- More informative signatures can satisfy less informative signatures.
    This includes width and manifest-to-abstract hiding, recursively through
    substructures. Functor signatures are invariant in this first calculus. -/
def SigSub (actual expected : Sig) : Prop :=
  ∀ fact, Exposes expected fact → Exposes actual fact

theorem sigSub_refl (signature : Sig) : SigSub signature signature :=
  fun _ exposed => exposed

theorem sigSub_trans {first second third : Sig}
    (firstSecond : SigSub first second) (secondThird : SigSub second third) :
    SigSub first third :=
  fun fact exposed => firstSecond fact (secondThird fact exposed)

/-- Opaque access takes its type equations from the requested signature, never
    from the implementation. Constructors require an explicit manifest export. -/
def opaqueComponent (_implementation signature : TypeComponent) : TypeComponent :=
  {signature with constructors := if signature.manifest.isSome then signature.constructors else []}

def ExposesEquation (component : TypeComponent) (representation : TypeConstructor) : Prop :=
  component.manifest = some representation

def ExposesConstructor (component : TypeComponent) (name : String) : Prop :=
  component.manifest.isSome = true ∧ name ∈ component.constructors

theorem opaque_sealing_hides_rep (implementation signature : TypeComponent)
    (abstract : signature.manifest = none) :
    (∀ representation, ¬ ExposesEquation (opaqueComponent implementation signature) representation) ∧
    (∀ name, ¬ ExposesConstructor (opaqueComponent implementation signature) name) := by
  simp [ExposesEquation, ExposesConstructor, opaqueComponent, abstract]

/-- Transparent matching retains the implementation equation but only exposes
    constructor names explicitly exported by the requested signature. -/
def transparentComponent (implementation signature : TypeComponent) : TypeComponent :=
  {implementation with constructors := signature.constructors}

theorem transparent_ascription_preserves_eq (implementation signature : TypeComponent)
    (representation : TypeConstructor) :
    ExposesEquation (transparentComponent implementation signature) representation ↔
      ExposesEquation implementation representation := Iff.rfl

/-- Refinement is admitted only for an existing abstract component with exactly
    matching arity. A first entry replaces the previous lookup without changing
    any other component; duplicates remain semantically shadowed. -/
def refineWhere (signature : Sig) (name : String) (replacement : TypeConstructor) : Option Sig :=
  match signature with
  | .functorSig _ _ => none
  | .structureSig types values nested =>
    match lookup name types with
    | none => none
    | some component =>
      if component.manifest.isNone && component.arity == replacement.arity then
        some (.structureSig ((name, {component with manifest := some replacement}) :: types)
          values nested)
      else none

theorem where_refinement_preserves_eq (types : List (String × TypeComponent))
    (values : List (String × TypeScheme)) (nested : List (String × Sig))
    (name : String) (component : TypeComponent) (replacement : TypeConstructor)
    (found : lookup name types = some component) (abstract : component.manifest = none)
    (arity : component.arity = replacement.arity) :
    ∃ refined, refineWhere (.structureSig types values nested) name replacement = some refined ∧
      Exposes refined (.equation name replacement) := by
  refine ⟨.structureSig ((name, {component with manifest := some replacement}) :: types)
    values nested, ?_, ?_⟩
  · simp [refineWhere, found, abstract, arity]
  · exact .equation (component := {component with manifest := some replacement})
      (by simp [lookup]) rfl

theorem where_refinement_other_type (types : List (String × TypeComponent))
    (name other : String) (component : TypeComponent) (replacement : TypeConstructor)
    (different : other ≠ name) :
    lookup other ((name, {component with manifest := some replacement}) :: types) =
      lookup other types := by
  have neq : (name == other) = false := by
    cases h : name == other
    · rfl
    · exact False.elim (different (eq_of_beq h).symm)
  simp [lookup, List.find?, neq]

theorem typeConstructor_wrong_arity (constructor : TypeConstructor) (args : List CoreType)
    (wrong : args.length ≠ constructor.arity) : constructor.apply args = none := by
  simp [TypeConstructor.apply, wrong]

/-- Component matching preserves required capabilities while permitting a
    manifest implementation to satisfy an abstract declaration. -/
structure ComponentSub (actual expected : TypeComponent) : Prop where
  arity : actual.arity = expected.arity
  manifest : ∀ representation, expected.manifest = some representation →
    actual.manifest = some representation
  constructors : ∀ name, name ∈ expected.constructors → name ∈ actual.constructors

theorem componentSub_hides_rep (actual : TypeComponent) :
    ComponentSub actual ⟨actual.arity, none, []⟩ := by
  refine ⟨rfl, ?_, ?_⟩
  · intro representation impossible; cases impossible
  · intro name impossible; cases impossible

/-- Structural matching admits width projection at every namespace. Required
    schemes are compared after resolving manifest equations. -/
theorem sigSub_structure
    {actualTypes expectedTypes : List (String × TypeComponent)}
    {actualValues expectedValues : List (String × TypeScheme)}
    {actualNested expectedNested : List (String × Sig)}
    (types : ∀ name expected, lookup name expectedTypes = some expected →
      ∃ actual, lookup name actualTypes = some actual ∧ ComponentSub actual expected)
    (values : ∀ name scheme, lookup name expectedValues = some scheme →
      lookup name actualValues = some scheme)
    (nested : ∀ name expected, lookup name expectedNested = some expected →
      ∃ actual, lookup name actualNested = some actual ∧ SigSub actual expected) :
    SigSub (.structureSig actualTypes actualValues actualNested)
      (.structureSig expectedTypes expectedValues expectedNested) := by
  intro fact exposed
  cases exposed with
  | typeArity found =>
    obtain ⟨actual, foundActual, matched⟩ := types _ _ found
    rw [← matched.arity]
    exact .typeArity foundActual
  | equation found manifest =>
    obtain ⟨actual, foundActual, matched⟩ := types _ _ found
    exact .equation foundActual (matched.manifest _ manifest)
  | value found => exact .value (values _ _ found)
  | constructor found manifest exported =>
    obtain ⟨actual, foundActual, matched⟩ := types _ _ found
    exact .constructor foundActual (matched.manifest _ manifest)
      (matched.constructors _ exported)
  | nested found exposed =>
    obtain ⟨actual, foundActual, matched⟩ := nested _ _ found
    exact .nested foundActual (matched _ exposed)

/-- A sealed module is observed only through its declared signature. This is a
    signature-level impossibility, independent of the hidden implementation. -/
theorem opaque_signature_hides_rep (types : List (String × TypeComponent))
    (values : List (String × TypeScheme)) (nested : List (String × Sig))
    (name : String) (component : TypeComponent)
    (found : lookup name types = some component) (abstract : component.manifest = none) :
    (∀ representation, ¬ Exposes (.structureSig types values nested)
      (.equation name representation)) ∧
    (∀ constructor, ¬ Exposes (.structureSig types values nested)
      (.constructor name constructor)) := by
  constructor
  · intro representation exposed
    cases exposed with
    | equation found' manifest =>
      have same := Option.some.inj (found'.symm.trans found)
      subst_vars
      simp [abstract] at manifest
  · intro constructor exposed
    cases exposed with
    | constructor found' manifest _ =>
      have same := Option.some.inj (found'.symm.trans found)
      subst_vars
      simp [abstract] at manifest

/-- Transparent projection exports only requested names while retaining the
    implementation's manifest equations. Recursion follows the finite expected
    signature. Missing components are left as requested; signature matching is
    a separate admission premise and rejects that case when required. -/
def transparentSignature (actual expected : Sig) : Sig :=
  match actual, expected with
  | .structureSig actualTypes _ actualNested,
      .structureSig expectedTypes expectedValues expectedNested =>
    .structureSig
      (expectedTypes.map fun (name, component) =>
        (name, match lookup name actualTypes with
          | some implementation => transparentComponent implementation component
          | none => component))
      expectedValues
      (expectedNested.attach.map fun entry =>
        (entry.val.1, match lookup entry.val.1 actualNested with
          | some implementation => transparentSignature implementation entry.val.2
          | none => entry.val.2))
  | _, _ => expected
termination_by sizeOf expected
decreasing_by
  have memberSize := List.sizeOf_lt_of_mem entry.property
  have childSize : sizeOf entry.val.2 < sizeOf entry.val := by
    obtain ⟨⟨name, signature⟩, member⟩ := entry
    simp
    omega
  simp_wf
  omega

theorem transparentSignature_type_names
    (actualTypes expectedTypes : List (String × TypeComponent))
    (actualValues expectedValues : List (String × TypeScheme))
    (actualNested expectedNested : List (String × Sig)) :
    match transparentSignature (.structureSig actualTypes actualValues actualNested)
        (.structureSig expectedTypes expectedValues expectedNested) with
    | .structureSig types _ _ => types.map Prod.fst = expectedTypes.map Prod.fst
    | .functorSig _ _ => False := by
  rw [transparentSignature]
  simp only [List.map_map]
  rfl

theorem transparentSignature_value_exports
    (actualTypes expectedTypes : List (String × TypeComponent))
    (actualValues expectedValues : List (String × TypeScheme))
    (actualNested expectedNested : List (String × Sig)) :
    match transparentSignature (.structureSig actualTypes actualValues actualNested)
        (.structureSig expectedTypes expectedValues expectedNested) with
    | .structureSig _ values _ => values = expectedValues
    | .functorSig _ _ => False := by
  rw [transparentSignature]

end GneissCore.Modules
