import GneissCore.Verify

namespace GneissCore

structure DependencyUses where
  types : List TypeId := []
  defs : List DefId := []

/-- Threaded accumulation visits each type node once. Repeated IDs are harmless;
    dependency declarations themselves are required to contain no duplicates. -/
def collectTypeIds (ty : CoreType) (acc : List TypeId) : List TypeId :=
  match ty with
  | .prim _ | .var _ => acc
  | .vec a | .intMap a | .strMap a | .chan a | .task a | .selectArm a => collectTypeIds a acc
  | .fun a b => collectTypeIds b (collectTypeIds a acc)
  | .adt id args => args.foldl (fun acc arg => collectTypeIds arg acc) (id :: acc)
termination_by sizeOf ty

def recordType (uses : DependencyUses) (ty : CoreType) : Except String DependencyUses := do
  require (typeDepth ty ≤ MAX_CORE_DEPTH) "Core nesting depth limit exceeded"
  pure {uses with types := collectTypeIds ty uses.types}

def recordTypes (uses : DependencyUses) (tys : List CoreType) : Except String DependencyUses :=
  tys.foldlM recordType uses

def recordInstance (uses : DependencyUses) (scheme : TypeScheme) (args : List CoreType) :
    Except String DependencyUses := do
  let uses ← recordTypes uses args
  recordType uses (substTy (substOfList (scheme.vars.zip args)) scheme.body)

/-- Dependencies consumed by successful expression verification. This traversal
    carries lexical schemes and never re-infers a subtree. -/
def expressionUses (fuel : Nat) (T : TypeEnv) (G : GlobalEnv) (L : Locals)
    (e : CoreExpr) (uses : DependencyUses) : Except String DependencyUses := do
  match fuel with
  | 0 => throw "Core nesting depth limit exceeded"
  | fuel + 1 =>
    match e with
    | .lit _ => pure uses
    | .localVar id args =>
      let scheme ← (lookup id L).toExcept "unbound Core local"
      recordInstance uses scheme args
    | .globalVar id args =>
      let scheme ← (lookup id G).toExcept "unknown Core global"
      let uses ← recordType {uses with defs := id :: uses.defs} scheme.body
      recordInstance uses scheme args
    | .ctor id args =>
      let scheme ← ctorScheme T id
      recordInstance uses scheme args
    | .prim op args =>
      let scheme ← (primSignature op).toExcept "unknown Core primitive"
      recordInstance uses scheme args
    | .lam id ty body =>
      let uses ← recordType uses ty
      expressionUses fuel T G ((id, .mono ty) :: L) body uses
    | .app f x =>
      let uses ← expressionUses fuel T G L f uses
      expressionUses fuel T G L x uses
    | .letExpr id params ty rhs body =>
      let uses ← recordType uses ty
      let uses ← expressionUses fuel T G L rhs uses
      expressionUses fuel T G ((id, ⟨params, ty⟩) :: L) body uses
    | .letRec params bindings body =>
      let mono := bindings.foldl (fun locals b => (b.id, .mono b.ty) :: locals) L
      let poly := bindings.foldl (fun locals b => (b.id, ⟨params, b.ty⟩) :: locals) L
      let uses ← bindings.foldlM (fun uses b => do
        let uses ← recordType uses b.ty
        expressionUses fuel T G mono b.rhs uses) uses
      expressionUses fuel T G poly body uses
    | .ifExpr c t e =>
      let uses ← expressionUses fuel T G L c uses
      let uses ← expressionUses fuel T G L t uses
      expressionUses fuel T G L e uses
    | .caseExpr scrutinee scrutineeTy resultTy arms default =>
      let uses ← recordType uses scrutineeTy
      let uses ← recordType uses resultTy
      let uses ← expressionUses fuel T G L scrutinee uses
      let uses ← arms.foldlM (fun uses arm => do
        match arm with
        | .lit _ body => expressionUses fuel T G L body uses
        | .ctor _ binders body =>
          let uses ← recordTypes uses (binders.map Prod.snd)
          let inner := binders.foldl (fun locals (id, ty) => (id, .mono ty) :: locals) L
          expressionUses fuel T G inner body uses) uses
      match default with
      | none => pure uses
      | some body => expressionUses fuel T G L body uses
    | .vecLit elemTy elems =>
      let uses ← recordType uses elemTy
      elems.foldlM (fun uses e => expressionUses fuel T G L e uses) uses

private def subset [BEq α] (left right : List α) : Bool :=
  left.all right.contains

private def unique [BEq α] (xs : List α) : Bool :=
  match xs with
  | [] => true
  | x :: xs => !xs.contains x && unique xs

def declaredDependencies (T : TypeEnv) (G : GlobalEnv) (deps : List DepRef) :
    Except String DependencyUses := do
  let mut uses : DependencyUses := {}
  for dep in deps do
    match dep with
    | .typeRef id =>
      require ((typeDecl T id).isSome && !uses.types.contains id)
        "unknown or duplicate type dependency"
      uses := {uses with types := id :: uses.types}
    | .defRef id expected =>
      let target ← (lookup id G).toExcept "unknown global dependency"
      require (target == expected && !uses.defs.contains id)
        "mismatched or duplicate global dependency"
      uses := {uses with defs := id :: uses.defs}
  -- Validation here must not contribute to minimal used dependencies.
  for dep in deps do
    match dep with
    | .typeRef _ => pure ()
    | .defRef _ expected =>
      let vars ← extendVars [] expected.vars
      checkTy T vars expected.body
      require (typeDepth expected.body ≤ MAX_CORE_DEPTH) "Core nesting depth limit exceeded"
      require (subset (collectTypeIds expected.body []) uses.types)
        "undeclared Core type dependency"
  pure uses

def definitionEdges (defs : List CoreDef) (id : DefId) : List DefId :=
  match defs.find? (fun d => d.id == id) with
  | none => []
  | some d => d.deps.filterMap (fun | .defRef id _ => some id | .typeRef _ => none)

/-- A visited worklist prevents revisiting cycles and has a finite graph-size bound. -/
def reaches (defs : List CoreDef) (target : DefId) : Nat → List DefId → List DefId → Bool
  | 0, _, _ => false
  | _, [], _ => false
  | fuel + 1, current :: pending, visited =>
    if current == target then true
    else if visited.contains current then reaches defs target fuel pending visited
    else reaches defs target fuel (definitionEdges defs current ++ pending) (current :: visited)

def checkCycles (defs : List CoreDef) : Except String Unit := do
  let edgeCount := defs.foldl (fun count d => count + d.deps.length) 0
  for d in defs do
    if reaches defs d.id (edgeCount + defs.length + 1) (definitionEdges defs d.id) [] then
      match d.body with
      | .lam _ _ _ => pure ()
      | _ => throw "Core recursive cycle requires a syntactic Lam body"

def verifyProgram (program : CoreProgram) : Except String Unit := do
  let T := program.types
  let G := program.defs.map (fun d => (d.id, d.scheme))
  require (unique (T.map CoreTypeDecl.id)) "duplicate Core TypeId"
  require (unique (program.defs.map CoreDef.id)) "duplicate Core DefId"
  for canonical in preludeTypes do
    if let some decl := typeDecl T canonical.id then
      require (decl.params == canonical.params && decl.ctors == canonical.ctors)
        "invalid canonical prelude type layout"
  for decl in T do
    let vars ← extendVars [] decl.params
    require (!decl.ctors.isEmpty) "Core ADT requires constructors"
    require (unique (decl.ctors.map (fun c => c.id.tag))) "invalid or duplicate constructor identity"
    for ctor in decl.ctors do
      require (ctor.id.ty == decl.id) "invalid or duplicate constructor identity"
      for field in ctor.fields do
        require (typeDepth field ≤ MAX_CORE_DEPTH) "Core nesting depth limit exceeded"
        checkTy T vars field
  for defn in program.defs do
    let declared ← declaredDependencies T G defn.deps
    let vars ← extendVars [] defn.scheme.vars
    require (valueRestricted defn.scheme.vars defn.body)
      "polymorphic binding requires a non-expansive value"
    require (typeDepth defn.scheme.body ≤ MAX_CORE_DEPTH) "Core nesting depth limit exceeded"
    checkTy T vars defn.scheme.body
    let ty ← inferExpr T G [] vars defn.body
    require (ty == defn.scheme.body) "Core type mismatch"
    let uses ← recordType {} defn.scheme.body
    let uses ← expressionUses MAX_CORE_DEPTH T G [] defn.body uses
    require (subset uses.defs declared.defs) "undeclared Core global dependency"
    require (subset uses.types declared.types) "undeclared Core type dependency"
    require (subset declared.defs uses.defs) "unused Core global dependency"
    require (subset declared.types uses.types) "unused Core type dependency"
  checkCycles program.defs

end GneissCore
