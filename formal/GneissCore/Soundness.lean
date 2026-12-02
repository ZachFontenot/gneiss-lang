import GneissCore.Semantics
import GneissCore.Transport

namespace GneissCore

/-- Static compatibility sufficient for replacing arbitrary generation bodies.
    This intentionally requires every global scheme to be preserved. Footprint-
    restricted compatibility and changing unrelated type layouts remain separate
    proof obligations; they are not hidden inside this condition. -/
def SameGlobalSchemes (oldGeneration newGeneration : GenTable) : Prop :=
  ∀ id, lookup id oldGeneration.schemes = lookup id newGeneration.schemes

/-- Finite retained values can be transported between extensionally identical
    global scheme environments, without equating any generation code bodies.
    In particular, pinned closure bodies remain the same and global handles can
    subsequently dispatch to replacement code. -/
theorem HasTypeVal_global_transport {T : TypeEnv} {G₁ G₂ : GlobalEnv}
    (compatible : ∀ id, lookup id G₁ = lookup id G₂)
    {value : RuntimeValue} {ty : CoreType} (typed : HasTypeVal T G₁ value ty) :
    HasTypeVal T G₂ value ty := by
  induction typed with
  | lit => exact .lit
  | globalVal found inst => exact .globalVal ((compatible _).symm.trans found) inst
  | closure code scope captures complete ih =>
    exact .closure (HasType_global_transport compatible code) scope ih complete
  | ctor scheme inst count fields ih => exact .ctor scheme inst count ih
  | prim scheme inst count fields ih => exact .prim scheme inst count ih
  | adt scheme inst count fields ih => exact .adt scheme inst count ih
  | vec values ih => exact .vec ih
  | intMap values ih => exact .intMap ih
  | strMap values ih => exact .strMap ih

/-- A supporting generation-swap theorem for finite values and an unchanged type
    environment. This is not the full footprint-sensitive live-update theorem,
    and it does not imply machine progress or preservation for the unfinished
    operational fragment. -/
theorem retainedValue_transport {T : TypeEnv} {oldGeneration newGeneration : GenTable}
    (compatible : SameGlobalSchemes oldGeneration newGeneration)
    {value : RuntimeValue} {ty : CoreType}
    (typed : HasTypeVal T oldGeneration.schemes value ty) :
    HasTypeVal T newGeneration.schemes value ty :=
  HasTypeVal_global_transport compatible typed

/-- Pinned closure application does not consult the current generation at all. -/
theorem closure_application_generation_independent
    (generation : GenTable) (param : LocalId) (paramTy : CoreType)
    (body : CoreExpr) (captures : RuntimeEnv) (arg : RuntimeValue) (k : List Frame) :
    MachineStep generation (.apply (.closure param paramTy body captures) arg k)
      (.eval body ((param, arg) :: captures) k) :=
  .applyClosure

/-- A retained global handle selects code in the active generation. -/
theorem global_application_uses_active_generation
    (generation : GenTable) (id : DefId) (args : List CoreType)
    (entry : GenEntry) (param : LocalId) (paramTy : CoreType) (body : CoreExpr)
    (arg : RuntimeValue) (k : List Frame)
    (found : lookup id generation = some entry) (code : entry.body = .lam param paramTy body) :
    MachineStep generation (.apply (.globalVal id args) arg k)
      (.eval body [(param, arg)] k) :=
  .applyGlobal found code

end GneissCore
