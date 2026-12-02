import GneissCore.ValueTyping
import GneissCore.Footprint
import GneissCore.SemanticTyping

namespace GneissCore

/-- This supporting condition preserves every scheme. It is stronger than
    footprint-sensitive compatibility and does not assert machine soundness. -/
def SameGlobalSchemes (oldGeneration newGeneration : GenTable) : Prop :=
  ∀ id, lookup id oldGeneration.schemes = lookup id newGeneration.schemes

/-- Erased finite retained values, including recursive closure groups, transport
    when all global schemes agree and the type environment is unchanged. -/
theorem retainedValue_transport {T : TypeEnv} {oldGeneration newGeneration : GenTable}
    (compatible : SameGlobalSchemes oldGeneration newGeneration)
    {vs : List Nat} {value : RuntimeValue} {ty : CoreType}
    (typed : HasTypeVal T oldGeneration.schemes vs value ty) :
    HasTypeVal T newGeneration.schemes vs value ty :=
  HasTypeVal_global_transport compatible typed

/-- Pinned closure application does not consult the current generation. -/
theorem closure_application_generation_independent
    (generation : GenTable) (param : LocalId)
    (body : ErasedExpr) (captures : RuntimeEnv) (arg : RuntimeValue) (k : List Frame) :
    MachineStep generation (.apply (.closure param body captures) arg k)
      (.eval body ((param, arg) :: captures) k) :=
  .applyClosure

/-- Active global dispatch accepts any definition body, including aliases and
    conditionals. Evaluation obtains its function before applying the argument. -/
theorem global_application_uses_active_generation
    (generation : GenTable) (id : DefId) (entry : GenEntry)
    (arg : RuntimeValue) (k : List Frame)
    (found : lookup id generation.entries = some entry) :
    MachineStep generation (.apply (.globalVal id) arg k)
      (.eval (erase entry.body) [] (.globalArgument arg :: k)) :=
  .applyGlobal found

end GneissCore
