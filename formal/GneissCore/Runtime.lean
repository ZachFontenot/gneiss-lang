import GneissCore.Erasure
import GneissCore.Verify

namespace GneissCore

structure GenEntry where
  body : CoreExpr
  scheme : TypeScheme

/-- A published generation supplies both executable code and constructor layouts. -/
structure GenTable where
  types : TypeEnv
  entries : List (DefId × GenEntry)

def GenTable.schemes (generation : GenTable) : GlobalEnv :=
  generation.entries.map (fun (id, entry) => (id, entry.scheme))

local instance : Repr ByteArray where
  reprPrec value := reprPrec value.data

/-- Recursive closures retain a finite group of code and its outer captures;
    applying one reconstructs sibling closures, without a cyclic inductive value. -/
inductive RuntimeValue where
  | lit (literal : Literal)
  | bytes (contents : ByteArray)
  /-- Scheduler-owned capabilities. Their payloads and handlers live in the
      scheduler and are scanned independently at publication. -/
  | scope (id : Nat)
  | chan (id : Nat)
  | task (id : Nat)
  | selectArm (id : Nat)
  | globalVal (id : DefId)
  | closure (param : LocalId) (body : ErasedExpr) (captures : List (LocalId × RuntimeValue))
  | recClosure (selected : LocalId) (group : List ErasedRecBinding)
      (captures : List (LocalId × RuntimeValue))
  | ctor (id : CtorId) (args : List RuntimeValue)
  | prim (op : String) (args : List RuntimeValue)
  | adt (id : CtorId) (fields : List RuntimeValue)
  | vec (values : List RuntimeValue)
  | intMap (entries : List (Int × RuntimeValue))
  | strMap (entries : List (String × RuntimeValue))
  deriving Repr

inductive RuntimeTrap where
  | panic (message : String)
  | integerOverflow
  | divisionByZero
  | outOfBounds
  /-- The byte operation's "bytes index out of bounds" trap. -/
  | bytesOutOfBounds
  | invalidByte
  | invalidShift
  | invalidUtf8Boundary
  /-- `concurrency disabled in sandbox/harness` -/
  | concurrencyDisabled
  /-- `channel capacity must be non-negative` -/
  | negativeCapacity
  /-- `sleep duration must be non-negative` -/
  | negativeDuration
  /-- `task scope is closed` -/
  | closedScope
  /-- `select requires at least one arm` -/
  | emptySelect
  | hostIo (message : String)
  deriving DecidableEq, Repr

inductive PrimOutcome where
  | val (value : RuntimeValue)
  | trap (reason : RuntimeTrap)
  deriving Repr

abbrev RuntimeEnv := List (LocalId × RuntimeValue)

def optionValue : Option RuntimeValue → RuntimeValue
  | none => .adt ⟨OPTION, 0⟩ []
  | some value => .adt ⟨OPTION, 1⟩ [value]

def resultValue : Except String RuntimeValue → RuntimeValue
  | .error message => .adt ⟨RESULT, 0⟩ [.lit (.string message)]
  | .ok value => .adt ⟨RESULT, 1⟩ [value]

end GneissCore
