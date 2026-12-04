import GneissCore.BytesView
import GneissCore.Semantics

namespace GneissCore

/-- Rust's signed remainder traps for MIN % -1 as well as MIN / -1. -/
theorem remainder_overflow :
    evalPurePrim "mod" [.lit (.int (-9223372036854775808)), .lit (.int (-1))] =
      some (.trap .integerOverflow) := by rfl

theorem division_zero :
    evalPurePrim "/" [.lit (.int 8), .lit (.int 0)] = some (.trap .divisionByZero) := by rfl

theorem shift_count_first :
    evalPurePrim "bit-shl" [.lit (.int 2), .lit (.int 3)] =
      some (.val (.lit (.int 12))) := by rfl

theorem shift_invalid :
    evalPurePrim "bit-shl" [.lit (.int 64), .lit (.int 3)] =
      some (.trap .invalidShift) := by rfl

/-- Empty byte slices must still lie on UTF-8 character boundaries. -/
theorem empty_utf8_interior_slice_traps :
    evalPurePrim "str-slice-bytes" [.lit (.int 1), .lit (.int 1), .lit (.string "λ")] =
      some (.trap .invalidUtf8Boundary) := by rfl

/-- Every representable byte forms exactly one byte, including 0 and 255. -/
theorem bytes_singleton_in_range (byte : Int) (bounds : 0 ≤ byte ∧ byte ≤ 255) :
    evalPurePrim "bytes-singleton" [.lit (.int byte)] =
      some (.val (.bytes ⟨#[byte.toNat.toUInt8]⟩)) := by
  change some (if 0 ≤ byte ∧ byte ≤ 255 then _ else _) = _
  rw [ite_eq_left bounds]

theorem bytes_singleton_out_of_range (byte : Int) (outside : byte < 0 ∨ 255 < byte) :
    evalPurePrim "bytes-singleton" [.lit (.int byte)] = some (.trap .invalidByte) := by
  change some (if 0 ≤ byte ∧ byte ≤ 255 then _ else _) = _
  rw [ite_eq_right (by omega)]

/-- A valid slice in the storage model implements the primitive on observable bytes. -/
theorem bytes_slice_refinement (b : BytesView) (s e : Nat) (ordered : s ≤ e) (bounded : e ≤ b.len) :
    evalPurePrim "bytes-slice" [.lit (.int s), .lit (.int e), .bytes ⟨b.viewBytes⟩] =
      some (.val (.bytes ⟨(b.slice s e).viewBytes⟩)) := by
  have size : (ByteArray.mk b.viewBytes).size = b.len := by
    simp [ByteArray.size, BytesView.viewBytes, Array.size_extract_of_le b.wf]
  have valid : sliceInBounds s e (ByteArray.mk b.viewBytes).size = true := by
    simp [sliceInBounds, size, ordered, bounded]
  change some (if sliceInBounds s e (ByteArray.mk b.viewBytes).size then _ else _) = _
  simp only [valid, ↓reduceIte, Int.toNat_natCast, BytesView.slice_viewBytes b s e ordered bounded]
  congr 3
  exact ByteArray.ext_iff.mpr ByteArray.data_extract

theorem bytes_compact_refinement (b : BytesView) :
    evalPurePrim "bytes-compact" [.bytes ⟨b.viewBytes⟩] =
      some (.val (.bytes ⟨b.compact.viewBytes⟩)) := by
  rw [BytesView.compact_viewBytes]
  rfl

-- The executable scanners return absolute offsets, including a continuation byte
-- inside a character and an empty needle at the end of the haystack.
#eval do
  let cases : List (String × List RuntimeValue × Int) := [
      ("str-index-of-byte", [.lit (.int 187), .lit (.int 1), .lit (.string "λ")], 1),
      ("bytes-index-of", [.bytes ⟨#[]⟩, .lit (.int 2), .bytes ⟨#[0, 255]⟩], 2)]
  for (name, args, expected) in cases do
    let some (.val (.adt tag [.lit (.int offset)])) := evalPurePrim name args
      | throw (IO.userError (name ++ " failed to return Some"))
    unless tag == CtorId.mk OPTION 1 && offset == expected do
      throw (IO.userError (name ++ " returned the wrong byte offset"))

example : evalPurePrim "bytes-to-str" [.bytes ⟨#[0xff]⟩] =
    some (.val (resultValue (.error "invalid UTF-8"))) := by rfl

example : evalPurePrim "bytes-index-of-byte" [.lit (.int 256), .lit (.int 0), .bytes ⟨#[]⟩] =
    some (.trap .invalidByte) := by rfl

example : evalPurePrim "bytes-slice" [.lit (.int 1), .lit (.int 0), .bytes ⟨#[0]⟩] =
    some (.trap .bytesOutOfBounds) := by rfl

-- Parsing uses executable String conversion; exercise it separately from proofs.
#eval do
  unless parseInt64 "+42" == some 42 do
    throw (IO.userError "signed decimal parsing mismatch")

theorem invalid_unicode_scalar :
    evalPurePrim "int->char" [.lit (.int 0xd800)] = some (.val (optionValue none)) := by rfl

theorem negative_vector_optional_index :
    evalPurePrim "vec-get-opt" [.lit (.int (-1)), .vec [.lit (.int 7)]] =
      some (.val (optionValue none)) := by rfl

theorem constructor_field_binding_order :
    matchArm (.adt ⟨PAIR, 0⟩ [.lit (.int 11), .lit (.bool true)]) []
      (.ctor ⟨PAIR, 0⟩ [4, 5] (.localVar 4)) =
      some (.localVar 4, [(5, .lit (.bool true)), (4, .lit (.int 11))]) := by rfl

/-- The global dispatch rule also handles a function-valued conditional body. -/
theorem global_conditional_dispatch (argument : RuntimeValue) :
    let entry : GenEntry := ⟨.ifExpr (.lit (.bool true))
      (.lam 0 (.prim .int) (.localVar 0 []))
      (.lam 0 (.prim .int) (.lit (.int 0))),
      .mono (.fun (.prim .int) (.prim .int))⟩
    let generation : GenTable := ⟨[], [("choose", entry)]⟩
    MachineStep generation (.apply (.globalVal "choose") argument [])
      (.eval (erase entry.body) [] [.globalArgument argument]) := by
  apply MachineStep.applyGlobal
  rfl

/-- Recursive application reconstructs both siblings from finite captured data. -/
theorem mutually_recursive_application (generation : GenTable) (argument : RuntimeValue) :
    let group := [ErasedRecBinding.mk 0 (.lam 2 (.app (.localVar 1) (.localVar 2))),
                  ErasedRecBinding.mk 1 (.lam 3 (.localVar 3))]
    MachineStep generation (.apply (.recClosure 0 group []) argument [])
      (.eval (.app (.localVar 1) (.localVar 2))
        ((2, argument) :: recursiveEnv group []) []) := by
  apply MachineStep.applyRecursive
  rfl

/-- Empty folds return the supplied accumulator without calling their function. -/
theorem empty_fold_returns_accumulator (generation : GenTable) (f accumulator : RuntimeValue) :
    MachineStep generation (.foldValues f accumulator [] []) (.returnValue accumulator []) :=
  .foldDone

/-- A nullary constructor is a value immediately, not an unsaturated function. -/
theorem nullary_constructor_evaluation :
    MachineStep ⟨preludeTypes, []⟩ (.eval (.ctor ⟨OPTION, 0⟩) [] [])
      (.returnValue (.adt ⟨OPTION, 0⟩ []) []) := by
  apply MachineStep.constructorNullary
  rfl

/-- Mapping invokes the first input before the second and appends outputs in
    input order, despite using a reversed accumulator internally. -/
theorem map_callback_order (generation : GenTable) (f first second mappedFirst mappedSecond : RuntimeValue) :
    MachineStep generation (.mapValues f [first, second] [] [])
      (.apply f first [.mappedElement f [second] []]) ∧
    MachineStep generation (.returnValue mappedFirst [.mappedElement f [second] []])
      (.mapValues f [second] [mappedFirst] []) ∧
    MachineStep generation (.mapValues f [second] [mappedFirst] [])
      (.apply f second [.mappedElement f [] [mappedFirst]]) ∧
    MachineStep generation (.mapValues f [] [mappedSecond, mappedFirst] [])
      (.returnValue (.vec [mappedFirst, mappedSecond]) []) := by
  exact ⟨.mapNext, .mapReady, .mapNext, .mapDone⟩

/-- Fold callbacks are curried: apply the accumulator, then the current element. -/
theorem fold_callback_order (generation : GenTable) (f accumulator element step : RuntimeValue) :
    MachineStep generation (.foldValues f accumulator [element] [])
      (.apply f accumulator [.foldFunction f element []]) ∧
    MachineStep generation (.returnValue step [.foldFunction f element []])
      (.apply step element [.foldResult f []]) :=
  ⟨.foldNext, .foldFunctionReady⟩

/-- Generation invokes callback indices 0, 1, ... exactly once in order. -/
theorem generation_callback_indices (generation : GenTable) (f first : RuntimeValue) :
    MachineStep generation (.generateValues f 0 2 [] [])
      (.apply f (.lit (.int 0)) [.generatedElement f 1 2 []]) ∧
    MachineStep generation (.returnValue first [.generatedElement f 1 2 []])
      (.generateValues f 1 2 [first] []) ∧
    MachineStep generation (.generateValues f 1 2 [first] [])
      (.apply f (.lit (.int 1)) [.generatedElement f 2 2 [first]]) := by
  exact ⟨.generateNext (by decide), .generateReady, .generateNext (by decide)⟩

example (x y : RuntimeValue) :
    evalPurePrim "vec-concat-all" [.vec [.vec [x, y], .vec [], .vec [x]]] =
      some (.val (.vec [x, y, x])) := by rfl

-- A successful filter retains the original element. A successful filter-map
-- retains the callback payload, even when that payload is itself an Option.
example (g : GenTable) (f x y : RuntimeValue) :
    MachineStep g (.returnValue (.lit (.bool true)) [.scannedElement .filter f x [] [y]])
      (.scanValues .filter f [] [x, y] []) ∧
    MachineStep g (.scanValues .filter f [] [x, y] []) (.returnValue (.vec [y, x]) []) ∧
    MachineStep g (.returnValue (optionValue (some (optionValue none)))
      [.scannedElement .filterMap f x [] []])
      (.scanValues .filterMap f [] [optionValue none] []) :=
  ⟨.scanReady (.filter true), .scanDone, .scanReady .filterSome⟩

-- A decisive answer drops even a nonempty suffix from the continuation.
example (g : GenTable) (f x later : RuntimeValue) (k : List Frame) :
    MachineStep g (.returnValue (.lit (.bool true)) (.scannedElement .any f x [later] [] :: k))
      (.returnValue (.lit (.bool true)) k) ∧
    MachineStep g (.returnValue (.lit (.bool false)) (.scannedElement .all f x [later] [] :: k))
      (.returnValue (.lit (.bool false)) k) ∧
    MachineStep g (.returnValue (.lit (.bool true)) (.scannedElement .find f x [later] [] :: k))
      (.returnValue (optionValue (some x)) k) :=
  ⟨.scanReady (.any true), .scanReady (.all false), .scanReady (.find true)⟩

end GneissCore
