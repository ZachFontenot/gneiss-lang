import GneissCore.PrimitiveTyping
import GneissCore.Footprint

namespace GneissCore

-- ABI inversion fixes the exact argument list before evaluating each operation.
-- Collection cases preserve membership typing and canonical prelude layouts.
set_option maxRecDepth 4096
set_option maxHeartbeats 2000000

private theorem mono_call_signature {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {op : String} {values : List RuntimeValue} {result output : CoreType} {inputs : List CoreType}
    (signature : primSignature op = some ⟨[], arrows inputs output⟩)
    (arity : primitiveArity op = some inputs.length)
    (call : TypedPrimitiveCall T G vs op values result) :
    result = output ∧ checkTy T vs result = .ok () ∧ HasTypeValues T G vs values inputs := by
  obtain ⟨args, count, _, eq, checked, typed⟩ := TypedPrimitiveCall_signature signature arity call
  have ha : args = [] := by simpa using count.symm
  subst args
  have identity : substOfList [] = CoreType.var := by funext n; rfl
  refine ⟨?_, checked, ?_⟩
  · simpa only [List.zip_nil_left, identity, substTy_id] using eq
  · have substitution : substTy CoreType.var = id := by funext ty; exact substTy_id ty
    simpa only [List.zip_nil_left, identity, substitution, List.map_id] using typed

private theorem checkedInt_typed : HasTypeOutcome T G vs (.prim .int) (checkedInt n) := by
  unfold checkedInt
  split <;> simp only [HasTypeOutcome]
  exact .lit

private theorem pure_add_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "+" values result) :
    ∃ outcome, evalPurePrim "+" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_subtract_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "-" values result) :
    ∃ outcome, evalPurePrim "-" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_multiply_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "*" values result) :
    ∃ outcome, evalPurePrim "*" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_divide_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "/" values result) :
    ∃ outcome, evalPurePrim "/" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_mod_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "mod" values result) :
    ∃ outcome, evalPurePrim "mod" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_bit_and_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "bit-and" values result) :
    ∃ outcome, evalPurePrim "bit-and" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_bit_or_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "bit-or" values result) :
    ∃ outcome, evalPurePrim "bit-or" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_bit_xor_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "bit-xor" values result) :
    ∃ outcome, evalPurePrim "bit-xor" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_bit_shl_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "bit-shl" values result) :
    ∃ outcome, evalPurePrim "bit-shl" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_bit_shr_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "bit-shr" values result) :
    ∃ outcome, evalPurePrim "bit-shr" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_bit_ushr_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "bit-ushr" values result) :
    ∃ outcome, evalPurePrim "bit-ushr" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_neg_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "neg" values result) :
    ∃ outcome, evalPurePrim "neg" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
    refine ⟨_, rfl, ?_⟩
    repeat first
      | exact checkedInt_typed
      | exact HasTypeVal.lit
      | exact True.intro
      | split

private theorem pure_bit_not_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "bit-not" values result) :
    ∃ outcome, evalPurePrim "bit-not" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
    refine ⟨_, rfl, ?_⟩
    repeat first
      | exact checkedInt_typed
      | exact HasTypeVal.lit
      | exact True.intro
      | split

private theorem pure_int_equal_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "int=" values result) :
    ∃ outcome, evalPurePrim "int=" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .bool) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_int_less_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "int<" values result) :
    ∃ outcome, evalPurePrim "int<" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .bool) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_int_less_equal_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "int<=" values result) :
    ∃ outcome, evalPurePrim "int<=" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .bool) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_int_greater_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "int>" values result) :
    ∃ outcome, evalPurePrim "int>" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .bool) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_int_greater_equal_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "int>=" values result) :
    ∃ outcome, evalPurePrim "int>=" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int])
      (output := .prim .bool) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_int_to_str_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "int->str" values result) :
    ∃ outcome, evalPurePrim "int->str" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int])
      (output := .prim .string) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
    refine ⟨_, rfl, ?_⟩
    repeat first
      | exact checkedInt_typed
      | exact HasTypeVal.lit
      | exact True.intro
      | split

private theorem pure_not_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "not" values result) :
    ∃ outcome, evalPurePrim "not" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .bool])
      (output := .prim .bool) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl⟩ := HasTypeVal_bool_canonical h0
    refine ⟨_, rfl, ?_⟩
    repeat first
      | exact checkedInt_typed
      | exact HasTypeVal.lit
      | exact True.intro
      | split

private theorem pure_bool_equal_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "bool=" values result) :
    ∃ outcome, evalPurePrim "bool=" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .bool, .prim .bool])
      (output := .prim .bool) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_bool_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_bool_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_char_equal_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "char=" values result) :
    ∃ outcome, evalPurePrim "char=" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .char, .prim .char])
      (output := .prim .bool) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_char_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_char_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_char_less_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "char<" values result) :
    ∃ outcome, evalPurePrim "char<" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .char, .prim .char])
      (output := .prim .bool) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_char_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_char_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_char_to_int_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "char->int" values result) :
    ∃ outcome, evalPurePrim "char->int" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .char])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl⟩ := HasTypeVal_char_canonical h0
    refine ⟨_, rfl, ?_⟩
    repeat first
      | exact checkedInt_typed
      | exact HasTypeVal.lit
      | exact True.intro
      | split

private theorem pure_string_equal_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "str=" values result) :
    ∃ outcome, evalPurePrim "str=" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .string, .prim .string])
      (output := .prim .bool) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_string_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_string_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_string_less_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "str<" values result) :
    ∃ outcome, evalPurePrim "str<" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .string, .prim .string])
      (output := .prim .bool) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_string_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_string_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_str_concat_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "str-concat" values result) :
    ∃ outcome, evalPurePrim "str-concat" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .string, .prim .string])
      (output := .prim .string) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_string_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_string_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_str_byte_len_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "str-byte-len" values result) :
    ∃ outcome, evalPurePrim "str-byte-len" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .string])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl⟩ := HasTypeVal_string_canonical h0
    refine ⟨_, rfl, ?_⟩
    repeat first
      | exact checkedInt_typed
      | exact HasTypeVal.lit
      | exact True.intro
      | split

private theorem pure_str_byte_at_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "str-byte-at" values result) :
    ∃ outcome, evalPurePrim "str-byte-at" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .string])
      (output := .prim .int) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl⟩ := HasTypeVal_string_canonical h1
      refine ⟨_, rfl, ?_⟩
      repeat first
        | exact checkedInt_typed
        | exact HasTypeVal.lit
        | exact True.intro
        | split

private theorem pure_str_slice_bytes_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "str-slice-bytes" values result) :
    ∃ outcome, evalPurePrim "str-slice-bytes" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.prim .int, .prim .int, .prim .string])
      (output := .prim .string) (by rfl) (by rfl) call
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed with | cons h2 typed =>
        cases typed
        obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
        obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
        obtain ⟨x2, rfl⟩ := HasTypeVal_string_canonical h2
        refine ⟨_, rfl, ?_⟩
        repeat first
          | exact checkedInt_typed
          | exact HasTypeVal.lit
          | exact True.intro
          | split

private theorem pure_vec_len_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "vec-len" values result) :
    ∃ outcome, evalPurePrim "vec-len" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.vec (.var 0)])
      (output := .prim .int) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl, hx0⟩ := HasTypeVal_vec_canonical h0
    refine ⟨_, rfl, ?_⟩
    exact .lit

private theorem pure_vec_get_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "vec-get" values result) :
    ∃ outcome, evalPurePrim "vec-get" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.prim .int, .vec (.var 0)])
      (output := .var 0) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl, hx1⟩ := HasTypeVal_vec_canonical h1
      refine ⟨_, rfl, ?_⟩
      split
      · rename_i value found
        split at found
        · exact hx1 value (List.mem_of_getElem? found)
        · cases found
      · trivial

private theorem pure_vec_get_opt_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "vec-get-opt" values result) :
    ∃ outcome, evalPurePrim "vec-get-opt" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.prim .int, .vec (.var 0)])
      (output := .adt OPTION [.var 0]) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl, hx1⟩ := HasTypeVal_vec_canonical h1
      refine ⟨_, rfl, ?_⟩
      apply optionValue_typed _wf checked
      intro value found
      split at found
      · exact hx1 value (List.mem_of_getElem? found)
      · cases found

private theorem pure_vec_push_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "vec-push" values result) :
    ∃ outcome, evalPurePrim "vec-push" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.var 0, .vec (.var 0)])
      (output := .vec (.var 0)) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x1, rfl, hx1⟩ := HasTypeVal_vec_canonical h1
      refine ⟨_, rfl, ?_⟩
      apply HasTypeVal.vec (checks a (by simp))
      intro value member
      simp only [List.mem_append, List.mem_singleton] at member
      rcases member with member | rfl
      · exact hx1 value member
      · exact h0

private theorem pure_vec_concat_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "vec-concat" values result) :
    ∃ outcome, evalPurePrim "vec-concat" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.vec (.var 0), .vec (.var 0)])
      (output := .vec (.var 0)) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl, hx0⟩ := HasTypeVal_vec_canonical h0
      obtain ⟨x1, rfl, hx1⟩ := HasTypeVal_vec_canonical h1
      refine ⟨_, rfl, ?_⟩
      apply HasTypeVal.vec (checks a (by simp))
      intro value member
      rcases List.mem_append.mp member with member | member
      · exact hx0 value member
      · exact hx1 value member

private theorem concatVectors_typed (chunks : List RuntimeValue)
    (typed : ∀ chunk ∈ chunks, HasTypeVal T G vs chunk (.vec a)) :
    ∃ values, concatVectors chunks = some values ∧
      ∀ v ∈ values, HasTypeVal T G vs v a := by
  induction chunks with
  | nil => exact ⟨[], rfl, by simp⟩
  | cons head tail ih =>
    obtain ⟨chunk, rfl, headTyped⟩ := HasTypeVal_vec_canonical (typed head (by simp))
    obtain ⟨rest, found, tailTyped⟩ := ih (fun v member => typed v (by simp [member]))
    refine ⟨chunk ++ rest, by simp [concatVectors, found], ?_⟩
    intro v member
    exact (List.mem_append.mp member).elim (headTyped v) (tailTyped v)

private theorem pure_vec_concat_all_sound (call : TypedPrimitiveCall T G vs "vec-concat-all" values result) :
    ∃ outcome, evalPurePrim "vec-concat-all" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, _, typed⟩ := TypedPrimitiveCall_signature
    (vars := [0]) (inputs := [.vec (.vec (.var 0))]) (output := .vec (.var 0)) rfl rfl call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons vector rest =>
    cases rest
    obtain ⟨chunks, rfl, chunksTyped⟩ := HasTypeVal_vec_canonical vector
    obtain ⟨flat, evaluated, elements⟩ := concatVectors_typed chunks chunksTyped
    exact ⟨.val (.vec flat), by change (concatVectors chunks).map _ = _; rw [evaluated]; rfl,
      HasTypeVal.vec (checks a (by simp)) elements⟩

private theorem pure_vec_slice_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "vec-slice" values result) :
    ∃ outcome, evalPurePrim "vec-slice" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.prim .int, .prim .int, .vec (.var 0)])
      (output := .vec (.var 0)) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed with | cons h2 typed =>
        cases typed
        obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
        obtain ⟨x1, rfl⟩ := HasTypeVal_int_canonical h1
        obtain ⟨x2, rfl, hx2⟩ := HasTypeVal_vec_canonical h2
        refine ⟨_, rfl, ?_⟩
        split
        · apply HasTypeVal.vec (checks a (by simp))
          intro value member
          exact hx2 value (List.mem_of_mem_drop (List.mem_of_mem_take member))
        · trivial

private theorem pure_int_map_empty_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "int-map-empty" values result) :
    ∃ outcome, evalPurePrim "int-map-empty" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [])
      (output := .intMap (.var 0)) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed
  refine ⟨_, rfl, ?_⟩
  exact .intMap (checks a (by simp)) (by simp)

private theorem pure_int_map_len_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "int-map-len" values result) :
    ∃ outcome, evalPurePrim "int-map-len" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.intMap (.var 0)])
      (output := .prim .int) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl, hx0⟩ := HasTypeVal_intMap_canonical h0
    refine ⟨_, rfl, ?_⟩
    exact .lit

private theorem pure_int_map_get_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "int-map-get" values result) :
    ∃ outcome, evalPurePrim "int-map-get" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.prim .int, .intMap (.var 0)])
      (output := .adt OPTION [.var 0]) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl, hx1⟩ := HasTypeVal_intMap_canonical h1
      refine ⟨_, rfl, ?_⟩
      apply optionValue_typed _wf checked
      intro value found
      obtain ⟨entry, member, eq⟩ := lookup_mem found
      exact eq ▸ hx1 entry member

private theorem pure_int_map_insert_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "int-map-insert" values result) :
    ∃ outcome, evalPurePrim "int-map-insert" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.prim .int, .var 0, .intMap (.var 0)])
      (output := .intMap (.var 0)) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed with | cons h2 typed =>
        cases typed
        obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
        obtain ⟨x2, rfl, hx2⟩ := HasTypeVal_intMap_canonical h2
        refine ⟨_, rfl, ?_⟩
        apply HasTypeVal.intMap (checks a (by simp))
        intro entry member
        simp only [List.mem_mergeSort, List.mem_cons, List.mem_filter] at member
        rcases member with rfl | ⟨member, _⟩
        · exact h1
        · exact hx2 entry member

private theorem pure_int_map_remove_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "int-map-remove" values result) :
    ∃ outcome, evalPurePrim "int-map-remove" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.prim .int, .intMap (.var 0)])
      (output := .intMap (.var 0)) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
      obtain ⟨x1, rfl, hx1⟩ := HasTypeVal_intMap_canonical h1
      refine ⟨_, rfl, ?_⟩
      apply HasTypeVal.intMap (checks a (by simp))
      intro entry member
      exact hx1 entry (List.mem_filter.mp member).1

private theorem pure_int_map_entries_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "int-map-entries" values result) :
    ∃ outcome, evalPurePrim "int-map-entries" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.intMap (.var 0)])
      (output := .vec (.adt PAIR [.prim .int, .var 0])) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl, hx0⟩ := HasTypeVal_intMap_canonical h0
    refine ⟨_, rfl, ?_⟩
    apply HasTypeVal.vec (a := .adt PAIR [.prim .int, a]) (by simpa only [checkTy] using checked)
    intro value member
    obtain ⟨entry, entryMember, rfl⟩ := List.mem_map.mp member
    exact pairValue_typed _wf (by simpa only [checkTy] using checked) HasTypeVal.lit (hx0 entry entryMember)

private theorem pure_str_map_empty_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "str-map-empty" values result) :
    ∃ outcome, evalPurePrim "str-map-empty" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [])
      (output := .strMap (.var 0)) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed
  refine ⟨_, rfl, ?_⟩
  exact .strMap (checks a (by simp)) (by simp)

private theorem pure_str_map_len_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "str-map-len" values result) :
    ∃ outcome, evalPurePrim "str-map-len" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.strMap (.var 0)])
      (output := .prim .int) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl, hx0⟩ := HasTypeVal_strMap_canonical h0
    refine ⟨_, rfl, ?_⟩
    exact .lit

private theorem pure_str_map_get_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "str-map-get" values result) :
    ∃ outcome, evalPurePrim "str-map-get" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.prim .string, .strMap (.var 0)])
      (output := .adt OPTION [.var 0]) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_string_canonical h0
      obtain ⟨x1, rfl, hx1⟩ := HasTypeVal_strMap_canonical h1
      refine ⟨_, rfl, ?_⟩
      apply optionValue_typed _wf checked
      intro value found
      obtain ⟨entry, member, eq⟩ := lookup_mem found
      exact eq ▸ hx1 entry member

private theorem pure_str_map_insert_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "str-map-insert" values result) :
    ∃ outcome, evalPurePrim "str-map-insert" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.prim .string, .var 0, .strMap (.var 0)])
      (output := .strMap (.var 0)) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed with | cons h2 typed =>
        cases typed
        obtain ⟨x0, rfl⟩ := HasTypeVal_string_canonical h0
        obtain ⟨x2, rfl, hx2⟩ := HasTypeVal_strMap_canonical h2
        refine ⟨_, rfl, ?_⟩
        apply HasTypeVal.strMap (checks a (by simp))
        intro entry member
        simp only [List.mem_mergeSort, List.mem_cons, List.mem_filter] at member
        rcases member with rfl | ⟨member, _⟩
        · exact h1
        · exact hx2 entry member

private theorem pure_str_map_remove_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "str-map-remove" values result) :
    ∃ outcome, evalPurePrim "str-map-remove" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.prim .string, .strMap (.var 0)])
      (output := .strMap (.var 0)) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨x0, rfl⟩ := HasTypeVal_string_canonical h0
      obtain ⟨x1, rfl, hx1⟩ := HasTypeVal_strMap_canonical h1
      refine ⟨_, rfl, ?_⟩
      apply HasTypeVal.strMap (checks a (by simp))
      intro entry member
      exact hx1 entry (List.mem_filter.mp member).1

private theorem pure_str_map_entries_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "str-map-entries" values result) :
    ∃ outcome, evalPurePrim "str-map-entries" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.strMap (.var 0)])
      (output := .vec (.adt PAIR [.prim .string, .var 0])) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substTy, substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl, hx0⟩ := HasTypeVal_strMap_canonical h0
    refine ⟨_, rfl, ?_⟩
    apply HasTypeVal.vec (a := .adt PAIR [.prim .string, a]) (by simpa only [checkTy] using checked)
    intro value member
    obtain ⟨entry, entryMember, rfl⟩ := List.mem_map.mp member
    exact pairValue_typed _wf (by simpa only [checkTy] using checked) HasTypeVal.lit (hx0 entry entryMember)

private theorem pure_panic_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "panic" values result) :
    ∃ outcome, evalPurePrim "panic" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.prim .string])
      (output := .var 0) (by rfl) (by rfl) call
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp count.symm
  simp [substOfList] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl⟩ := HasTypeVal_string_canonical h0
    refine ⟨_, rfl, ?_⟩
    trivial

private theorem pure_str_to_int_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "str->int" values result) :
    ∃ outcome, evalPurePrim "str->int" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := []) (inputs := [.prim .string])
      (output := .adt OPTION [.prim .int]) (by rfl) (by rfl) call
  have ha : args = [] := by simpa using count.symm
  subst args
  simp [substTy] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl⟩ := HasTypeVal_string_canonical h0
    refine ⟨_, rfl, ?_⟩
    apply optionValue_typed _wf checked
    intro value found
    obtain ⟨n, _, rfl⟩ := Option.map_eq_some_iff.mp found
    exact .lit

private theorem pure_int_to_char_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "int->char" values result) :
    ∃ outcome, evalPurePrim "int->char" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := []) (inputs := [.prim .int])
      (output := .adt OPTION [.prim .char]) (by rfl) (by rfl) call
  have ha : args = [] := by simpa using count.symm
  subst args
  simp [substTy] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl⟩ := HasTypeVal_int_canonical h0
    refine ⟨_, rfl, ?_⟩
    apply optionValue_typed _wf checked
    intro value found
    split at found
    · cases found; exact .lit
    · cases found

private theorem pure_str_to_chars_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType} (_wf : WellFormedTypes T)
    (call : TypedPrimitiveCall T G vs "str->chars" values result) :
    ∃ outcome, evalPurePrim "str->chars" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨args, count, checks, eq, checked, typed⟩ :=
    TypedPrimitiveCall_signature (vars := []) (inputs := [.prim .string])
      (output := .vec (.prim .char)) (by rfl) (by rfl) call
  have ha : args = [] := by simpa using count.symm
  subst args
  simp [substTy] at eq typed
  subst result
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨x0, rfl⟩ := HasTypeVal_string_canonical h0
    refine ⟨_, rfl, ?_⟩
    apply HasTypeVal.vec (by simp [checkTy])
    intro value member
    obtain ⟨c, _, rfl⟩ := List.mem_map.mp member
    exact .lit

private theorem chars_total {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    (values : List RuntimeValue)
    (typed : ∀ value ∈ values, HasTypeVal T G vs value (.prim .char)) :
    ∃ chars, values.mapM (fun | .lit (.char c) => some c | _ => none) = some chars := by
  induction values with
  | nil => exact ⟨[], rfl⟩
  | cons value values ih =>
    obtain ⟨c, rfl⟩ := HasTypeVal_char_canonical (typed value (by simp))
    obtain ⟨chars, found⟩ := ih (fun value member => typed value (by simp [member]))
    exact ⟨c :: chars, by simp [List.mapM_cons, found]⟩

private theorem chars_sound {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (call : TypedPrimitiveCall T G vs "chars->str" values result) :
    ∃ outcome, evalPurePrim "chars->str" values = some outcome ∧ HasTypeOutcome T G vs result outcome := by
  obtain ⟨rfl, _, typed⟩ := mono_call_signature
    (inputs := [.vec (.prim .char)])
      (output := .prim .string) (by rfl) (by rfl) call
  cases typed with | cons first rest =>
    cases rest
    obtain ⟨values, rfl, typed⟩ := HasTypeVal_vec_canonical first
    obtain ⟨chars, found⟩ := chars_total values typed
    refine ⟨.val (.lit (.string (String.ofList chars))), ?_, HasTypeVal.lit⟩
    change (values.mapM (fun (v : RuntimeValue) => match v with | .lit (.char c) => some c | _ => none)).map _ = _
    simp [found]

private def PrimitiveReady (T : TypeEnv) (G : GlobalEnv) (vs : List Nat)
    (op : String) (values : List RuntimeValue) (result : CoreType)
    (generation : GenTable) (k : List Frame) : Prop :=
  (∃ outcome, evalPurePrim op values = some outcome ∧ HasTypeOutcome T G vs result outcome) ∨
  (evalPurePrim op values = none ∧ ∃ state, MachineStep generation (.primitive op values k) state)

/-- All unary vector callbacks start once the saturated second argument is a vector. -/
private theorem vec_callback_ready
    (call : TypedPrimitiveCall T G vs op values result)
    (sig : primSignature op = some ⟨vars, arrows [.fun (.var 0) callback, .vec (.var 0)] output⟩)
    (arity : primitiveArity op = some 2)
    (start : ∀ f xs, evalPurePrim op [f, .vec xs] = none ∧
      ∃ state, MachineStep generation (.primitive op [f, .vec xs] k) state) :
    PrimitiveReady T G vs op values result generation k := by
  obtain ⟨_, _, _, _, _, typed⟩ := TypedPrimitiveCall_signature sig arity call
  simp only [List.map_cons, List.map_nil, substTy] at typed
  cases typed with | cons _ rest =>
    cases rest with | cons vector rest =>
      cases rest
      obtain ⟨xs, rfl, _⟩ := HasTypeVal_vec_canonical vector
      exact .inr (start _ xs)

private theorem vec_fold_ready {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (generation : GenTable) (k : List Frame)
    (call : TypedPrimitiveCall T G vs "vec-fold" values result) :
    PrimitiveReady T G vs "vec-fold" values result generation k := by
  obtain ⟨args, _, _, _, _, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0,1]) (inputs := [.fun (.var 1) (.fun (.var 0) (.var 1)), .var 1, .vec (.var 0)])
      (output := .var 1) (by rfl) (by rfl) call
  simp only [List.map_cons, List.map_nil, substTy] at typed
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed with | cons h2 typed =>
        cases typed
        obtain ⟨v2, rfl, _⟩ := HasTypeVal_vec_canonical h2
        apply Or.inr
        refine ⟨rfl, ?_⟩
        exact ⟨_, .foldStart⟩

private theorem vec_from_fn_ready {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (generation : GenTable) (k : List Frame)
    (call : TypedPrimitiveCall T G vs "vec-from-fn" values result) :
    PrimitiveReady T G vs "vec-from-fn" values result generation k := by
  obtain ⟨args, _, _, _, _, typed⟩ :=
    TypedPrimitiveCall_signature (vars := [0]) (inputs := [.prim .int, .fun (.prim .int) (.var 0)])
      (output := .vec (.var 0)) (by rfl) (by rfl) call
  simp only [List.map_cons, List.map_nil, substTy] at typed
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨v0, rfl⟩ := HasTypeVal_int_canonical h0
      apply Or.inr
      refine ⟨rfl, ?_⟩
      by_cases h : 0 ≤ v0
      · exact ⟨_, .generateStart h⟩
      · exact ⟨_, .generateNegative (by omega)⟩

private theorem io_read_file_ready {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (generation : GenTable) (k : List Frame)
    (call : TypedPrimitiveCall T G vs "io-read-file" values result) :
    PrimitiveReady T G vs "io-read-file" values result generation k := by
  obtain ⟨args, _, _, _, _, typed⟩ :=
    TypedPrimitiveCall_signature (vars := []) (inputs := [.prim .string])
      (output := .adt RESULT [.prim .string, .prim .string]) (by rfl) (by rfl) call
  simp only [List.map_cons, List.map_nil, substTy] at typed
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨v0, rfl⟩ := HasTypeVal_string_canonical h0
    apply Or.inr
    refine ⟨rfl, ?_⟩
    exact ⟨_, .primitiveTrap (.hostTrap (message := "") .readFile)⟩

private theorem io_write_file_ready {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (generation : GenTable) (k : List Frame)
    (call : TypedPrimitiveCall T G vs "io-write-file" values result) :
    PrimitiveReady T G vs "io-write-file" values result generation k := by
  obtain ⟨args, _, _, _, _, typed⟩ :=
    TypedPrimitiveCall_signature (vars := []) (inputs := [.prim .string, .prim .string])
      (output := .adt RESULT [.prim .string, .prim .unit]) (by rfl) (by rfl) call
  simp only [List.map_cons, List.map_nil, substTy] at typed
  cases typed with | cons h0 typed =>
    cases typed with | cons h1 typed =>
      cases typed
      obtain ⟨v0, rfl⟩ := HasTypeVal_string_canonical h0
      obtain ⟨v1, rfl⟩ := HasTypeVal_string_canonical h1
      apply Or.inr
      refine ⟨rfl, ?_⟩
      exact ⟨_, .primitiveTrap (.hostTrap (message := "") .writeFile)⟩

private theorem io_is_file_ready {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (generation : GenTable) (k : List Frame)
    (call : TypedPrimitiveCall T G vs "io-is-file?" values result) :
    PrimitiveReady T G vs "io-is-file?" values result generation k := by
  obtain ⟨args, _, _, _, _, typed⟩ :=
    TypedPrimitiveCall_signature (vars := []) (inputs := [.prim .string])
      (output := .prim .bool) (by rfl) (by rfl) call
  simp only [List.map_cons, List.map_nil, substTy] at typed
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨v0, rfl⟩ := HasTypeVal_string_canonical h0
    apply Or.inr
    refine ⟨rfl, ?_⟩
    exact ⟨_, .primitiveTrap (.hostTrap (message := "") .isFile)⟩

private theorem io_print_ready {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (generation : GenTable) (k : List Frame)
    (call : TypedPrimitiveCall T G vs "io-print" values result) :
    PrimitiveReady T G vs "io-print" values result generation k := by
  obtain ⟨args, _, _, _, _, typed⟩ :=
    TypedPrimitiveCall_signature (vars := []) (inputs := [.prim .string])
      (output := .prim .unit) (by rfl) (by rfl) call
  simp only [List.map_cons, List.map_nil, substTy] at typed
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨v0, rfl⟩ := HasTypeVal_string_canonical h0
    apply Or.inr
    refine ⟨rfl, ?_⟩
    exact ⟨_, .primitiveTrap (.hostTrap (message := "") (.print (by simp)))⟩

private theorem io_println_ready {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (generation : GenTable) (k : List Frame)
    (call : TypedPrimitiveCall T G vs "io-println" values result) :
    PrimitiveReady T G vs "io-println" values result generation k := by
  obtain ⟨args, _, _, _, _, typed⟩ :=
    TypedPrimitiveCall_signature (vars := []) (inputs := [.prim .string])
      (output := .prim .unit) (by rfl) (by rfl) call
  simp only [List.map_cons, List.map_nil, substTy] at typed
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨v0, rfl⟩ := HasTypeVal_string_canonical h0
    apply Or.inr
    refine ⟨rfl, ?_⟩
    exact ⟨_, .primitiveTrap (.hostTrap (message := "") (.print (by simp)))⟩

private theorem io_eprintln_ready {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (generation : GenTable) (k : List Frame)
    (call : TypedPrimitiveCall T G vs "io-eprintln" values result) :
    PrimitiveReady T G vs "io-eprintln" values result generation k := by
  obtain ⟨args, _, _, _, _, typed⟩ :=
    TypedPrimitiveCall_signature (vars := []) (inputs := [.prim .string])
      (output := .prim .unit) (by rfl) (by rfl) call
  simp only [List.map_cons, List.map_nil, substTy] at typed
  cases typed with | cons h0 typed =>
    cases typed
    obtain ⟨v0, rfl⟩ := HasTypeVal_string_canonical h0
    apply Or.inr
    refine ⟨rfl, ?_⟩
    exact ⟨_, .primitiveTrap (.hostTrap (message := "") (.print (by simp)))⟩

private theorem io_read_line_ready {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {values : List RuntimeValue} {result : CoreType}
    (generation : GenTable) (k : List Frame)
    (call : TypedPrimitiveCall T G vs "io-read-line" values result) :
    PrimitiveReady T G vs "io-read-line" values result generation k := by
  obtain ⟨args, _, _, _, _, typed⟩ :=
    TypedPrimitiveCall_signature (vars := []) (inputs := [.prim .unit])
      (output := .adt OPTION [.prim .string]) (by rfl) (by rfl) call
  simp only [List.map_cons, List.map_nil, substTy] at typed
  cases typed with | cons h0 typed =>
    cases typed
    have eq := HasTypeVal_unit_canonical h0
    subst_vars
    apply Or.inr
    refine ⟨rfl, ?_⟩
    exact ⟨_, .primitiveTrap (.hostTrap (message := "") .readLine)⟩

-- Invert a monomorphic ABI at a known arity. The signature determines all
-- argument and result types, so each operation only needs its canonical forms.
private theorem mono_call_one (call : TypedPrimitiveCall T G vs op values result)
    (sig : primSignature op = some ⟨[], arrows [a] output⟩)
    (arity : primitiveArity op = some 1) :
    result = output ∧ checkTy T vs result = .ok () ∧
    ∃ x, values = [x] ∧ HasTypeVal T G vs x a := by
  obtain ⟨rfl, checked, typed⟩ := mono_call_signature sig arity call
  cases typed with | cons hx typed =>
    cases typed
    exact ⟨rfl, checked, _, rfl, hx⟩

private theorem mono_call_two (call : TypedPrimitiveCall T G vs op values result)
    (sig : primSignature op = some ⟨[], arrows [a, b] output⟩)
    (arity : primitiveArity op = some 2) :
    result = output ∧ checkTy T vs result = .ok () ∧
    ∃ x y, values = [x, y] ∧ HasTypeVal T G vs x a ∧ HasTypeVal T G vs y b := by
  obtain ⟨rfl, checked, typed⟩ := mono_call_signature sig arity call
  cases typed with | cons hx typed =>
    cases typed with | cons hy typed =>
      cases typed
      exact ⟨rfl, checked, _, _, rfl, hx, hy⟩

private theorem mono_call_three (call : TypedPrimitiveCall T G vs op values result)
    (sig : primSignature op = some ⟨[], arrows [a, b, c] output⟩)
    (arity : primitiveArity op = some 3) :
    result = output ∧ checkTy T vs result = .ok () ∧
    ∃ x y z, values = [x, y, z] ∧
      HasTypeVal T G vs x a ∧ HasTypeVal T G vs y b ∧ HasTypeVal T G vs z c := by
  obtain ⟨rfl, checked, typed⟩ := mono_call_signature sig arity call
  cases typed with | cons hx typed =>
    cases typed with | cons hy typed =>
      cases typed with | cons hz typed =>
        cases typed
        exact ⟨rfl, checked, _, _, _, rfl, hx, hy, hz⟩

private theorem byte_chunks_total (values : List RuntimeValue)
    (typed : ∀ value ∈ values, HasTypeVal T G vs value (.prim .bytes)) :
    ∃ chunks, values.mapM (fun | .bytes b => some b | _ => none) = some chunks := by
  induction values with
  | nil => exact ⟨[], rfl⟩
  | cons value values ih =>
    obtain ⟨b, rfl⟩ := HasTypeVal_bytes_canonical (typed value (by simp))
    obtain ⟨chunks, found⟩ := ih (fun value member => typed value (by simp [member]))
    exact ⟨b :: chunks, by simp [List.mapM_cons, found]⟩

private theorem optionIndex_typed (wf : WellFormedTypes T)
    (checked : checkTy T vs (.adt OPTION [.prim .int]) = .ok ()) (found : Option Nat) :
    HasTypeVal T G vs (optionIndex found) (.adt OPTION [.prim .int]) := by
  cases found with
  | none => exact optionNone_typed wf checked
  | some _ => exact optionSome_typed wf checked HasTypeVal.lit

private theorem indexOfByte_typed (wf : WellFormedTypes T)
    (checked : checkTy T vs (.adt OPTION [.prim .int]) = .ok ()) :
    HasTypeOutcome T G vs (.adt OPTION [.prim .int]) (indexOfByte byte start contents) := by
  unfold indexOfByte
  repeat first | exact True.intro | exact optionIndex_typed wf checked _ | split

private theorem indexOfBytes_typed (wf : WellFormedTypes T)
    (checked : checkTy T vs (.adt OPTION [.prim .int]) = .ok ()) :
    HasTypeOutcome T G vs (.adt OPTION [.prim .int]) (indexOfBytes needle start contents) := by
  unfold indexOfBytes
  repeat first | exact True.intro | exact optionIndex_typed wf checked _ | split

private theorem primitive_ready {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {op : String} {values : List RuntimeValue} {result : CoreType}
    (wf : WellFormedTypes T) (call : TypedPrimitiveCall T G vs op values result)
    (generation : GenTable) (k : List Frame) :
    PrimitiveReady T G vs op values result generation k := by
  have copy := call
  obtain ⟨scheme, args, inputs, signature, _⟩ := copy
  unfold primSignature at signature
  split at signature
  · apply Or.inl; exact pure_add_sound call
  · apply Or.inl; exact pure_subtract_sound call
  · apply Or.inl; exact pure_multiply_sound call
  · apply Or.inl; exact pure_divide_sound call
  · apply Or.inl; exact pure_mod_sound call
  · apply Or.inl; exact pure_bit_and_sound call
  · apply Or.inl; exact pure_bit_or_sound call
  · apply Or.inl; exact pure_bit_xor_sound call
  · apply Or.inl; exact pure_bit_shl_sound call
  · apply Or.inl; exact pure_bit_shr_sound call
  · apply Or.inl; exact pure_bit_ushr_sound call
  · apply Or.inl; exact pure_neg_sound call
  · apply Or.inl; exact pure_bit_not_sound call
  · apply Or.inl; exact pure_int_equal_sound call
  · apply Or.inl; exact pure_int_less_sound call
  · apply Or.inl; exact pure_int_less_equal_sound call
  · apply Or.inl; exact pure_int_greater_sound call
  · apply Or.inl; exact pure_int_greater_equal_sound call
  · apply Or.inl; exact pure_int_to_str_sound call
  · apply Or.inl; exact pure_str_to_int_sound wf call
  · apply Or.inl; exact pure_not_sound call
  · apply Or.inl; exact pure_bool_equal_sound call
  · apply Or.inl; exact pure_char_equal_sound call
  · apply Or.inl; exact pure_char_less_sound call
  · apply Or.inl; exact pure_char_to_int_sound call
  · apply Or.inl; exact pure_int_to_char_sound wf call
  · apply Or.inl; exact pure_string_equal_sound call
  · apply Or.inl; exact pure_string_less_sound call
  · apply Or.inl; exact pure_str_concat_sound call
  · apply Or.inl; exact pure_str_byte_len_sound call
  · apply Or.inl; exact pure_str_byte_at_sound call
  · apply Or.inl; exact pure_str_slice_bytes_sound call
  · apply Or.inl; exact pure_str_to_chars_sound wf call
  · apply Or.inl; exact chars_sound call
  · apply Or.inl; exact pure_vec_len_sound wf call
  · apply Or.inl; exact pure_vec_get_sound wf call
  · apply Or.inl; exact pure_vec_get_opt_sound wf call
  · apply Or.inl; exact pure_vec_push_sound wf call
  · apply Or.inl; exact pure_vec_concat_sound wf call
  · apply Or.inl; exact pure_vec_concat_all_sound call
  · apply Or.inl; exact pure_vec_slice_sound wf call
  · exact vec_callback_ready (vars := [0, 1]) (callback := .var 1) (output := .vec (.var 1))
      call rfl rfl (fun _ _ => ⟨rfl, _, .mapStart⟩)
  · exact vec_callback_ready (vars := [0]) (callback := .prim .bool) (output := .vec (.var 0))
      call rfl rfl (fun _ _ => ⟨rfl, _, .scanStart (op := .filter)⟩)
  · exact vec_callback_ready (vars := [0, 1]) (callback := .adt OPTION [.var 1]) (output := .vec (.var 1))
      call rfl rfl (fun _ _ => ⟨rfl, _, .scanStart (op := .filterMap)⟩)
  · exact vec_callback_ready (vars := [0]) (callback := .prim .bool) (output := .prim .bool)
      call rfl rfl (fun _ _ => ⟨rfl, _, .scanStart (op := .any)⟩)
  · exact vec_callback_ready (vars := [0]) (callback := .prim .bool) (output := .prim .bool)
      call rfl rfl (fun _ _ => ⟨rfl, _, .scanStart (op := .all)⟩)
  · exact vec_callback_ready (vars := [0]) (callback := .prim .bool) (output := .adt OPTION [.var 0])
      call rfl rfl (fun _ _ => ⟨rfl, _, .scanStart (op := .find)⟩)
  · exact vec_fold_ready generation k call
  · exact vec_from_fn_ready generation k call
  · apply Or.inl; exact pure_int_map_empty_sound wf call
  · apply Or.inl; exact pure_int_map_len_sound wf call
  · apply Or.inl; exact pure_int_map_get_sound wf call
  · apply Or.inl; exact pure_int_map_insert_sound wf call
  · apply Or.inl; exact pure_int_map_remove_sound wf call
  · apply Or.inl; exact pure_int_map_entries_sound wf call
  · apply Or.inl; exact pure_str_map_empty_sound wf call
  · apply Or.inl; exact pure_str_map_len_sound wf call
  · apply Or.inl; exact pure_str_map_get_sound wf call
  · apply Or.inl; exact pure_str_map_insert_sound wf call
  · apply Or.inl; exact pure_str_map_remove_sound wf call
  · apply Or.inl; exact pure_str_map_entries_sound wf call
  · apply Or.inl; exact pure_panic_sound wf call
  · exact io_read_file_ready generation k call
  · exact io_write_file_ready generation k call
  · exact io_is_file_ready generation k call
  · exact io_print_ready generation k call
  · exact io_println_ready generation k call
  · exact io_eprintln_ready generation k call
  · exact io_read_line_ready generation k call
  -- bytes-singleton
  · obtain ⟨rfl, _, x, rfl, hx⟩ := mono_call_one call rfl rfl
    obtain ⟨byte, rfl⟩ := HasTypeVal_int_canonical hx
    apply Or.inl
    refine ⟨_, rfl, ?_⟩
    split <;> first | exact HasTypeVal.bytes | trivial
  -- bytes-from-str
  · obtain ⟨rfl, _, x, rfl, hx⟩ := mono_call_one call rfl rfl
    obtain ⟨s, rfl⟩ := HasTypeVal_string_canonical hx
    exact Or.inl ⟨_, rfl, HasTypeVal.bytes⟩
  -- bytes-to-str
  · obtain ⟨rfl, checked, x, rfl, hx⟩ := mono_call_one call rfl rfl
    obtain ⟨bytes, rfl⟩ := HasTypeVal_bytes_canonical hx
    apply Or.inl
    refine ⟨_, rfl, ?_⟩
    split
    · exact resultOk_typed wf checked HasTypeVal.lit
    · exact resultError_typed wf checked _
  -- bytes-len
  · obtain ⟨rfl, _, x, rfl, hx⟩ := mono_call_one call rfl rfl
    obtain ⟨bytes, rfl⟩ := HasTypeVal_bytes_canonical hx
    exact Or.inl ⟨_, rfl, HasTypeVal.lit⟩
  -- bytes-get
  · obtain ⟨rfl, _, x, y, rfl, hx, hy⟩ := mono_call_two call rfl rfl
    obtain ⟨index, rfl⟩ := HasTypeVal_int_canonical hx
    obtain ⟨bytes, rfl⟩ := HasTypeVal_bytes_canonical hy
    apply Or.inl
    refine ⟨_, rfl, ?_⟩
    split <;> first | exact HasTypeVal.lit | trivial
  -- bytes-slice
  · obtain ⟨rfl, _, x, y, z, rfl, hx, hy, hz⟩ := mono_call_three call rfl rfl
    obtain ⟨start, rfl⟩ := HasTypeVal_int_canonical hx
    obtain ⟨stop, rfl⟩ := HasTypeVal_int_canonical hy
    obtain ⟨bytes, rfl⟩ := HasTypeVal_bytes_canonical hz
    apply Or.inl
    refine ⟨_, rfl, ?_⟩
    split <;> first | exact HasTypeVal.bytes | trivial
  -- bytes-concat
  · obtain ⟨rfl, _, x, y, rfl, hx, hy⟩ := mono_call_two call rfl rfl
    obtain ⟨left, rfl⟩ := HasTypeVal_bytes_canonical hx
    obtain ⟨right, rfl⟩ := HasTypeVal_bytes_canonical hy
    exact Or.inl ⟨_, rfl, HasTypeVal.bytes⟩
  -- bytes-concat-many
  · obtain ⟨rfl, _, x, rfl, hx⟩ := mono_call_one call rfl rfl
    obtain ⟨items, rfl, typed⟩ := HasTypeVal_vec_canonical hx
    obtain ⟨chunks, found⟩ := byte_chunks_total items typed
    apply Or.inl
    refine ⟨.val (.bytes (concatBytes chunks)), ?_, HasTypeVal.bytes⟩
    change (items.mapM (fun | RuntimeValue.bytes b => some b | _ => none)).map _ = _
    rw [found]
    rfl
  -- bytes-eq
  · obtain ⟨rfl, _, x, y, rfl, hx, hy⟩ := mono_call_two call rfl rfl
    obtain ⟨left, rfl⟩ := HasTypeVal_bytes_canonical hx
    obtain ⟨right, rfl⟩ := HasTypeVal_bytes_canonical hy
    exact Or.inl ⟨_, rfl, HasTypeVal.lit⟩
  -- bytes-index-of-byte
  · obtain ⟨rfl, checked, x, y, z, rfl, hx, hy, hz⟩ := mono_call_three call rfl rfl
    obtain ⟨byte, rfl⟩ := HasTypeVal_int_canonical hx
    obtain ⟨start, rfl⟩ := HasTypeVal_int_canonical hy
    obtain ⟨bytes, rfl⟩ := HasTypeVal_bytes_canonical hz
    exact Or.inl ⟨_, rfl, indexOfByte_typed wf checked⟩
  -- bytes-index-of
  · obtain ⟨rfl, checked, x, y, z, rfl, hx, hy, hz⟩ := mono_call_three call rfl rfl
    obtain ⟨needle, rfl⟩ := HasTypeVal_bytes_canonical hx
    obtain ⟨start, rfl⟩ := HasTypeVal_int_canonical hy
    obtain ⟨bytes, rfl⟩ := HasTypeVal_bytes_canonical hz
    exact Or.inl ⟨_, rfl, indexOfBytes_typed wf checked⟩
  -- bytes-compact
  · obtain ⟨rfl, _, x, rfl, hx⟩ := mono_call_one call rfl rfl
    obtain ⟨bytes, rfl⟩ := HasTypeVal_bytes_canonical hx
    exact Or.inl ⟨_, rfl, HasTypeVal.bytes⟩
  -- str-index-of-byte
  · obtain ⟨rfl, checked, x, y, z, rfl, hx, hy, hz⟩ := mono_call_three call rfl rfl
    obtain ⟨byte, rfl⟩ := HasTypeVal_int_canonical hx
    obtain ⟨start, rfl⟩ := HasTypeVal_int_canonical hy
    obtain ⟨s, rfl⟩ := HasTypeVal_string_canonical hz
    exact Or.inl ⟨_, rfl, indexOfByte_typed wf checked⟩
  -- io-read-bytes
  · obtain ⟨rfl, _, x, rfl, hx⟩ := mono_call_one call rfl rfl
    obtain ⟨path, rfl⟩ := HasTypeVal_string_canonical hx
    exact Or.inr ⟨rfl, _, .primitiveTrap (.hostTrap (message := "") .readBytes)⟩
  -- io-write-bytes
  · obtain ⟨rfl, _, x, y, rfl, hx, hy⟩ := mono_call_two call rfl rfl
    obtain ⟨path, rfl⟩ := HasTypeVal_string_canonical hx
    obtain ⟨bytes, rfl⟩ := HasTypeVal_bytes_canonical hy
    exact Or.inr ⟨rfl, _, .primitiveTrap (.hostTrap (message := "") .writeBytes)⟩
  all_goals first | exact Or.inl ⟨_, rfl, trivial⟩ | cases signature

private theorem mono_call_result {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {op : String} {values : List RuntimeValue} {result output : CoreType} {inputs : List CoreType}
    (signature : primSignature op = some ⟨[], arrows inputs output⟩)
    (arity : primitiveArity op = some inputs.length)
    (call : TypedPrimitiveCall T G vs op values result) :
    result = output ∧ checkTy T vs result = .ok () := by
  obtain ⟨equal, checked, _⟩ := mono_call_signature signature arity call
  exact ⟨equal, checked⟩

/-- Every leaf primitive transition preserves its declared ABI result type;
    the only alternative outcome is an explicitly defined runtime trap. -/
theorem primStep_preservation {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {op : String} {values : List RuntimeValue} {result : CoreType} {outcome : PrimOutcome}
    (wf : WellFormedTypes T) (call : TypedPrimitiveCall T G vs op values result)
    (step : PrimStep op values outcome) : HasTypeOutcome T G vs result outcome := by
  cases step with
  | pure evaluated =>
    rcases primitive_ready wf call ⟨T, []⟩ [] with ⟨value, found, typed⟩ | ⟨missing, _⟩
    · have eq := Option.some.inj (evaluated.symm.trans found)
      exact eq.symm ▸ typed
    · rw [missing] at evaluated
      cases evaluated
  | readFile =>
    obtain ⟨rfl, checked⟩ := mono_call_result
      (inputs := [.prim .string]) (output := .adt RESULT [.prim .string, .prim .string]) (by rfl) (by rfl) call
    exact resultOk_typed wf checked HasTypeVal.lit
  | readFileError =>
    obtain ⟨rfl, checked⟩ := mono_call_result
      (inputs := [.prim .string]) (output := .adt RESULT [.prim .string, .prim .string]) (by rfl) (by rfl) call
    exact resultError_typed wf checked _
  | writeFile =>
    obtain ⟨rfl, checked⟩ := mono_call_result
      (inputs := [.prim .string, .prim .string]) (output := .adt RESULT [.prim .string, .prim .unit]) (by rfl) (by rfl) call
    exact resultOk_typed wf checked HasTypeVal.lit
  | writeFileError =>
    obtain ⟨rfl, checked⟩ := mono_call_result
      (inputs := [.prim .string, .prim .string]) (output := .adt RESULT [.prim .string, .prim .unit]) (by rfl) (by rfl) call
    exact resultError_typed wf checked _
  | readBytes | readBytesError =>
    obtain ⟨rfl, checked, _⟩ := mono_call_one call rfl rfl
    first | exact resultOk_typed wf checked HasTypeVal.bytes | exact resultError_typed wf checked _
  | writeBytes | writeBytesError =>
    obtain ⟨rfl, checked, _⟩ := mono_call_two call rfl rfl
    first | exact resultOk_typed wf checked HasTypeVal.lit | exact resultError_typed wf checked _
  | isFile =>
    obtain ⟨rfl, checked⟩ := mono_call_result
      (inputs := [.prim .string]) (output := .prim .bool) (by rfl) (by rfl) call
    exact HasTypeVal.lit
  | readLine =>
    obtain ⟨rfl, checked⟩ := mono_call_result
      (inputs := [.prim .unit]) (output := .adt OPTION [.prim .string]) (by rfl) (by rfl) call
    apply optionValue_typed wf checked
    intro value found
    obtain ⟨text, _, rfl⟩ := Option.map_eq_some_iff.mp found
    exact .lit
  | print member =>
    simp only [List.mem_cons, List.not_mem_nil, or_false] at member
    rcases member with rfl | rfl | rfl
    all_goals
      obtain ⟨rfl, _⟩ := mono_call_result
        (inputs := [.prim .string]) (output := .prim .unit) (by rfl) (by rfl) call
      exact HasTypeVal.lit
  | hostTrap _ => trivial

/-- Every saturated well-typed primitive has a CEK transition, including the
    callback primitives whose evaluation continues in explicit frames. -/
theorem primStep_progress {T : TypeEnv} {G : GlobalEnv} {vs : List Nat}
    {op : String} {values : List RuntimeValue} {result : CoreType}
    (wf : WellFormedTypes T) (call : TypedPrimitiveCall T G vs op values result)
    (generation : GenTable) (k : List Frame) :
    ∃ state, MachineStep generation (.primitive op values k) state := by
  rcases primitive_ready wf call generation k with ⟨outcome, evaluated, _⟩ | ⟨_, step⟩
  · cases outcome with
    | val value => exact ⟨_, .primitiveValue (.pure evaluated)⟩
    | trap reason => exact ⟨_, .primitiveTrap (.pure evaluated)⟩
  · exact step

end GneissCore
