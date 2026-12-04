import GneissCore.Sexp
import GneissCore.Program

namespace GneissCore.ParserAudit

private def program (ty literal : String) : String :=
  "(core-program (version 1) (types) (defs (def \"test\" (scheme [] " ++ ty ++
  ") (deps) [0 0 0] (lit [0 0 0] " ++ literal ++ "))))"

private def assertAccepted (source : String) : IO Unit :=
  match parseCore source with
  | .ok _ => pure ()
  | .error message => throw (IO.userError ("parser rejected audit case: " ++ message))

private def assertRejected (source expected : String) : IO Unit :=
  match parseCore source with
  | .ok _ => throw (IO.userError "parser accepted malformed audit case")
  | .error message =>
    unless message == expected do
      throw (IO.userError ("unexpected parser diagnostic: " ++ message))

private def nestedVec (depth : Nat) : String :=
  String.join (List.replicate depth "(vec ") ++ "(prim \"Int\")" ++
    String.join (List.replicate depth ")")

-- These executable checks exercise the parser, independently of verification.
#eval do
  for literal in ["-9223372036854775808", "9223372036854775807", "0"] do
    assertAccepted (program "(prim \"Int\")" literal)
  for literal in ["#\\space", "#\\newline", "#\\tab", "#\\return", "#\\u{0}",
                  "#\\u{28}", "#\\λ", "#\\u{1f600}"] do
    assertAccepted (program "(prim \"Char\")" literal)
  assertAccepted (program "(prim \"String\")" "\"\\\"\\\\\\n\\r\\t\\0λ😀\\u{3bb}\"")
  assertAccepted (program "(prim \"Bool\")" "true")
  assertAccepted (program "(prim \"Unit\")" "()")
  assertAccepted (program "(chan (task (select-arm (prim \"Scope\"))))" "0")
  for form in ["(chan)", "(task (prim \"Scope\") (prim \"Int\"))", "(select-arm)"] do
    assertRejected (program form "0") "invalid Core type form"
  assertAccepted (program (nestedVec 1023) "0")
  assertRejected (program (nestedVec 1024) "0") "Core nesting depth limit exceeded"
  assertRejected (String.join (List.replicate 4105 "(")) "Core nesting depth limit exceeded"
  for literal in ["-9223372036854775809", "9223372036854775808"] do
    assertRejected (program "(prim \"Int\")" literal) "Int literal out of range"
  for scalar in ["d800", "dfff", "110000"] do
    let source := program "(prim \"Char\")" ("#\\u{" ++ scalar ++ "}")
    assertRejected source (if scalar == "110000" then "Unicode escape out of range"
      else "invalid Unicode scalar")
  assertRejected "(core-program (version 1) (types) (defs)) ()" "trailing top-level form"
  assertRejected "(core-program (version 1) (types) (defs]" "unexpected closing delimiter"

-- Instantiating chan-new exercises parsing, type application and exact dependency
-- collection through Chan (Task (SelectArm TaskError)).
private def channelProgram (trappedField deps : String) : String :=
  let taskError := "(adt \"0000000000000004\" [])"
  let element := "(task (select-arm " ++ taskError ++ "))"
  "(core-program (version 1) (types (type \"0000000000000004\" \"TaskError\" [] [0 0 0] " ++
    "(ctor 0 \"TaskTrapped\" [" ++ trappedField ++ "]) (ctor 1 \"TaskCancelled\" []))) " ++
    "(defs (def \"new\" (scheme [] (fun (prim \"Int\") (chan " ++ element ++ "))) " ++
    "(deps " ++ deps ++ ") [0 0 0] (prim [0 0 0] \"chan-new\" [" ++ element ++ "]))))"

#eval do
  let verify := fun field deps => (parseCore (channelProgram field deps)).bind verifyProgram
  let dependency := "(type-dep \"0000000000000004\")"
  match verify "(prim \"String\")" dependency with
  | .ok () => pure ()
  | .error message => throw (IO.userError message)
  for (field, deps, expected) in [
      ("(prim \"Scope\")", dependency, "invalid canonical prelude type layout"),
      ("(prim \"String\")", "", "undeclared Core type dependency")] do
    match verify field deps with
    | .error message => unless message == expected do throw (IO.userError message)
    | .ok () => throw (IO.userError ("expected verifier error: " ++ expected))

end GneissCore.ParserAudit
