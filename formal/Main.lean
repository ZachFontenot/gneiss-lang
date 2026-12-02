import GneissCore.Sexp
import GneissCore.Program

def main (args : List String) : IO UInt32 := do
  try
    let source ← match args with
      | ["-"] => (← IO.getStdin).readToEnd
      | [path] => IO.FS.readFile path
      | _ => throw (IO.userError "usage: gneiss-verify <path|->")
    match GneissCore.parseCore source >>= GneissCore.verifyProgram with
    | .ok () => return 0
    | .error message =>
      (← IO.getStderr).putStrLn message
      return 1
  catch error =>
    (← IO.getStderr).putStrLn error.toString
    return 1
