import GneissCore.Syntax

namespace GneissCore
namespace Sexp

inductive Node where
  | atom : String → Node
  | text : String → Node
  | list : Bool → List Node → Node
  deriving Repr, Inhabited

private def delimiter (c : Char) : Bool :=
  c.isWhitespace || c == '(' || c == ')' || c == '[' || c == ']' || c == ';'

private def skip (cs : Array Char) (start : Nat) : Nat := Id.run do
  let mut pos := start
  while pos < cs.size do
    if cs[pos]!.isWhitespace then pos := pos + 1
    else if cs[pos]! == ';' then
      while pos < cs.size && cs[pos]! != '\n' do pos := pos + 1
    else break
  return pos

private def hexDigit (c : Char) : Option Nat :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c && c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else if 'A' ≤ c && c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

private def unicode (cs : Array Char) (start : Nat) : Except String (Char × Nat) := do
  if cs[start]? != some '{' then throw "expected Unicode escape brace"
  let mut pos := start + 1
  let mut n := 0
  let mut count := 0
  while pos < cs.size && cs[pos]! != '}' do
    let some d := hexDigit cs[pos]! | throw "invalid Unicode escape"
    n := n * 16 + d
    count := count + 1
    if n > 0x10ffff then throw "Unicode escape out of range"
    pos := pos + 1
  if count == 0 || cs[pos]? != some '}' || n > 0x10ffff || (0xd800 ≤ n && n ≤ 0xdfff) then
    throw "invalid Unicode scalar"
  return (Char.ofNat n, pos + 1)

private def quoted (cs : Array Char) (start : Nat) : Except String (Node × Nat) := do
  let mut pos := start
  let mut out : Array Char := #[]
  while pos < cs.size do
    let c := cs[pos]!
    pos := pos + 1
    if c == '"' then return (.text (String.ofList out.toList), pos)
    if c == '\\' then
      if pos ≥ cs.size then throw "unterminated string escape"
      let escaped := cs[pos]!
      pos := pos + 1
      match escaped with
      | 'n' => out := out.push '\n'
      | 'r' => out := out.push '\r'
      | 't' => out := out.push '\t'
      | '0' => out := out.push (Char.ofNat 0)
      | '\\' => out := out.push '\\'
      | '"' => out := out.push '"'
      | 'u' =>
        let (value, next) ← unicode cs pos
        out := out.push value
        pos := next
      | _ => throw "invalid string escape"
    else out := out.push c
  throw "unterminated string"

private partial def readNode (cs : Array Char) (start depth : Nat) : Except String (Node × Nat) := do
  let pos := skip cs start
  if pos ≥ cs.size then throw "unexpected end of input"
  let c := cs[pos]!
  if c == '"' then return ← quoted cs (pos + 1)
  if c == '(' || c == '[' then
    if depth ≥ 4104 then throw "Core nesting depth limit exceeded"
    let close := if c == '(' then ')' else ']'
    let mut next := skip cs (pos + 1)
    let mut children : Array Node := #[]
    while next < cs.size && cs[next]! != close do
      let (child, rest) ← readNode cs next (depth + 1)
      children := children.push child
      next := skip cs rest
    if cs[next]? != some close then throw "unclosed delimiter"
    return (.list (c == '[') children.toList, next + 1)
  if c == ')' || c == ']' then throw "unexpected closing delimiter"
  let mut next := pos
  -- A character token's first scalar may itself be a delimiter.
  if cs[pos]? == some '#' && cs[pos + 1]? == some '\\' then
    if pos + 2 ≥ cs.size then throw "empty character token"
    next := pos + 3
  while next < cs.size && !delimiter cs[next]! do next := next + 1
  return (.atom (String.ofList ((cs.extract pos next).toList)), next)

private def text : Node → Except String String
  | .text s => .ok s
  | _ => .error "expected String literal"

private def uint (limit : Nat) : Node → Except String Nat
  | .atom s => do
    let some n := s.toNat? | throw "expected nonnegative integer"
    if n > limit then throw "integer out of range"
    return n
  | _ => .error "expected nonnegative integer"

private def u32 := uint 4294967295
private def u16 := uint 65535

private def typeId (node : Node) : Except String UInt64 := do
  let s ← text node
  let chars := s.toList
  if chars.length != 16 then throw "TypeId must be a 16-character lowercase hex string"
  let mut n := 0
  for c in chars do
    if !('0' ≤ c && c ≤ '9') && !('a' ≤ c && c ≤ 'f') then
      throw "TypeId must be a 16-character lowercase hex string"
    let some d := hexDigit c | throw "invalid TypeId"
    n := n * 16 + d
  return UInt64.ofNat n

private def vector (f : Node → Except String α) : Node → Except String (List α)
  | .list true xs => xs.mapM f
  | _ => .error "expected bracketed list"

private def span : Node → Except String Unit
  | .list true [a,b,c] => do
    let _ ← u32 a
    let _ ← u32 b
    let _ ← u32 c
  | _ => .error "Span requires three u32 integers"

private def literal : Node → Except String Literal
  | .text s => .ok (.string s)
  | .list false [] => .ok .unit
  | .atom "true" => .ok (.bool true)
  | .atom "false" => .ok (.bool false)
  | .atom s => do
    if s.startsWith "#\\" then
      let chars := s.toList.drop 2
      let token := String.ofList chars
      let value ← match token with
        | "space" => pure ' '
        | "newline" => pure '\n'
        | "tab" => pure '\t'
        | "return" => pure '\r'
        | _ => match chars with
          | [c] => pure c
          | 'u' :: rest => do
            let (c, next) ← unicode rest.toArray 0
            if next != rest.length then throw "invalid character escape"
            pure c
          | _ => throw "invalid character literal"
      return .char value
    let some n := s.toInt? | throw "expected literal"
    if n < -9223372036854775808 || n > 9223372036854775807 then throw "Int literal out of range"
    return .int n
  | _ => .error "expected literal"

private def parseTy (fuel : Nat) (node : Node) : Except String CoreType := do
  match fuel with
  | 0 => throw "Core nesting depth limit exceeded"
  | fuel + 1 =>
    match node with
    | .list false [.atom "var", v] => return .var (← u32 v)
    | .list false [.atom "prim", p] =>
      let p ← text p
      match p with
      | "Int" => return .prim .int
      | "Bool" => return .prim .bool
      | "Unit" => return .prim .unit
      | "Char" => return .prim .char
      | "String" => return .prim .string
      | "Bytes" => return .prim .bytes
      | "Switch" => return .prim .switch
      | "Source" => return .prim .source
      | "Sink" => return .prim .sink
      | "Clock" => return .prim .clock
      | "Fs" => return .prim .fs
      | "Net" => return .prim .net
      | _ => throw "unknown primitive type"
    | .list false [.atom "fun", a, b] => return .fun (← parseTy fuel a) (← parseTy fuel b)
    | .list false [.atom "vec", a] => return .vec (← parseTy fuel a)
    | .list false [.atom "int-map", a] => return .intMap (← parseTy fuel a)
    | .list false [.atom "fiber", a] => return .fiber (← parseTy fuel a)
    | .list false [.atom "chan", a] => return .chan (← parseTy fuel a)
    | .list false [.atom "str-map", a] => return .strMap (← parseTy fuel a)
    | .list false [.atom "adt", id, args] => return .adt (← typeId id) (← vector (parseTy fuel) args)
    | _ => throw "invalid Core type form"

private def ty := parseTy 1024
private def vars := vector u32

private def scheme : Node → Except String TypeScheme
  | .list false [.atom "scheme", vs, body] => do return ⟨← vars vs, ← ty body⟩
  | _ => .error "invalid scheme"

private def dependency : Node → Except String DepRef
  | .list false [.atom "type-dep", id] => do return .typeRef (← typeId id)
  | .list false [.atom "def-dep", id, s] => do return .defRef (← text id) (← scheme s)
  | _ => .error "invalid dependency"

private def binder : Node → Except String (Nat × CoreType)
  | .list true [id, t] => do return (← u32 id, ← ty t)
  | _ => .error "binder requires LocalId and type"

private def parseExpr (fuel : Nat) (node : Node) : Except String CoreExpr := do
  match fuel with
  | 0 => throw "Core nesting depth limit exceeded"
  | fuel + 1 =>
    let .list false (.atom tag :: location :: fields) := node | throw "invalid expression form"
    span location
    let expr := parseExpr fuel
    let arm := fun node => match node with
      | .list false [.atom "ctor-arm", id, tag, bs, body] => do
        return CoreCaseArm.ctor ⟨← typeId id, ← u16 tag⟩ (← vector binder bs) (← expr body)
      | .list false [.atom "lit-arm", lit, body] => do
        return CoreCaseArm.lit (← literal lit) (← expr body)
      | _ => .error "invalid case arm"
    let recBinding := fun node => match node with
      | .list false [.atom "rec", id, t, rhs] => do
        return CoreRecBinding.mk (← u32 id) (← ty t) (← expr rhs)
      | _ => .error "invalid recursive binding"
    let default := fun node => match node with
      | .list false [.atom "none"] => pure none
      | .list false [.atom "some", e] => do return some (← expr e)
      | _ => .error "invalid case default"
    match tag, fields with
    | "lit", [v] => return .lit (← literal v)
    | "local", [id, args] => return .localVar (← u32 id) (← vector ty args)
    | "global", [id, args] => return .globalVar (← text id) (← vector ty args)
    | "ctor", [id, tag, args] => return .ctor ⟨← typeId id, ← u16 tag⟩ (← vector ty args)
    | "prim", [op, args] => return .prim (← text op) (← vector ty args)
    | "lam", [id, t, body] => return .lam (← u32 id) (← ty t) (← expr body)
    | "app", [f, a] => return .app (← expr f) (← expr a)
    | "let", [id, vs, t, rhs, body] => return .letExpr (← u32 id) (← vars vs) (← ty t) (← expr rhs) (← expr body)
    | "let-rec", [vs, bindings, body] => return .letRec (← vars vs) (← vector recBinding bindings) (← expr body)
    | "if", [c, t, e] => return .ifExpr (← expr c) (← expr t) (← expr e)
    | "case", [s, st, rt, arms, d] => return .caseExpr (← expr s) (← ty st) (← ty rt) (← vector arm arms) (← default d)
    | "vec-lit", [t, elems] => return .vecLit (← ty t) (← vector expr elems)
    | _, _ => throw "invalid Core expression fields"

private def declaration : Node → Except String CoreTypeDecl
  | .list false (.atom "type" :: ident :: name :: ps :: loc :: ctors) => do
    let id ← typeId ident
    span loc
    if ctors.isEmpty then throw "type requires at least one constructor"
    let ctors ← ctors.mapM fun node => match node with
      | .list false [.atom "ctor", tag, name, fields] => do
        return CoreCtorDecl.mk ⟨id, ← u16 tag⟩ (← text name) (← vector ty fields)
      | _ => .error "invalid constructor declaration"
    return ⟨id, ← text name, ← vars ps, ctors⟩
  | _ => .error "invalid type declaration"

private def definition : Node → Except String CoreDef
  | .list false [.atom "def", id, s, .list false (.atom "deps" :: deps), loc, body] => do
    span loc
    return { id := ← text id, scheme := ← scheme s, body := ← parseExpr 1024 body,
             deps := ← deps.mapM dependency }
  | _ => .error "invalid definition"

end Sexp

def parseCore (source : String) : Except String CoreProgram := do
  let chars := source.toList.toArray
  let (node, next) ← Sexp.readNode chars 0 0
  if Sexp.skip chars next != chars.size then throw "trailing top-level form"
  match node with
  | .list false [.atom "core-program", .list false [.atom "version", .atom "1"],
      .list false (.atom "types" :: types), .list false (.atom "defs" :: defs)] =>
    return ⟨← types.mapM Sexp.declaration, ← defs.mapM Sexp.definition⟩
  | _ => throw "expected core-program version 1"

end GneissCore
