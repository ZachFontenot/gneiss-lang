import GneissCore.Runtime

namespace GneissCore

def intInRange (n : Int) : Bool := -9223372036854775808 ≤ n && n ≤ 9223372036854775807

def checkedInt (n : Int) : PrimOutcome :=
  if intInRange n then .val (.lit (.int n)) else .trap .integerOverflow

def sliceInBounds (start stop : Int) (size : Nat) : Bool :=
  0 ≤ start && start ≤ stop && stop ≤ Int.ofNat size

def utf8Boundary (s : String) (index : Nat) : Bool :=
  index == s.utf8ByteSize || (index < s.utf8ByteSize &&
    ((s.toUTF8[index]!).toNat < 128 || 192 ≤ (s.toUTF8[index]!).toNat))

def parseInt64 (s : String) : Option Int :=
  let parsed := match s.toList with
    | '+' :: digits => (String.ofList digits).toNat?.map Int.ofNat
    | _ => s.toInt?
  parsed.filter intInRange

private def charsOfValues (values : List RuntimeValue) : Option (List Char) :=
  values.mapM (fun | .lit (.char c) => some c | _ => none)

/-- Allocate the complete destination before copying the chunks in order. -/
def concatBytes (chunks : List ByteArray) : ByteArray :=
  let capacity := chunks.foldl (fun size chunk => size + chunk.size) 0
  chunks.foldl (fun dest chunk => chunk.copySlice 0 dest dest.size chunk.size)
    (ByteArray.emptyWithCapacity capacity)

def optionIndex (found : Option Nat) : RuntimeValue :=
  optionValue (found.map (fun index => .lit (.int index)))

def indexOfByte (byte start : Int) (contents : ByteArray) : PrimOutcome :=
  if byte < 0 || 255 < byte then .trap .invalidByte
  else if sliceInBounds 0 start contents.size then
    .val (optionIndex (contents.findIdx? (· == byte.toNat.toUInt8) start.toNat))
  else .trap .bytesOutOfBounds

/-- Try each candidate offset, comparing in place. The final offset is a
    candidate too, so an empty needle matches at the end of the haystack. -/
private def findBytes (needle haystack : ByteArray) (start : Nat) : Option Nat := Id.run do
  if fits : needle.size ≤ haystack.size then
    for candidate : pos in [start:haystack.size - needle.size + 1] do
      let mut matched := true
      for offset : i in [:needle.size] do
        have : pos < haystack.size - needle.size + 1 := candidate.upper
        have : i < needle.size := offset.upper
        if haystack[pos + i]'(by omega) != needle[i] then
          matched := false
          break
      if matched then return some pos
  return none

def indexOfBytes (needle : ByteArray) (start : Int) (haystack : ByteArray) : PrimOutcome :=
  if sliceInBounds 0 start haystack.size then
    .val (optionIndex (findBytes needle haystack start.toNat))
  else .trap .bytesOutOfBounds

/-- Pure primitives execute concretely. A missing result denotes an arity or
    runtime-tag mismatch, never a language trap. Higher-order primitives are
    handled by machine continuations rather than this leaf evaluator. -/
def evalPurePrim (op : String) (args : List RuntimeValue) : Option PrimOutcome :=
  match op, args with
  | "+", [.lit (.int a), .lit (.int b)] => some (checkedInt (a + b))
  | "-", [.lit (.int a), .lit (.int b)] => some (checkedInt (a - b))
  | "*", [.lit (.int a), .lit (.int b)] => some (checkedInt (a * b))
  | "/", [.lit (.int a), .lit (.int b)] =>
    some (if b == 0 then .trap .divisionByZero else checkedInt (a.tdiv b))
  | "mod", [.lit (.int a), .lit (.int b)] =>
    some (if b == 0 then .trap .divisionByZero
      else if a == -9223372036854775808 && b == -1 then .trap .integerOverflow
      else checkedInt (a.tmod b))
  | "neg", [.lit (.int a)] => some (checkedInt (-a))
  | "bit-and", [.lit (.int a), .lit (.int b)] =>
    some (.val (.lit (.int ((Int64.ofInt a &&& Int64.ofInt b).toInt))))
  | "bit-or", [.lit (.int a), .lit (.int b)] =>
    some (.val (.lit (.int ((Int64.ofInt a ||| Int64.ofInt b).toInt))))
  | "bit-xor", [.lit (.int a), .lit (.int b)] =>
    some (.val (.lit (.int ((Int64.ofInt a ^^^ Int64.ofInt b).toInt))))
  | "bit-not", [.lit (.int a)] => some (.val (.lit (.int ((~~~Int64.ofInt a).toInt))))
  | "bit-shl", [.lit (.int count), .lit (.int value)] =>
    some (if 0 ≤ count && count < 64 then
      .val (.lit (.int ((Int64.ofInt value <<< Int64.ofInt count).toInt))) else .trap .invalidShift)
  | "bit-shr", [.lit (.int count), .lit (.int value)] =>
    some (if 0 ≤ count && count < 64 then
      .val (.lit (.int ((Int64.ofInt value >>> Int64.ofInt count).toInt))) else .trap .invalidShift)
  | "bit-ushr", [.lit (.int count), .lit (.int value)] =>
    some (if 0 ≤ count && count < 64 then
      .val (.lit (.int ((UInt64.ofInt value >>> UInt64.ofInt count).toInt64.toInt)))
      else .trap .invalidShift)
  | "int=", [.lit (.int a), .lit (.int b)] => some (.val (.lit (.bool (a == b))))
  | "int<", [.lit (.int a), .lit (.int b)] => some (.val (.lit (.bool (a < b))))
  | "int<=", [.lit (.int a), .lit (.int b)] => some (.val (.lit (.bool (a ≤ b))))
  | "int>", [.lit (.int a), .lit (.int b)] => some (.val (.lit (.bool (a > b))))
  | "int>=", [.lit (.int a), .lit (.int b)] => some (.val (.lit (.bool (a ≥ b))))
  | "int->str", [.lit (.int a)] => some (.val (.lit (.string (toString a))))
  | "str->int", [.lit (.string s)] =>
    some (.val (optionValue (parseInt64 s |>.map (fun n => .lit (.int n)))))
  | "not", [.lit (.bool a)] => some (.val (.lit (.bool (!a))))
  | "bool=", [.lit (.bool a), .lit (.bool b)] => some (.val (.lit (.bool (a == b))))
  | "char=", [.lit (.char a), .lit (.char b)] => some (.val (.lit (.bool (a == b))))
  | "char<", [.lit (.char a), .lit (.char b)] => some (.val (.lit (.bool (a < b))))
  | "char->int", [.lit (.char c)] => some (.val (.lit (.int c.toNat)))
  | "int->char", [.lit (.int n)] =>
    some (.val (optionValue (if 0 ≤ n && n ≤ 0x10ffff && !(0xd800 ≤ n && n ≤ 0xdfff)
      then some (.lit (.char (Char.ofNat n.toNat))) else none)))
  | "str=", [.lit (.string a), .lit (.string b)] => some (.val (.lit (.bool (a == b))))
  | "str<", [.lit (.string a), .lit (.string b)] => some (.val (.lit (.bool (a < b))))
  | "str-concat", [.lit (.string a), .lit (.string b)] => some (.val (.lit (.string (a ++ b))))
  | "str-byte-len", [.lit (.string s)] => some (.val (.lit (.int s.utf8ByteSize)))
  | "str-byte-at", [.lit (.int i), .lit (.string s)] =>
    some (if 0 ≤ i && i < Int.ofNat s.utf8ByteSize then
      .val (.lit (.int (s.toUTF8[i.toNat]!).toNat)) else .trap .outOfBounds)
  | "str-slice-bytes", [.lit (.int start), .lit (.int stop), .lit (.string s)] =>
    some (if sliceInBounds start stop s.utf8ByteSize then
      if utf8Boundary s start.toNat && utf8Boundary s stop.toNat then
        match String.fromUTF8? (s.toUTF8.extract start.toNat stop.toNat) with
        | some part => .val (.lit (.string part))
        | none => .trap .invalidUtf8Boundary
      else .trap .invalidUtf8Boundary
      else .trap .outOfBounds)
  | "str->chars", [.lit (.string s)] =>
    some (.val (.vec (s.toList.map (fun c => .lit (.char c)))))
  | "chars->str", [.vec values] =>
    (charsOfValues values).map (fun cs => .val (.lit (.string (String.ofList cs))))
  | "bytes-singleton", [.lit (.int byte)] =>
    some (if 0 ≤ byte ∧ byte ≤ 255 then .val (.bytes ⟨#[byte.toNat.toUInt8]⟩)
      else .trap .invalidByte)
  | "bytes-from-str", [.lit (.string s)] => some (.val (.bytes s.toUTF8))
  | "bytes-to-str", [.bytes b] => some (match String.fromUTF8? b with
    | some s => .val (resultValue (.ok (.lit (.string s))))
    | none => .val (resultValue (.error "invalid UTF-8")))
  | "bytes-len", [.bytes b] => some (.val (.lit (.int b.size)))
  | "bytes-get", [.lit (.int i), .bytes b] =>
    some (if valid : 0 ≤ i ∧ i.toNat < b.size then
      .val (.lit (.int (b[i.toNat]'valid.2).toNat)) else .trap .bytesOutOfBounds)
  | "bytes-slice", [.lit (.int start), .lit (.int stop), .bytes b] =>
    some (if sliceInBounds start stop b.size then
      .val (.bytes (b.extract start.toNat stop.toNat)) else .trap .bytesOutOfBounds)
  | "bytes-concat", [.bytes a, .bytes b] => some (.val (.bytes (a ++ b)))
  | "bytes-concat-many", [.vec values] =>
    (values.mapM (fun | RuntimeValue.bytes b => some b | _ => none)).map
      (fun chunks => .val (.bytes (concatBytes chunks)))
  | "bytes-eq", [.bytes a, .bytes b] => some (.val (.lit (.bool (a == b))))
  | "bytes-index-of-byte", [.lit (.int byte), .lit (.int start), .bytes b] =>
    some (indexOfByte byte start b)
  | "bytes-index-of", [.bytes needle, .lit (.int start), .bytes b] =>
    some (indexOfBytes needle start b)
  | "bytes-compact", [.bytes b] => some (.val (.bytes b))
  | "str-index-of-byte", [.lit (.int byte), .lit (.int start), .lit (.string s)] =>
    some (indexOfByte byte start s.toUTF8)
  | "vec-len", [.vec values] => some (.val (.lit (.int values.length)))
  | "vec-get", [.lit (.int i), .vec values] =>
    some (match if 0 ≤ i then values[i.toNat]? else none with
      | some value => .val value | none => .trap .outOfBounds)
  | "vec-get-opt", [.lit (.int i), .vec values] =>
    some (.val (optionValue (if 0 ≤ i then values[i.toNat]? else none)))
  | "vec-push", [value, .vec values] => some (.val (.vec (values ++ [value])))
  | "vec-concat", [.vec a, .vec b] => some (.val (.vec (a ++ b)))
  | "vec-slice", [.lit (.int start), .lit (.int stop), .vec values] =>
    some (if sliceInBounds start stop values.length then
      .val (.vec ((values.drop start.toNat).take (stop - start).toNat)) else .trap .outOfBounds)
  | "int-map-empty", [] => some (.val (.intMap []))
  | "str-map-empty", [] => some (.val (.strMap []))
  | "int-map-len", [.intMap entries] => some (.val (.lit (.int entries.length)))
  | "str-map-len", [.strMap entries] => some (.val (.lit (.int entries.length)))
  | "int-map-get", [.lit (.int key), .intMap entries] =>
    some (.val (optionValue (lookup key entries)))
  | "str-map-get", [.lit (.string key), .strMap entries] =>
    some (.val (optionValue (lookup key entries)))
  | "int-map-insert", [.lit (.int key), value, .intMap entries] =>
    some (.val (.intMap (((key, value) :: entries.filter (fun e => e.1 != key)).mergeSort
      (fun a b => a.1 ≤ b.1))))
  | "str-map-insert", [.lit (.string key), value, .strMap entries] =>
    some (.val (.strMap (((key, value) :: entries.filter (fun e => e.1 != key)).mergeSort
      (fun a b => a.1 ≤ b.1))))
  | "int-map-remove", [.lit (.int key), .intMap entries] =>
    some (.val (.intMap (entries.filter (fun e => e.1 != key))))
  | "str-map-remove", [.lit (.string key), .strMap entries] =>
    some (.val (.strMap (entries.filter (fun e => e.1 != key))))
  | "int-map-entries", [.intMap entries] =>
    some (.val (.vec (entries.map (fun (key, value) => .adt ⟨PAIR, 0⟩ [.lit (.int key), value]))))
  | "str-map-entries", [.strMap entries] =>
    some (.val (.vec (entries.map (fun (key, value) => .adt ⟨PAIR, 0⟩ [.lit (.string key), value]))))
  | "panic", [.lit (.string message)] => some (.trap (.panic message))
  | _, _ => none

/-- Host operations still require the ABI's argument shapes before the host can
    report a failure. Ill-tagged calls do not acquire a trap transition. -/
inductive HostIoArgs : String → List RuntimeValue → Prop where
  | readFile : HostIoArgs "io-read-file" [.lit (.string path)]
  | writeFile : HostIoArgs "io-write-file" [.lit (.string path), .lit (.string contents)]
  | readBytes : HostIoArgs "io-read-bytes" [.lit (.string path)]
  | writeBytes : HostIoArgs "io-write-bytes" [.lit (.string path), .bytes contents]
  | isFile : HostIoArgs "io-is-file?" [.lit (.string path)]
  | print : op ∈ ["io-print", "io-println", "io-eprintln"] →
      HostIoArgs op [.lit (.string text)]
  | readLine : HostIoArgs "io-read-line" [.lit .unit]

/-- Runtime tags visible to the scheduler at the erased primitive boundary. A
    quantified input has no required tag. Payload types remain on the typed
    scheduler side, including the result of a select handler. -/
inductive AbiTag where
  | scalar (p : PrimType)
  | nominal (n : TypeId)
  | function | vector | intMap | strMap | channel | task | arm
  deriving DecidableEq

def CoreType.abiTag : CoreType → Option AbiTag
  | .prim p => some (.scalar p)
  | .adt n _ => some (.nominal n)
  | .var _ => none
  | .fun _ _ => some .function
  | .vec _ => some .vector
  | .intMap _ => some .intMap
  | .strMap _ => some .strMap
  | .chan _ => some .channel
  | .task _ => some .task
  | .selectArm _ => some .arm

def RuntimeValue.abiTag : RuntimeValue → AbiTag
  | .lit (.int _) => .scalar .int
  | .lit (.bool _) => .scalar .bool
  | .lit (.string _) => .scalar .string
  | .lit (.char _) => .scalar .char
  | .lit .unit => .scalar .unit
  | .bytes _ => .scalar .bytes
  | .scope _ => .scalar .scope
  | .chan _ => .channel
  | .task _ => .task
  | .selectArm _ => .arm
  | .globalVal _ | .closure .. | .recClosure .. | .ctor .. | .prim .. => .function
  | .adt tag _ => .nominal tag.ty
  | .vec _ => .vector
  | .intMap _ => .intMap
  | .strMap _ => .strMap

def abiInputs : CoreType → List CoreType
  | .fun a b => a :: abiInputs b
  | _ => []

def abiOutput : CoreType → CoreType
  | .fun _ b => abiOutput b
  | ty => ty

def concurrencyOps : List String :=
  ["task-spawn", "task-await", "task-cancel", "task-done", "with-scope", "scope-spawn",
   "sleep", "chan-new", "chan-send", "chan-recv", "chan-try-send", "chan-try-recv",
   "chan-close", "select-recv", "select-send", "select-after", "select", "try-select"]

/-- A vector of select arms must contain arm handles, including when several
    occurrences refer to the same handle. A quantified input remains opaque. -/
def AbiArg : CoreType → RuntimeValue → Prop
  | .vec a, value => ∃ elems, value = .vec elems ∧ ∀ elem ∈ elems, AbiArg a elem
  | t, value => ∀ tag, t.abiTag = some tag → value.abiTag = tag

inductive AbiArgsMatch : List RuntimeValue → List CoreType → Prop where
  | nil : AbiArgsMatch [] []
  | cons : AbiArg t v →
      AbiArgsMatch rest inputs → AbiArgsMatch (v :: rest) (t :: inputs)

/-- As for HostIoArgs, neither a wrong arity nor a malformed handle acquires a
    host transition. Inspect the uninstantiated ABI so a function-valued result
    is never mistaken for an extra input. -/
def SchedulerArgs (op : String) (args : List RuntimeValue) : Prop :=
  op ∈ concurrencyOps ∧ ∃ scheme, primSignature op = some scheme ∧
    AbiArgsMatch args (abiInputs scheme.body)

/-- Replies independent of an external Gneiss payload. The host owns handle
    allocation, readiness, and scope lifetime. Payload-bearing replies use the
    typed scheduler boundary in ConcurrencyHost. -/
inductive SchedulerReply : String → List RuntimeValue → PrimOutcome → Prop where
  | spawn : SchedulerReply "task-spawn" [thunk] (.val (.task handle))
  | cancel : SchedulerReply "task-cancel" [.task handle] (.val (.lit .unit))
  | doneChannel : SchedulerReply "task-done" [.task handle] (.val (.chan channel))
  | scopedSpawn : SchedulerReply "scope-spawn" [.scope scope, thunk] (.val (.task handle))
  | closedScope : SchedulerReply "scope-spawn" [.scope scope, thunk] (.trap .closedScope)
  | sleep : 0 ≤ n → SchedulerReply "sleep" [.lit (.int n)] (.val (.lit .unit))
  | invalidSleep : n < 0 → SchedulerReply "sleep" [.lit (.int n)] (.trap .negativeDuration)
  | newChannel : 0 ≤ n → SchedulerReply "chan-new" [.lit (.int n)] (.val (.chan handle))
  | invalidCapacity : n < 0 → SchedulerReply "chan-new" [.lit (.int n)] (.trap .negativeCapacity)
  | send : SchedulerReply "chan-send" [msg, .chan channel] (.val (.lit (.bool sent)))
  | trySend (answer : Option Bool) : SchedulerReply "chan-try-send" [msg, .chan channel]
      (.val (optionValue (answer.map fun b => .lit (.bool b))))
  | close : SchedulerReply "chan-close" [.chan channel] (.val (.lit .unit))
  | recvArm : SchedulerReply "select-recv" [handler, .chan channel] (.val (.selectArm handle))
  | sendArm : SchedulerReply "select-send" [msg, handler, .chan channel] (.val (.selectArm handle))
  | timerArm : 0 ≤ n → SchedulerReply "select-after" [.lit (.int n), handler] (.val (.selectArm handle))
  | invalidTimer : n < 0 → SchedulerReply "select-after" [.lit (.int n), handler] (.trap .negativeDuration)
  | emptySelect : SchedulerReply "select" [.vec []] (.trap .emptySelect)

/-- Host I/O is nondeterministic only in its externally supplied result. Every
    successful result has the exact ABI shape; errors are explicit language
    Result values or host-I/O traps. -/
inductive PrimStep : String → List RuntimeValue → PrimOutcome → Prop where
  | pure : evalPurePrim op args = some outcome → PrimStep op args outcome
  | readFile : PrimStep "io-read-file" [.lit (.string path)]
      (.val (resultValue (.ok (.lit (.string contents)))))
  | readFileError : PrimStep "io-read-file" [.lit (.string path)]
      (.val (resultValue (.error message)))
  | writeFile : PrimStep "io-write-file" [.lit (.string path), .lit (.string contents)]
      (.val (resultValue (.ok (.lit .unit))))
  | writeFileError : PrimStep "io-write-file" [.lit (.string path), .lit (.string contents)]
      (.val (resultValue (.error message)))
  | readBytes : PrimStep "io-read-bytes" [.lit (.string path)]
      (.val (resultValue (.ok (.bytes contents))))
  | readBytesError : PrimStep "io-read-bytes" [.lit (.string path)]
      (.val (resultValue (.error message)))
  | writeBytes : PrimStep "io-write-bytes" [.lit (.string path), .bytes contents]
      (.val (resultValue (.ok (.lit .unit))))
  | writeBytesError : PrimStep "io-write-bytes" [.lit (.string path), .bytes contents]
      (.val (resultValue (.error message)))
  | isFile : PrimStep "io-is-file?" [.lit (.string path)] (.val (.lit (.bool answer)))
  | print : op ∈ ["io-print", "io-println", "io-eprintln"] →
      PrimStep op [.lit (.string text)] (.val (.lit .unit))
  | readLine {line : Option String} : PrimStep "io-read-line" [.lit .unit]
      (.val (optionValue (line.map (fun s => .lit (.string s)))))
  | scheduler : SchedulerArgs op args → SchedulerReply op args outcome → PrimStep op args outcome
  | sandbox : SchedulerArgs op args → PrimStep op args (.trap .concurrencyDisabled)
  | hostTrap : HostIoArgs op args → PrimStep op args (.trap (.hostIo message))

end GneissCore
