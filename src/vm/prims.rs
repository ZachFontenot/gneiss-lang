//! The single primitive signature table, shared by inference and independent verification.
use crate::core::ir::*;
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrimOp(pub String);
pub const OPTION: TypeId = TypeId(1);
pub const RESULT: TypeId = TypeId(2);
pub const PAIR: TypeId = TypeId(3);
pub const FIBER_ERROR: TypeId = TypeId(4);
pub const CHAN_ERROR: TypeId = TypeId(5);
pub const SELECT_CASE: TypeId = TypeId(6);
pub const SELECT_RESULT: TypeId = TypeId(7);
pub const ENV: TypeId = TypeId(8);
pub(crate) const ENV_FIELDS: [(&str, PrimType); 5] = [
    ("clock", PrimType::Clock),
    ("fs", PrimType::Fs),
    ("net", PrimType::Net),
    ("stdin", PrimType::Source),
    ("stdout", PrimType::Sink),
];
// Keep primitive identity, spelling and arity in one declarative table.
macro_rules! primitives {
    ($( $id:ident => ($name:literal, $arity:literal), )*
     @concurrency $( $cid:ident => ($cname:literal, $carity:literal), )*) => {
        pub const NAMES: &[&str] = &[$($name,)* $($cname,)*];
        pub fn is_concurrency(name: &str) -> bool {
            matches!(name, $($cname)|*)
        }
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum PrimId { $($id,)* $($cid,)* }
        impl PrimId {
            pub fn from_op(op: &PrimOp) -> Option<Self> {
                match op.0.as_str() { $($name => Some(Self::$id),)* $($cname => Some(Self::$cid),)* _ => None }
            }
            pub const fn arity(self) -> usize {
                match self { $(Self::$id => $arity,)* $(Self::$cid => $carity,)* }
            }
            pub const fn name(self) -> &'static str {
                match self { $(Self::$id => $name,)* $(Self::$cid => $cname,)* }
            }
        }
    };
}
primitives! {
    Add => ("+", 2),
    Sub => ("-", 2),
    Mul => ("*", 2),
    Div => ("/", 2),
    Mod => ("mod", 2),
    Neg => ("neg", 1),
    IntEq => ("int=", 2),
    IntLt => ("int<", 2),
    IntLe => ("int<=", 2),
    IntGt => ("int>", 2),
    IntGe => ("int>=", 2),
    IntToStr => ("int->str", 1),
    StrToInt => ("str->int", 1),
    Not => ("not", 1),
    BoolEq => ("bool=", 2),
    CharEq => ("char=", 2),
    CharLt => ("char<", 2),
    CharToInt => ("char->int", 1),
    IntToChar => ("int->char", 1),
    StrEq => ("str=", 2),
    StrLt => ("str<", 2),
    StrConcat => ("str-concat", 2),
    StrByteLen => ("str-byte-len", 1),
    StrByteAt => ("str-byte-at", 2),
    StrSliceBytes => ("str-slice-bytes", 3),
    StrToChars => ("str->chars", 1),
    CharsToStr => ("chars->str", 1),
    VecLen => ("vec-len", 1),
    VecGet => ("vec-get", 2),
    VecGetOpt => ("vec-get-opt", 2),
    VecPush => ("vec-push", 2),
    VecConcat => ("vec-concat", 2),
    VecConcatAll => ("vec-concat-all", 1),
    VecSlice => ("vec-slice", 3),
    VecMap => ("vec-map", 2),
    VecFilter => ("vec-filter", 2),
    VecFilterMap => ("vec-filter-map", 2),
    VecAny => ("vec-any?", 2),
    VecAll => ("vec-all?", 2),
    VecFind => ("vec-find", 2),
    VecFold => ("vec-fold", 3),
    VecFromFn => ("vec-from-fn", 2),
    IntMapEmpty => ("int-map-empty", 0),
    IntMapGet => ("int-map-get", 2),
    IntMapInsert => ("int-map-insert", 3),
    IntMapRemove => ("int-map-remove", 2),
    IntMapEntries => ("int-map-entries", 1),
    StrMapEmpty => ("str-map-empty", 0),
    StrMapGet => ("str-map-get", 2),
    StrMapInsert => ("str-map-insert", 3),
    StrMapRemove => ("str-map-remove", 2),
    StrMapEntries => ("str-map-entries", 1),
    Panic => ("panic", 1),
    IoReadFile => ("io-read-file", 1),
    IoWriteFile => ("io-write-file", 2),
    IoIsFile => ("io-is-file?", 1),
    IoPrint => ("io-print", 1),
    IoPrintln => ("io-println", 1),
    IoEprintln => ("io-eprintln", 1),
    IoReadLine => ("io-read-line", 1),
    BitAnd => ("bit-and", 2),
    BitOr => ("bit-or", 2),
    BitXor => ("bit-xor", 2),
    BitNot => ("bit-not", 1),
    BitShl => ("bit-shl", 2),
    BitShr => ("bit-shr", 2),
    BitUshr => ("bit-ushr", 2),
    IntMapLen => ("int-map-len", 1),
    StrMapLen => ("str-map-len", 1),
    BytesSingleton => ("bytes-singleton", 1),
    BytesFromStr => ("bytes-from-str", 1),
    BytesToStr => ("bytes-to-str", 1),
    BytesLen => ("bytes-len", 1),
    BytesGet => ("bytes-get", 2),
    BytesSlice => ("bytes-slice", 3),
    BytesConcat => ("bytes-concat", 2),
    BytesConcatMany => ("bytes-concat-many", 1),
    BytesEq => ("bytes-eq", 2),
    BytesIndexOfByte => ("bytes-index-of-byte", 3),
    BytesIndexOf => ("bytes-index-of", 3),
    BytesCompact => ("bytes-compact", 1),
    StrIndexOfByte => ("str-index-of-byte", 3),
    IoReadBytes => ("io-read-bytes", 1),
    IoWriteBytes => ("io-write-bytes", 2),
    @concurrency
    WithSwitch => ("with-switch", 1),
    SwitchOnRelease => ("switch-on-release", 2),
    FiberFork => ("fiber-fork", 2),
    FiberForkDaemon => ("fiber-fork-daemon", 2),
    FiberAwait => ("fiber-await", 1),
    FiberCancel => ("fiber-cancel", 1),
    FiberYield => ("fiber-yield", 1),
    ChanMake => ("chan-make", 1),
    ChanSend => ("chan-send", 2),
    ChanRecv => ("chan-recv", 1),
    ChanTrySend => ("chan-try-send", 2),
    ChanTryRecv => ("chan-try-recv", 1),
    ChanClose => ("chan-close", 1),
    Select => ("select", 1),
    FlowRead => ("flow-read", 2),
    FlowReadUntil => ("flow-read-until", 3),
    FlowWrite => ("flow-write", 2),
    FlowClose => ("flow-close", 1),
    FlowCloseSource => ("flow-close-source", 1),
    ClockNowMs => ("clock-now-ms", 1),
    ClockSleepMs => ("clock-sleep-ms", 2),
    WithEnv => ("with-env", 1),
    MockClock => ("mock-clock", 1),
    MockSource => ("mock-source", 1),
    MockSink => ("mock-sink", 1),
    MockContents => ("mock-contents", 1),
    MockEnv => ("mock-env", 3),
    FsSubdir => ("fs-subdir", 2),
    FsRead => ("fs-read", 3),
    FsWrite => ("fs-write", 3),
    NetConnect => ("net-connect", 3),
    NetListen => ("net-listen", 2),
    NetLocalAddr => ("net-local-addr", 1),
    NetAccept => ("net-accept", 2),
    NetClose => ("net-close", 1),
}
pub fn signature(op: &PrimOp) -> Option<TypeScheme> {
    use CoreType as T;
    use PrimType::*;
    let i = T::Prim(Int);
    let b = T::Prim(Bool);
    let c = T::Prim(Char);
    let s = T::Prim(String);
    let bytes = T::Prim(Bytes);
    let u = T::Prim(Unit);
    let a = T::Var(TyVarId(0));
    let z = T::Var(TyVarId(1));
    let v = T::vec(a.clone());
    let opt = |t| T::Adt(OPTION, vec![t]);
    let res = |t| T::Adt(RESULT, vec![s.clone(), t]);
    let connection = || res(T::Adt(PAIR, vec![T::Prim(Source), T::Prim(Sink)]));
    let fiber_result = |t| T::Adt(RESULT, vec![T::Adt(FIBER_ERROR, vec![]), t]);
    let chan_result = |t| T::Adt(RESULT, vec![T::Adt(CHAN_ERROR, vec![]), t]);
    let mut n = 0;
    let ts = match op.0.as_str() {
        "+" | "-" | "*" | "/" | "mod" | "bit-and" | "bit-or" | "bit-xor" | "bit-shl"
        | "bit-shr" | "bit-ushr" => vec![i.clone(), i.clone(), i],
        "neg" | "bit-not" => vec![i.clone(), i],
        "int=" | "int<" | "int<=" | "int>" | "int>=" => vec![i.clone(), i, b],
        "int->str" => vec![i, s],
        "str->int" => vec![s, opt(i)],
        "not" => vec![b.clone(), b],
        "bool=" => vec![b.clone(), b.clone(), b],
        "char=" | "char<" => vec![c.clone(), c, b],
        "char->int" => vec![c, i],
        "int->char" => vec![i, opt(c)],
        "str=" | "str<" => vec![s.clone(), s, b],
        "str-concat" => vec![s.clone(), s.clone(), s],
        "str-byte-len" => vec![s, i],
        "bytes-singleton" => vec![i, bytes],
        "bytes-from-str" => vec![s, bytes],
        "bytes-to-str" => vec![bytes, res(s.clone())],
        "bytes-len" => vec![bytes, i],
        "bytes-get" => vec![i.clone(), bytes, i],
        "bytes-slice" => vec![i.clone(), i, bytes.clone(), bytes],
        "bytes-concat" => vec![bytes.clone(), bytes.clone(), bytes],
        "bytes-concat-many" => vec![T::vec(bytes.clone()), bytes],
        "bytes-eq" => vec![bytes.clone(), bytes, b],
        "bytes-index-of-byte" => vec![i.clone(), i.clone(), bytes, opt(i)],
        "bytes-index-of" => vec![bytes.clone(), i.clone(), bytes, opt(i)],
        "bytes-compact" => vec![bytes.clone(), bytes],
        "str-index-of-byte" => vec![i.clone(), i.clone(), s, opt(i)],
        "io-read-bytes" => vec![s.clone(), res(bytes)],
        "io-write-bytes" => vec![s.clone(), bytes, res(u)],
        "with-switch" => {
            n = 1;
            vec![T::fun(T::Prim(Switch), a.clone()), fiber_result(a)]
        }
        "switch-on-release" => vec![T::Prim(Switch), T::fun(u.clone(), u.clone()), u],
        "fiber-fork" | "fiber-fork-daemon" => {
            n = 1;
            vec![T::Prim(Switch), T::fun(u, a.clone()), T::Fiber(Box::new(a))]
        }
        "fiber-await" => {
            n = 1;
            vec![T::Fiber(Box::new(a.clone())), fiber_result(a)]
        }
        "fiber-cancel" => {
            n = 1;
            vec![T::Fiber(Box::new(a)), u]
        }
        "fiber-yield" => vec![u.clone(), u],
        "chan-make" => {
            n = 1;
            vec![i, T::Chan(Box::new(a))]
        }
        "chan-send" | "chan-try-send" => {
            n = 1;
            let result = chan_result(u);
            vec![
                T::Chan(Box::new(a.clone())),
                a,
                if op.0 == "chan-send" {
                    result
                } else {
                    opt(result)
                },
            ]
        }
        "chan-recv" | "chan-try-recv" => {
            n = 1;
            let result = chan_result(a.clone());
            vec![
                T::Chan(Box::new(a)),
                if op.0 == "chan-recv" {
                    result
                } else {
                    opt(result)
                },
            ]
        }
        "chan-close" => {
            n = 1;
            vec![T::Chan(Box::new(a)), u]
        }
        "select" => {
            n = 1;
            vec![
                T::vec(T::Adt(SELECT_CASE, vec![a.clone()])),
                T::Adt(SELECT_RESULT, vec![a]),
            ]
        }
        "flow-read" => vec![T::Prim(Source), i, res(bytes)],
        "flow-read-until" => vec![T::Prim(Source), bytes.clone(), i, res(bytes)],
        "flow-write" => vec![T::Prim(Sink), bytes, res(u)],
        "flow-close" => vec![T::Prim(Sink), res(u)],
        "flow-close-source" => vec![T::Prim(Source), res(u)],
        "clock-now-ms" => vec![T::Prim(Clock), i],
        "clock-sleep-ms" => vec![T::Prim(Clock), i, u],
        "with-env" => {
            n = 1;
            vec![T::fun(T::Adt(ENV, vec![]), a.clone()), a]
        }
        "mock-clock" => vec![i, T::Prim(Clock)],
        "mock-source" => vec![bytes, T::Prim(Source)],
        "mock-sink" => vec![u, T::Prim(Sink)],
        "mock-contents" => vec![T::Prim(Sink), bytes],
        "mock-env" => vec![
            T::Prim(Clock),
            T::Prim(Source),
            T::Prim(Sink),
            T::Adt(ENV, vec![]),
        ],
        "fs-subdir" => vec![T::Prim(Fs), s.clone(), res(T::Prim(Fs))],
        "fs-read" => vec![T::Prim(Fs), s.clone(), i, res(bytes)],
        "fs-write" => vec![T::Prim(Fs), s.clone(), bytes, res(u)],
        "net-connect" => vec![T::Prim(Net), s.clone(), i, connection()],
        "net-listen" => vec![T::Prim(Net), s.clone(), res(T::Prim(Net))],
        "net-local-addr" => vec![T::Prim(Net), res(s.clone())],
        "net-accept" => vec![T::Prim(Net), i, connection()],
        "net-close" => vec![T::Prim(Net), res(u)],
        "str-byte-at" => vec![i.clone(), s, i],
        "str-slice-bytes" => vec![i.clone(), i, s.clone(), s],
        "str->chars" => vec![s, T::vec(c)],
        "chars->str" => vec![T::vec(c), s],
        "vec-len" => {
            n = 1;
            vec![v, i]
        }
        "vec-get" => {
            n = 1;
            vec![i, v, a]
        }
        "vec-get-opt" => {
            n = 1;
            vec![i, v, opt(a)]
        }
        "vec-push" => {
            n = 1;
            vec![a, v.clone(), v]
        }
        "vec-concat" => {
            n = 1;
            vec![v.clone(), v.clone(), v]
        }
        "vec-concat-all" => {
            n = 1;
            vec![T::vec(v.clone()), v]
        }
        "vec-slice" => {
            n = 1;
            vec![i.clone(), i, v.clone(), v]
        }
        "vec-map" => {
            n = 2;
            vec![T::fun(a, z.clone()), v, T::vec(z)]
        }
        "vec-filter" => {
            n = 1;
            vec![T::fun(a, b), v.clone(), v]
        }
        "vec-filter-map" => {
            n = 2;
            vec![T::fun(a, opt(z.clone())), v, T::vec(z)]
        }
        "vec-any?" | "vec-all?" => {
            n = 1;
            vec![T::fun(a, b.clone()), v, b]
        }
        "vec-find" => {
            n = 1;
            vec![T::fun(a.clone(), b), v, opt(a)]
        }
        "vec-fold" => {
            n = 2;
            vec![T::fun(z.clone(), T::fun(a, z.clone())), z.clone(), v, z]
        }
        "vec-from-fn" => {
            n = 1;
            vec![i.clone(), T::fun(i, a), v]
        }
        "panic" => {
            n = 1;
            vec![s, a]
        }
        "io-read-file" => vec![s.clone(), res(s.clone())],
        "io-write-file" => vec![s.clone(), s.clone(), res(u)],
        "io-is-file?" => vec![s, b],
        "io-print" | "io-println" | "io-eprintln" => vec![s, u],
        "io-read-line" => vec![u, opt(s)],
        name if name.starts_with("int-map-") || name.starts_with("str-map-") => {
            n = 1;
            let (key, map, method) = if let Some(method) = name.strip_prefix("int-map-") {
                (i, T::IntMap(Box::new(a.clone())), method)
            } else {
                (
                    s,
                    T::StrMap(Box::new(a.clone())),
                    name.strip_prefix("str-map-")?,
                )
            };
            match method {
                "empty" => vec![map],
                "len" => vec![map, T::Prim(Int)],
                "get" => vec![key, map, opt(a)],
                "insert" => vec![key, a, map.clone(), map],
                "remove" => vec![key, map.clone(), map],
                "entries" => vec![map, T::vec(T::Adt(PAIR, vec![key, a]))],
                _ => return None,
            }
        }
        _ => return None,
    };
    let mut it = ts.into_iter().rev();
    let mut body = it.next()?;
    for arg in it {
        body = T::fun(arg, body)
    }
    Some(TypeScheme {
        vars: (0..n).map(TyVarId).collect(),
        body,
    })
}
pub fn prelude_types() -> Vec<CoreTypeDecl> {
    use CoreType as T;
    let a = CoreType::Var(TyVarId(0));
    let b = CoreType::Var(TyVarId(1));
    [
        (
            OPTION,
            "Option",
            vec![TyVarId(0)],
            vec![("None", vec![]), ("Some", vec![a.clone()])],
        ),
        (
            RESULT,
            "Result",
            vec![TyVarId(0), TyVarId(1)],
            vec![("Err", vec![a.clone()]), ("Ok", vec![b.clone()])],
        ),
        (
            PAIR,
            "Pair",
            vec![TyVarId(0), TyVarId(1)],
            vec![("Pair", vec![a, b])],
        ),
        (
            FIBER_ERROR,
            "FiberError",
            vec![],
            vec![
                ("Trapped", vec![T::Prim(PrimType::String)]),
                ("Cancelled", vec![]),
            ],
        ),
        (
            CHAN_ERROR,
            "ChanError",
            vec![],
            vec![("ChanClosed", vec![])],
        ),
        (
            SELECT_CASE,
            "SelectCase",
            vec![TyVarId(0)],
            vec![
                (
                    "Send",
                    vec![T::Chan(Box::new(T::Var(TyVarId(0)))), T::Var(TyVarId(0))],
                ),
                ("Recv", vec![T::Chan(Box::new(T::Var(TyVarId(0))))]),
            ],
        ),
        (
            SELECT_RESULT,
            "SelectResult",
            vec![TyVarId(0)],
            vec![
                (
                    "Sent",
                    vec![
                        T::Prim(PrimType::Int),
                        T::Adt(
                            RESULT,
                            vec![T::Adt(CHAN_ERROR, vec![]), T::Prim(PrimType::Unit)],
                        ),
                    ],
                ),
                (
                    "Received",
                    vec![
                        T::Prim(PrimType::Int),
                        T::Adt(RESULT, vec![T::Adt(CHAN_ERROR, vec![]), T::Var(TyVarId(0))]),
                    ],
                ),
            ],
        ),
        (
            ENV,
            "Env",
            vec![],
            vec![(
                "Env",
                ENV_FIELDS.map(|(_, ty)| T::Prim(ty)).into(),
            )],
        ),
    ]
    .into_iter()
    .map(|(id, name, params, ctors)| CoreTypeDecl {
        id,
        name: name.into(),
        params,
        ctors: ctors
            .into_iter()
            .enumerate()
            .map(|(tag, (name, fields))| CoreCtorDecl {
                id: CtorId {
                    ty: id,
                    tag: tag as u16,
                },
                name: name.into(),
                fields,
            })
            .collect(),
        span: Default::default(),
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitive_ids_cover_names_and_match_signature_arities() {
        let mut ids = std::collections::BTreeSet::new();
        for name in NAMES {
            let op = PrimOp((*name).to_owned());
            let id = PrimId::from_op(&op).expect("primitive has a VM identity");
            assert!(ids.insert(id), "duplicate primitive identity for {name}");
            assert_eq!(id.name(), *name);
            let mut body = signature(&op).expect("primitive has a signature").body;
            let mut arity = 0;
            while let CoreType::Fun(_, result) = body {
                arity += 1;
                body = *result;
            }
            assert_eq!(id.arity(), arity, "arity mismatch for {name}");
        }
        assert_eq!(PrimId::from_op(&PrimOp("unknown".into())), None);
    }
}
