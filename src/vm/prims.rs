//! The single primitive signature table, shared by inference and independent verification.
use crate::core::ir::*;
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrimOp(pub String);
pub const OPTION: TypeId = TypeId(1);
pub const RESULT: TypeId = TypeId(2);
pub const PAIR: TypeId = TypeId(3);
pub const NAMES: &[&str] = &[
    "+",
    "-",
    "*",
    "/",
    "mod",
    "neg",
    "int=",
    "int<",
    "int<=",
    "int>",
    "int>=",
    "int->str",
    "str->int",
    "not",
    "bool=",
    "char=",
    "char<",
    "char->int",
    "int->char",
    "str=",
    "str<",
    "str-concat",
    "str-byte-len",
    "str-byte-at",
    "str-slice-bytes",
    "str->chars",
    "chars->str",
    "vec-len",
    "vec-get",
    "vec-get-opt",
    "vec-push",
    "vec-concat",
    "vec-slice",
    "vec-map",
    "vec-fold",
    "vec-from-fn",
    "int-map-empty",
    "int-map-get",
    "int-map-insert",
    "int-map-remove",
    "int-map-entries",
    "str-map-empty",
    "str-map-get",
    "str-map-insert",
    "str-map-remove",
    "str-map-entries",
    "panic",
    "io-read-file",
    "io-write-file",
    "io-is-file?",
    "io-print",
    "io-println",
    "io-eprintln",
    "io-read-line",
];
/// Allocation-free primitive identity used by the VM. The string-based signature
/// API remains the compiler and verifier's source of type information.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrimId {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Neg,
    IntEq,
    IntLt,
    IntLe,
    IntGt,
    IntGe,
    IntToStr,
    StrToInt,
    Not,
    BoolEq,
    CharEq,
    CharLt,
    CharToInt,
    IntToChar,
    StrEq,
    StrLt,
    StrConcat,
    StrByteLen,
    StrByteAt,
    StrSliceBytes,
    StrToChars,
    CharsToStr,
    VecLen,
    VecGet,
    VecGetOpt,
    VecPush,
    VecConcat,
    VecSlice,
    VecMap,
    VecFold,
    VecFromFn,
    IntMapEmpty,
    IntMapGet,
    IntMapInsert,
    IntMapRemove,
    IntMapEntries,
    StrMapEmpty,
    StrMapGet,
    StrMapInsert,
    StrMapRemove,
    StrMapEntries,
    Panic,
    IoReadFile,
    IoWriteFile,
    IoIsFile,
    IoPrint,
    IoPrintln,
    IoEprintln,
    IoReadLine,
}
impl PrimId {
    pub fn from_op(op: &PrimOp) -> Option<Self> {
        Some(match op.0.as_str() {
            "+" => Self::Add,
            "-" => Self::Sub,
            "*" => Self::Mul,
            "/" => Self::Div,
            "mod" => Self::Mod,
            "neg" => Self::Neg,
            "int=" => Self::IntEq,
            "int<" => Self::IntLt,
            "int<=" => Self::IntLe,
            "int>" => Self::IntGt,
            "int>=" => Self::IntGe,
            "int->str" => Self::IntToStr,
            "str->int" => Self::StrToInt,
            "not" => Self::Not,
            "bool=" => Self::BoolEq,
            "char=" => Self::CharEq,
            "char<" => Self::CharLt,
            "char->int" => Self::CharToInt,
            "int->char" => Self::IntToChar,
            "str=" => Self::StrEq,
            "str<" => Self::StrLt,
            "str-concat" => Self::StrConcat,
            "str-byte-len" => Self::StrByteLen,
            "str-byte-at" => Self::StrByteAt,
            "str-slice-bytes" => Self::StrSliceBytes,
            "str->chars" => Self::StrToChars,
            "chars->str" => Self::CharsToStr,
            "vec-len" => Self::VecLen,
            "vec-get" => Self::VecGet,
            "vec-get-opt" => Self::VecGetOpt,
            "vec-push" => Self::VecPush,
            "vec-concat" => Self::VecConcat,
            "vec-slice" => Self::VecSlice,
            "vec-map" => Self::VecMap,
            "vec-fold" => Self::VecFold,
            "vec-from-fn" => Self::VecFromFn,
            "int-map-empty" => Self::IntMapEmpty,
            "int-map-get" => Self::IntMapGet,
            "int-map-insert" => Self::IntMapInsert,
            "int-map-remove" => Self::IntMapRemove,
            "int-map-entries" => Self::IntMapEntries,
            "str-map-empty" => Self::StrMapEmpty,
            "str-map-get" => Self::StrMapGet,
            "str-map-insert" => Self::StrMapInsert,
            "str-map-remove" => Self::StrMapRemove,
            "str-map-entries" => Self::StrMapEntries,
            "panic" => Self::Panic,
            "io-read-file" => Self::IoReadFile,
            "io-write-file" => Self::IoWriteFile,
            "io-is-file?" => Self::IoIsFile,
            "io-print" => Self::IoPrint,
            "io-println" => Self::IoPrintln,
            "io-eprintln" => Self::IoEprintln,
            "io-read-line" => Self::IoReadLine,
            _ => return None,
        })
    }
    pub const fn arity(self) -> usize {
        match self {
            Self::Add => 2,
            Self::Sub => 2,
            Self::Mul => 2,
            Self::Div => 2,
            Self::Mod => 2,
            Self::Neg => 1,
            Self::IntEq => 2,
            Self::IntLt => 2,
            Self::IntLe => 2,
            Self::IntGt => 2,
            Self::IntGe => 2,
            Self::IntToStr => 1,
            Self::StrToInt => 1,
            Self::Not => 1,
            Self::BoolEq => 2,
            Self::CharEq => 2,
            Self::CharLt => 2,
            Self::CharToInt => 1,
            Self::IntToChar => 1,
            Self::StrEq => 2,
            Self::StrLt => 2,
            Self::StrConcat => 2,
            Self::StrByteLen => 1,
            Self::StrByteAt => 2,
            Self::StrSliceBytes => 3,
            Self::StrToChars => 1,
            Self::CharsToStr => 1,
            Self::VecLen => 1,
            Self::VecGet => 2,
            Self::VecGetOpt => 2,
            Self::VecPush => 2,
            Self::VecConcat => 2,
            Self::VecSlice => 3,
            Self::VecMap => 2,
            Self::VecFold => 3,
            Self::VecFromFn => 2,
            Self::IntMapEmpty => 0,
            Self::IntMapGet => 2,
            Self::IntMapInsert => 3,
            Self::IntMapRemove => 2,
            Self::IntMapEntries => 1,
            Self::StrMapEmpty => 0,
            Self::StrMapGet => 2,
            Self::StrMapInsert => 3,
            Self::StrMapRemove => 2,
            Self::StrMapEntries => 1,
            Self::Panic => 1,
            Self::IoReadFile => 1,
            Self::IoWriteFile => 2,
            Self::IoIsFile => 1,
            Self::IoPrint => 1,
            Self::IoPrintln => 1,
            Self::IoEprintln => 1,
            Self::IoReadLine => 1,
        }
    }
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Mod => "mod",
            Self::Neg => "neg",
            Self::IntEq => "int=",
            Self::IntLt => "int<",
            Self::IntLe => "int<=",
            Self::IntGt => "int>",
            Self::IntGe => "int>=",
            Self::IntToStr => "int->str",
            Self::StrToInt => "str->int",
            Self::Not => "not",
            Self::BoolEq => "bool=",
            Self::CharEq => "char=",
            Self::CharLt => "char<",
            Self::CharToInt => "char->int",
            Self::IntToChar => "int->char",
            Self::StrEq => "str=",
            Self::StrLt => "str<",
            Self::StrConcat => "str-concat",
            Self::StrByteLen => "str-byte-len",
            Self::StrByteAt => "str-byte-at",
            Self::StrSliceBytes => "str-slice-bytes",
            Self::StrToChars => "str->chars",
            Self::CharsToStr => "chars->str",
            Self::VecLen => "vec-len",
            Self::VecGet => "vec-get",
            Self::VecGetOpt => "vec-get-opt",
            Self::VecPush => "vec-push",
            Self::VecConcat => "vec-concat",
            Self::VecSlice => "vec-slice",
            Self::VecMap => "vec-map",
            Self::VecFold => "vec-fold",
            Self::VecFromFn => "vec-from-fn",
            Self::IntMapEmpty => "int-map-empty",
            Self::IntMapGet => "int-map-get",
            Self::IntMapInsert => "int-map-insert",
            Self::IntMapRemove => "int-map-remove",
            Self::IntMapEntries => "int-map-entries",
            Self::StrMapEmpty => "str-map-empty",
            Self::StrMapGet => "str-map-get",
            Self::StrMapInsert => "str-map-insert",
            Self::StrMapRemove => "str-map-remove",
            Self::StrMapEntries => "str-map-entries",
            Self::Panic => "panic",
            Self::IoReadFile => "io-read-file",
            Self::IoWriteFile => "io-write-file",
            Self::IoIsFile => "io-is-file?",
            Self::IoPrint => "io-print",
            Self::IoPrintln => "io-println",
            Self::IoEprintln => "io-eprintln",
            Self::IoReadLine => "io-read-line",
        }
    }
}
pub fn signature(op: &PrimOp) -> Option<TypeScheme> {
    use CoreType as T;
    use PrimType::*;
    let i = T::Prim(Int);
    let b = T::Prim(Bool);
    let c = T::Prim(Char);
    let s = T::Prim(String);
    let u = T::Prim(Unit);
    let a = T::Var(TyVarId(0));
    let z = T::Var(TyVarId(1));
    let v = T::vec(a.clone());
    let opt = |t| T::Adt(OPTION, vec![t]);
    let res = |t| T::Adt(RESULT, vec![s.clone(), t]);
    let mut n = 0;
    let ts = match op.0.as_str() {
        "+" | "-" | "*" | "/" | "mod" => vec![i.clone(), i.clone(), i],
        "neg" => vec![i.clone(), i],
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
        "vec-slice" => {
            n = 1;
            vec![i.clone(), i, v.clone(), v]
        }
        "vec-map" => {
            n = 2;
            vec![T::fun(a, z.clone()), v, T::vec(z)]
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
