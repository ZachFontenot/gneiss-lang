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
