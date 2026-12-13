//! The frozen seed's ambient primitive policy differs from the self-hosted user
//! prelude. Adapt only that policy before comparing resolver/service metadata;
//! ASTs, declarations, imported values, nominal types and source spans stay exact.
use gneiss::{
    resolve::{Program, ValueRef},
    vm::prims::PrimOp,
};
use std::collections::BTreeMap;

pub fn user_values(values: &BTreeMap<String, ValueRef>) -> BTreeMap<String, ValueRef> {
    let mut out: BTreeMap<_, _> = values
        .iter()
        .filter(|(_, value)| !matches!(value, ValueRef::Prim(_)))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    for name in [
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
        "panic",
        "io-read-file",
        "io-write-file",
        "io-is-file?",
        "io-print",
        "io-println",
        "io-eprintln",
        "io-read-line",
        "io-read-bytes",
        "io-write-bytes",
        "with-switch",
        "switch-on-release",
        "fiber-fork",
        "fiber-fork-daemon",
        "fiber-await",
        "fiber-cancel",
        "fiber-yield",
        "chan-make",
        "chan-send",
        "chan-recv",
        "chan-try-send",
        "chan-try-recv",
        "chan-close",
        "select",
        "flow-read",
        "flow-read-until",
        "flow-write",
        "flow-close",
        "flow-close-source",
        "clock-now-ms",
        "clock-sleep-ms",
        "with-env",
        "mock-clock",
        "mock-source",
        "mock-sink",
        "mock-contents",
        "mock-env",
        "fs-subdir",
        "fs-read",
        "fs-write",
        "net-connect",
        "net-listen",
        "net-local-addr",
        "net-accept",
        "net-close",
    ] {
        out.entry(name.into())
            .or_insert_with(|| ValueRef::Prim(PrimOp(name.into())));
    }
    for (name, prim) in [
        ("len", "vec-len"),
        ("get", "vec-get"),
        ("get-opt", "vec-get-opt"),
        ("push", "vec-push"),
        ("map", "vec-map"),
        ("filter", "vec-filter"),
        ("filter-map", "vec-filter-map"),
        ("any?", "vec-any?"),
        ("all?", "vec-all?"),
        ("find", "vec-find"),
        ("fold", "vec-fold"),
    ] {
        out.entry(name.into())
            .or_insert_with(|| ValueRef::Prim(PrimOp(prim.into())));
    }
    out
}

pub fn curate(program: &mut Program) {
    for module in &mut program.modules {
        if !module.name.starts_with("gneiss.") {
            module.values = user_values(&module.values);
        }
    }
}
