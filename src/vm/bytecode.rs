use crate::{
    core::ir::*,
    span::Span,
    vm::{heap::GlobalId, prims::PrimId},
};
use std::collections::BTreeMap;
#[derive(Clone, Debug)]
pub enum Instruction {
    Literal(Literal),
    Local(usize),
    Global(GlobalId),
    Ctor(CtorId, usize),
    Prim(PrimId),
    Closure {
        code: usize,
        multi: Option<(u16, usize)>,
        captures: Vec<usize>,
    },
    Rec(Vec<RecBinding>),
    Bind(usize),
    Unbind(Vec<usize>),
    Apply {
        tail: bool,
        span: Span,
    },
    ApplyN {
        arity: u16,
        tail: bool,
        span: Span,
    },
    CallPrim {
        op: PrimId,
        span: Span,
        tail: bool,
    },
    MakeAdt(CtorId, u16),
    Vector(usize),
    Branch {
        yes: usize,
        no: usize,
    },
    Jump(usize),
    Case {
        arms: Vec<(Test, usize)>,
        default: Option<usize>,
    },
    Return,
}
#[derive(Clone, Debug)]
pub struct RecBinding {
    pub slot: usize,
    pub code: usize,
    pub multi: Option<(u16, usize)>,
    pub captures: Vec<usize>,
}
#[derive(Clone, Debug)]
pub enum Test {
    Ctor(CtorId, Vec<usize>),
    Lit(Literal),
}
#[derive(Clone, Debug, Default)]
pub struct Code {
    pub arity: usize,
    pub locals: usize,
    pub instructions: Vec<Instruction>,
}
/// Immutable definition-to-code dispatch table for one evaluation generation.
/// Compatible generations preserve the name registry and its GlobalIds; only
/// code targets change. New definitions must append IDs, never renumber them.
/// Closures hold code indices directly and therefore pin their code revision.
#[derive(Clone, Debug, Default)]
pub struct GenTable {
    pub definitions: BTreeMap<DefId, GlobalId>,
    pub code: Vec<usize>,
    pub names: Vec<DefId>,
}
#[derive(Clone, Debug)]
pub struct Program {
    pub code: Vec<Code>,
    pub generation: GenTable,
    pub initializers: Vec<DefId>,
    pub functions: std::collections::BTreeSet<DefId>,
}
