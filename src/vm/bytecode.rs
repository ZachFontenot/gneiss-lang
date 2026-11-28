use crate::{core::ir::*, span::Span, vm::prims::PrimOp};
use std::collections::BTreeMap;
#[derive(Clone, Debug)]
pub enum Instruction {
    Literal(Literal),
    Local(LocalId),
    Global(DefId),
    Ctor(CtorId, usize),
    Prim(PrimOp),
    Closure {
        code: usize,
        param: LocalId,
        captures: Vec<LocalId>,
    },
    Rec(Vec<(LocalId, usize, LocalId, Vec<LocalId>)>),
    Bind(LocalId),
    Unbind(Vec<LocalId>),
    Apply {
        tail: bool,
        span: Span,
    },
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
pub enum Test {
    Ctor(CtorId, Vec<LocalId>),
    Lit(Literal),
}
#[derive(Clone, Debug, Default)]
pub struct Code {
    pub instructions: Vec<Instruction>,
}
/// Immutable definition-to-code dispatch table for one evaluation generation.
#[derive(Clone, Debug, Default)]
pub struct GenTable {
    pub definitions: BTreeMap<DefId, usize>,
}
#[derive(Clone, Debug)]
pub struct Program {
    pub code: Vec<Code>,
    pub generation: GenTable,
    pub initializers: Vec<DefId>,
    pub functions: std::collections::BTreeSet<DefId>,
}
