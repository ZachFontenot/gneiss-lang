use crate::{
    core::ir::{CoreType, CtorId, DefId, PrimType, TypeId},
    span::{FileId, Span},
    vm::prims::PrimId,
};
use std::{collections::BTreeMap, path::PathBuf};

pub use crate::core::ir::Literal as LirLit;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LirVar(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LirFnId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LirGlobalId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SpanId(pub u32);

/// Representation at a binding site. Int may box, and Adt may be immediate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LirType {
    Int,
    Bool,
    Char,
    Unit,
    String,
    Bytes,
    Vec,
    Adt(TypeId),
    Fun,
    Map,
    Opaque,
    Poly,
    /// Number of external slots in a borrowed closure environment.
    Env(u32),
}

impl From<&CoreType> for LirType {
    fn from(ty: &CoreType) -> Self {
        use CoreType::*;
        match ty {
            Prim(PrimType::Int) => Self::Int,
            Prim(PrimType::Bool) => Self::Bool,
            Prim(PrimType::Char) => Self::Char,
            Prim(PrimType::Unit) => Self::Unit,
            Prim(PrimType::String) => Self::String,
            Prim(PrimType::Bytes) => Self::Bytes,
            Prim(_) | Fiber(_) | Chan(_) => Self::Opaque,
            IntMap(_) | StrMap(_) => Self::Map,
            Vec(_) => Self::Vec,
            Adt(id, _) => Self::Adt(*id),
            Fun(..) => Self::Fun,
            Var(_) => Self::Poly,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LirProgram {
    pub types: BTreeMap<TypeId, TypeLayout>,
    pub functions: Vec<LirFn>,
    pub globals: Vec<LirGlobal>,
    pub init_order: Vec<LirGlobalId>,
    pub spans: Vec<Span>,
    /// Filled by the source driver; standalone Core carries only file IDs.
    pub files: BTreeMap<FileId, PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeLayout {
    pub id: TypeId,
    pub ctors: BTreeMap<u16, CtorLayout>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CtorLayout {
    pub id: CtorId,
    pub arity: usize,
    pub nullary: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LirGlobal {
    pub id: DefId,
    pub is_function: bool,
    pub init_fn: LirFnId,
    pub direct_fn: Option<LirFnId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LirFn {
    pub params: Vec<LirParam>,
    pub result_ty: LirType,
    pub body: LirExpr,
    pub span: SpanId,
    /// Primitive PAP shims use the saturating caller's span for traps.
    pub use_call_span: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LirParam {
    pub var: LirVar,
    pub ty: LirType,
    pub is_env: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LirExpr {
    Let {
        var: LirVar,
        ty: LirType,
        op: LirOp,
        body: Box<LirExpr>,
    },
    /// Non-tail branch join. Return in `value` yields to `var`, never
    /// returns from the function. Keeps the continuation linear and ops atomic.
    Join {
        var: LirVar,
        ty: LirType,
        value: Box<LirExpr>,
        body: Box<LirExpr>,
    },
    If {
        cond: LirVar,
        then_br: Box<LirExpr>,
        else_br: Box<LirExpr>,
        result_ty: LirType,
    },
    Case {
        scrutinee: LirVar,
        scrutinee_ty: LirType,
        arms: Vec<LirCaseArm>,
        default: Option<Box<LirExpr>>,
        result_ty: LirType,
    },
    Return(LirVar),
    TailCallDirect {
        func: LirFnId,
        args: Vec<LirVar>,
        span: SpanId,
    },
    TailApply {
        func: LirVar,
        args: Vec<LirVar>,
        span: SpanId,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LirCaseArm {
    Ctor {
        ctor: CtorId,
        binders: Vec<(LirVar, LirType)>,
        body: LirExpr,
    },
    Lit {
        lit: LirLit,
        body: LirExpr,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LirOp {
    Lit(LirLit),
    LoadGlobal {
        global: LirGlobalId,
        span: SpanId,
    },
    MakeAdt {
        ctor: CtorId,
        fields: Vec<LirVar>,
    },
    MakeVec {
        elems: Vec<LirVar>,
    },
    MakeSharedEnv {
        captures: Vec<LirVar>,
    },
    ProjectEnv {
        env: LirVar,
        index: u32,
    },
    MakePap {
        func: LirFnId,
        total_arity: u16,
        captured_args: Vec<LirVar>,
    },
    CallDirect {
        func: LirFnId,
        args: Vec<LirVar>,
        span: SpanId,
    },
    Apply {
        func: LirVar,
        args: Vec<LirVar>,
        span: SpanId,
    },
    Prim {
        op: PrimId,
        args: Vec<LirVar>,
        span: SpanId,
    },
    Alias(LirVar),
}
