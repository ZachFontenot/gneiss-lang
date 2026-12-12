use crate::span::Span;
use crate::vm::prims::PrimOp;

/// Maximum accepted nesting at the Core trust boundary.
pub const MAX_CORE_DEPTH: usize = 1024;

// Stable & revision-level identities
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeId(pub u64); // SCC-aware content-addressed / revision-distinct ADT identity
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CtorId {
    pub ty: TypeId,
    pub tag: u16,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DefId(pub String); // Canonical "module.path.name"
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TyVarId(pub u32);

// Explicit Core Types (prenex rank-1 in Stage 0)
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CoreType {
    Var(TyVarId),
    Prim(PrimType),
    Vec(Box<CoreType>),
    Fiber(Box<CoreType>),
    Chan(Box<CoreType>),
    IntMap(Box<CoreType>),
    StrMap(Box<CoreType>),
    Adt(TypeId, Vec<CoreType>),        // Fully applied type constructor
    Fun(Box<CoreType>, Box<CoreType>), // Unary function A -> B
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeScheme {
    pub vars: Vec<TyVarId>, // Universally quantified type params
    pub body: CoreType,
}

// Core Declarations
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CoreTypeDecl {
    pub id: TypeId,
    pub name: String,
    pub params: Vec<TyVarId>,
    pub ctors: Vec<CoreCtorDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CoreCtorDecl {
    pub id: CtorId,
    pub name: String,
    pub fields: Vec<CoreType>, // May reference enclosing `params`
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CoreDef {
    pub id: DefId,
    pub scheme: TypeScheme, // `scheme.vars` are scoped over `body`
    pub body: CoreExpr,     // Typed against `scheme.body`
    pub deps: Vec<DepRef>,  // Declared global & type dependencies
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DepRef {
    Def {
        id: DefId,
        expected_scheme: TypeScheme,
    },
    Type {
        id: TypeId,
    },
}

// Explicitly-Typed Core Expressions
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CoreExpr {
    Lit {
        val: Literal,
        span: Span,
    },
    Local {
        id: LocalId,
        ty_args: Vec<CoreType>,
        span: Span,
    },
    Global {
        id: DefId,
        ty_args: Vec<CoreType>,
        span: Span,
    },
    Ctor {
        id: CtorId,
        ty_args: Vec<CoreType>,
        span: Span,
    },
    Prim {
        op: PrimOp,
        ty_args: Vec<CoreType>,
        span: Span,
    },

    Lam {
        param: LocalId,
        param_ty: CoreType,
        body: Box<CoreExpr>,
        span: Span,
    },
    App {
        func: Box<CoreExpr>,
        arg: Box<CoreExpr>,
        span: Span,
    },

    // Polymorphic or monomorphic local binding:
    // binds `id : forall ty_params. val_ty`
    Let {
        id: LocalId,
        ty_params: Vec<TyVarId>,
        val_ty: CoreType,
        rhs: Box<CoreExpr>,
        body: Box<CoreExpr>,
        span: Span,
    },

    // Mutually recursive group: every rhs MUST be a syntactic Lam.
    // `ty_params` are shared across the SCC: monomorphic within RHS bodies,
    // universally quantified for all bindings in `body`.
    LetRec {
        ty_params: Vec<TyVarId>,
        bindings: Vec<CoreRecBinding>,
        body: Box<CoreExpr>,
        span: Span,
    },

    If {
        cond: Box<CoreExpr>,
        then_br: Box<CoreExpr>,
        else_br: Box<CoreExpr>,
        span: Span,
    },

    // Flat single-level case (decision trees compiled by front end)
    Case {
        scrutinee: Box<CoreExpr>,
        scrutinee_ty: CoreType,
        result_ty: CoreType,
        arms: Vec<CoreCaseArm>,
        default: Option<Box<CoreExpr>>,
        span: Span,
    },

    VecLit {
        elem_ty: CoreType,
        elems: Vec<CoreExpr>,
        span: Span,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CoreRecBinding {
    pub id: LocalId,
    pub ty: CoreType,  // Must be CoreType::Fun(_, _)
    pub rhs: CoreExpr, // Must be CoreExpr::Lam { .. }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CoreCaseArm {
    Ctor {
        ctor: CtorId,
        binders: Vec<(LocalId, CoreType)>, // Exact field types after ty_arg substitution
        body: CoreExpr,
    },
    Lit {
        lit: Literal,
        body: CoreExpr,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrimType {
    Int,
    Bool,
    Unit,
    Char,
    String,
    Switch,
    Source,
    Sink,
    Clock,
    Fs,
    Net,
    Bytes,
}
impl PrimType {
    pub fn name(self) -> &'static str {
        match self {
            Self::Int => "Int",
            Self::Bool => "Bool",
            Self::Unit => "Unit",
            Self::Char => "Char",
            Self::String => "String",
            Self::Switch => "Switch",
            Self::Source => "Source",
            Self::Sink => "Sink",
            Self::Clock => "Clock",
            Self::Fs => "Fs",
            Self::Net => "Net",
            Self::Bytes => "Bytes",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "Int" => Self::Int,
            "Bool" => Self::Bool,
            "Unit" => Self::Unit,
            "Char" => Self::Char,
            "String" => Self::String,
            "Switch" => Self::Switch,
            "Source" => Self::Source,
            "Sink" => Self::Sink,
            "Clock" => Self::Clock,
            "Fs" => Self::Fs,
            "Net" => Self::Net,
            "Bytes" => Self::Bytes,
            _ => return None,
        })
    }
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Literal {
    Int(i64),
    Bool(bool),
    Unit,
    Char(char),
    String(String),
}
impl Literal {
    pub fn ty(&self) -> CoreType {
        CoreType::Prim(match self {
            Self::Int(_) => PrimType::Int,
            Self::Bool(_) => PrimType::Bool,
            Self::Unit => PrimType::Unit,
            Self::Char(_) => PrimType::Char,
            Self::String(_) => PrimType::String,
        })
    }
}
impl CoreType {
    pub fn fun(a: Self, b: Self) -> Self {
        Self::Fun(Box::new(a), Box::new(b))
    }
    pub fn vec(a: Self) -> Self {
        Self::Vec(Box::new(a))
    }
}
impl TypeScheme {
    pub fn mono(body: CoreType) -> Self {
        Self { vars: vec![], body }
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoreProgram {
    pub types: Vec<CoreTypeDecl>,
    pub defs: Vec<CoreDef>,
}

/// Wright's syntactic value restriction: expressions guaranteed to evaluate
/// without invoking user functions or effectful/allocating primitives.
pub fn is_non_expansive(expr: &CoreExpr) -> bool {
    use CoreExpr::*;
    match expr {
        Lit { .. }
        | Local { .. }
        | Global { .. }
        | Ctor { .. }
        | Prim { .. }
        | Lam { .. } => true,
        VecLit { elems, .. } => elems.iter().all(is_non_expansive),
        App { func, arg, .. } => is_non_expansive(arg) && is_ctor_app_spine(func),
        Let { rhs, body, .. } => is_non_expansive(rhs) && is_non_expansive(body),
        LetRec { body, .. } => is_non_expansive(body),
        If {
            cond,
            then_br,
            else_br,
            ..
        } => is_non_expansive(cond) && is_non_expansive(then_br) && is_non_expansive(else_br),
        Case {
            scrutinee,
            arms,
            default,
            ..
        } => {
            is_non_expansive(scrutinee)
                && arms.iter().all(|arm| match arm {
                    CoreCaseArm::Ctor { body, .. } | CoreCaseArm::Lit { body, .. } => {
                        is_non_expansive(body)
                    }
                })
                && default.as_deref().is_none_or(is_non_expansive)
        }
    }
}

fn is_ctor_app_spine(expr: &CoreExpr) -> bool {
    match expr {
        CoreExpr::Ctor { .. } => true,
        CoreExpr::App { func, arg, .. } => is_non_expansive(arg) && is_ctor_app_spine(func),
        _ => false,
    }
}
