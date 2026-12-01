use crate::{core::ir::Literal, span::Span};
#[derive(Clone, Debug, PartialEq)]
pub struct Type {
    pub kind: TypeKind,
    pub span: Span,
}
#[derive(Clone, Debug, PartialEq)]
pub enum TypeKind {
    Name(String),
    App(Box<Type>, Box<Type>),
    Fun(Box<Type>, Box<Type>),
}
#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub enum ExprKind {
    Lit(Literal),
    Var(String),
    Vec(Vec<Expr>),
    Fn(Vec<Param>, Body),
    MatchFn(Vec<FnClause>),
    App(Box<Expr>, Box<Expr>),
    Let(Vec<(Pattern, Expr)>, Body),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    Match(Box<Expr>, Vec<Clause>),
    Pipeline(Vec<Expr>),
    Ascribe(Box<Expr>, Type),
}
#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub annotation: Option<Type>,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub struct Pattern {
    pub kind: PatternKind,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub enum PatternKind {
    Wild,
    Bind(String, Option<Type>),
    Lit(Literal),
    Ctor(String, Vec<Pattern>),
}
#[derive(Clone, Debug)]
pub struct Body {
    pub defs: Vec<Definition>,
    pub exprs: Vec<Expr>,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub struct Definition {
    pub decl_span: Option<Span>,
    pub name: String,
    pub annotation: Option<Type>,
    pub value: Expr,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub struct Clause {
    pub pattern: Pattern,
    pub body: Body,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub struct FnClause {
    pub patterns: Vec<Pattern>,
    pub body: Body,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub struct TypeDecl {
    pub name: String,
    pub params: Vec<String>,
    pub ctors: Vec<CtorDecl>,
    pub record_fields: Option<Vec<String>>,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub struct CtorDecl {
    pub name: String,
    pub fields: Vec<Type>,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub struct Import {
    pub module: String,
    pub mode: ImportMode,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub enum ImportMode {
    Qualified(Option<String>),
    Selective(Vec<String>),
}
#[derive(Clone, Debug)]
pub struct Module {
    pub name: String,
    pub imports: Vec<Import>,
    pub exports: Option<Vec<String>>,
    pub types: Vec<TypeDecl>,
    pub defs: Vec<Definition>,
    pub span: Span,
}
