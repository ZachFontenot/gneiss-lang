use gneiss::{core::ir::Literal, span::Span, syntax::ast};

// A constructor-tagged comparison format shared by the Rust AST and VM values.
// Every record field, constructor, literal and byte span participates.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Node {
    C(String, Vec<Node>),
    V(Vec<Node>),
    S(String),
    I(i64),
    B(bool),
    Ch(char),
    U,
}
pub(super) fn c(name: &str, fields: Vec<Node>) -> Node {
    Node::C(name.into(), fields)
}
pub(super) trait Canon {
    fn canon(&self) -> Node;
}
impl Canon for String {
    fn canon(&self) -> Node {
        Node::S(self.clone())
    }
}
impl<T: Canon> Canon for Vec<T> {
    fn canon(&self) -> Node {
        Node::V(self.iter().map(Canon::canon).collect())
    }
}
impl<T: Canon> Canon for Option<T> {
    fn canon(&self) -> Node {
        match self {
            Some(x) => c("Some", vec![x.canon()]),
            None => c("None", vec![]),
        }
    }
}
impl<T: Canon> Canon for Box<T> {
    fn canon(&self) -> Node {
        (**self).canon()
    }
}
impl<A: Canon, B: Canon> Canon for (A, B) {
    fn canon(&self) -> Node {
        c("Pair", vec![self.0.canon(), self.1.canon()])
    }
}
impl Canon for Span {
    fn canon(&self) -> Node {
        c(
            "Span",
            vec![
                Node::I(self.file_id.into()),
                Node::I(self.start.into()),
                Node::I(self.end.into()),
            ],
        )
    }
}
impl Canon for Literal {
    fn canon(&self) -> Node {
        match self {
            Self::Int(n) => c("LitInt", vec![Node::I(*n)]),
            Self::Bool(b) => c("LitBool", vec![Node::B(*b)]),
            Self::Unit => c("LitUnit", vec![]),
            Self::Char(ch) => c("LitChar", vec![Node::Ch(*ch)]),
            Self::String(s) => c("LitString", vec![s.canon()]),
        }
    }
}
macro_rules! record {
    ($ty:ty, $name:literal, $($field:ident),+) => { impl Canon for $ty { fn canon(&self) -> Node { c($name, vec![$(self.$field.canon()),+]) } } };
}
record!(ast::Type, "Type", kind, span);
record!(ast::Expr, "Expr", kind, span);
impl Canon for ast::Param {
    fn canon(&self) -> Node {
        c(
            "Param",
            vec![
                self.name.canon(),
                self.annotation.canon(),
                self.span.canon(),
                c("None", vec![]),
            ],
        )
    }
}
record!(ast::Pattern, "Pattern", kind, span);
record!(ast::Body, "Body", defs, exprs, span);
record!(
    ast::Definition,
    "Definition",
    name,
    annotation,
    value,
    span,
    decl_span
);
impl Canon for ast::Clause {
    fn canon(&self) -> Node {
        c(
            "Clause",
            vec![
                self.pattern.canon(),
                self.body.canon(),
                self.span.canon(),
                c("None", vec![]),
            ],
        )
    }
}
impl Canon for ast::FnClause {
    fn canon(&self) -> Node {
        c(
            "FnClause",
            vec![
                self.patterns.canon(),
                self.body.canon(),
                self.span.canon(),
                c("None", vec![]),
            ],
        )
    }
}
record!(
    ast::TypeDecl,
    "TypeDecl",
    name,
    params,
    ctors,
    record_fields,
    span
);
record!(ast::CtorDecl, "CtorDecl", name, fields, span);
record!(ast::Import, "Import", module, mode, span);
impl Canon for ast::TypeKind {
    fn canon(&self) -> Node {
        match self {
            Self::Name(n) => c("TypeName", vec![n.canon()]),
            Self::App(a, b) => c("TypeApp", vec![a.canon(), b.canon()]),
            Self::Fun(a, b) => c("TypeFun", vec![a.canon(), b.canon()]),
        }
    }
}
impl Canon for ast::PatternKind {
    fn canon(&self) -> Node {
        match self {
            Self::Wild => c("PatWild", vec![]),
            Self::Bind(n, t) => c("PatBind", vec![n.canon(), t.canon()]),
            Self::Lit(l) => c("PatLit", vec![l.canon()]),
            Self::Ctor(n, ps) => c("PatCtor", vec![n.canon(), ps.canon()]),
        }
    }
}
impl Canon for ast::ImportMode {
    fn canon(&self) -> Node {
        match self {
            Self::Qualified(a) => c("Qualified", vec![a.canon()]),
            Self::Selective(xs) => c("Selective", vec![xs.canon()]),
        }
    }
}
impl Canon for ast::ExprKind {
    fn canon(&self) -> Node {
        match self {
            Self::Lit(l) => c("ExprLit", vec![l.canon()]),
            Self::Var(n) => c("ExprVar", vec![n.canon()]),
            Self::Vec(xs) => c("ExprVec", vec![xs.canon()]),
            Self::Fn(ps, b) => c("ExprFn", vec![ps.canon(), b.canon()]),
            Self::MatchFn(cs) => c("ExprMatchFn", vec![cs.canon()]),
            Self::App(f, a) => c("ExprApp", vec![f.canon(), a.canon()]),
            Self::Let(bs, b) => c("ExprLet", vec![bs.canon(), b.canon()]),
            Self::If(a, b, d) => c("ExprIf", vec![a.canon(), b.canon(), d.canon()]),
            Self::Match(e, cs) => c("ExprMatch", vec![e.canon(), cs.canon()]),
            Self::Pipeline(xs) => c("ExprPipeline", vec![xs.canon()]),
            Self::Ascribe(e, t) => c("ExprAscribe", vec![e.canon(), t.canon()]),
        }
    }
}
