//! Canonical, versioned Core interchange. Parsing is structural; callers must verify Core.
use super::ir::*;
use crate::{
    diag::{Diagnostic, Result},
    span::{FileId, Span},
    syntax::lexer::{self, Delimiter, Sexp, SexpKind},
    vm::prims::PrimOp,
};

/// Syntax includes arm/vector wrappers and annotations beneath expression nodes.
/// Keep this distinct from the semantic type/expression limit enforced below.
pub const MAX_CORE_SYNTAX_DEPTH: usize = 4 * MAX_CORE_DEPTH + 8;

// A small output tree keeps escaping and layout independent of the Core schema.
enum Doc {
    Atom(String),
    List(char, Vec<Doc>),
}
fn a(s: impl ToString) -> Doc {
    Doc::Atom(s.to_string())
}
fn list(tag: &str, xs: Vec<Doc>) -> Doc {
    let mut out = vec![a(tag)];
    out.extend(xs);
    Doc::List('(', out)
}
fn vector<T>(xs: &[T], f: impl Fn(&T) -> Doc) -> Doc {
    Doc::List('[', xs.iter().map(f).collect())
}
fn string(s: &str) -> Doc {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c if c.is_control() => out.push_str(&format!("\\u{{{:x}}}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    a(out)
}
fn literal(l: &Literal) -> Doc {
    match l {
        Literal::Int(n) => a(n),
        Literal::Bool(b) => a(b),
        Literal::Unit => a("()"),
        Literal::String(s) => string(s),
        Literal::Char(c) => a(match c {
            ' ' => "#\\space".into(),
            '\n' => "#\\newline".into(),
            '\t' => "#\\tab".into(),
            '\r' => "#\\return".into(),
            c if c.is_control() || c.is_whitespace() || "()[];\"{}".contains(*c) => {
                format!("#\\u{{{:x}}}", *c as u32)
            }
            c => format!("#\\{c}"),
        }),
    }
}
fn tid(id: TypeId) -> Doc {
    string(&format!("{:016x}", id.0))
}
fn span(s: Span) -> Doc {
    vector(&[s.file_id, s.start, s.end], |n| a(n))
}
fn vars(v: &[TyVarId]) -> Doc {
    vector(v, |v| a(v.0))
}
fn ty(t: &CoreType) -> Doc {
    match t {
        CoreType::Var(v) => list("var", vec![a(v.0)]),
        CoreType::Prim(p) => list("prim", vec![string(p.name())]),
        CoreType::Vec(t) => list("vec", vec![ty(t)]),
        CoreType::Fiber(t) => list("fiber", vec![ty(t)]),
        CoreType::Chan(t) => list("chan", vec![ty(t)]),
        CoreType::IntMap(t) => list("int-map", vec![ty(t)]),
        CoreType::StrMap(t) => list("str-map", vec![ty(t)]),
        CoreType::Adt(id, ts) => list("adt", vec![tid(*id), vector(ts, ty)]),
        CoreType::Fun(x, y) => list("fun", vec![ty(x), ty(y)]),
    }
}
fn scheme(s: &TypeScheme) -> Doc {
    list("scheme", vec![vars(&s.vars), ty(&s.body)])
}
fn dep(d: &DepRef) -> Doc {
    match d {
        DepRef::Type { id } => list("type-dep", vec![tid(*id)]),
        DepRef::Def {
            id,
            expected_scheme,
        } => list("def-dep", vec![string(&id.0), scheme(expected_scheme)]),
    }
}
fn arm(ar: &CoreCaseArm) -> Doc {
    match ar {
        CoreCaseArm::Ctor {
            ctor,
            binders,
            body,
        } => list(
            "ctor-arm",
            vec![
                tid(ctor.ty),
                a(ctor.tag),
                vector(binders, |(id, t)| Doc::List('[', vec![a(id.0), ty(t)])),
                expr(body),
            ],
        ),
        CoreCaseArm::Lit { lit, body } => list("lit-arm", vec![literal(lit), expr(body)]),
    }
}
fn expr(e: &CoreExpr) -> Doc {
    match e {
        CoreExpr::Lit { val, span: s } => list("lit", vec![span(*s), literal(val)]),
        CoreExpr::Local {
            id,
            ty_args,
            span: s,
        } => list("local", vec![span(*s), a(id.0), vector(ty_args, ty)]),
        CoreExpr::Global {
            id,
            ty_args,
            span: s,
        } => list("global", vec![span(*s), string(&id.0), vector(ty_args, ty)]),
        CoreExpr::Ctor {
            id,
            ty_args,
            span: s,
        } => list(
            "ctor",
            vec![span(*s), tid(id.ty), a(id.tag), vector(ty_args, ty)],
        ),
        CoreExpr::Prim {
            op,
            ty_args,
            span: s,
        } => list("prim", vec![span(*s), string(&op.0), vector(ty_args, ty)]),
        CoreExpr::Lam {
            param,
            param_ty,
            body,
            span: s,
        } => list("lam", vec![span(*s), a(param.0), ty(param_ty), expr(body)]),
        CoreExpr::App { func, arg, span: s } => list("app", vec![span(*s), expr(func), expr(arg)]),
        CoreExpr::Let {
            id,
            ty_params,
            val_ty,
            rhs,
            body,
            span: s,
        } => list(
            "let",
            vec![
                span(*s),
                a(id.0),
                vars(ty_params),
                ty(val_ty),
                expr(rhs),
                expr(body),
            ],
        ),
        CoreExpr::LetRec {
            ty_params,
            bindings,
            body,
            span: s,
        } => list(
            "let-rec",
            vec![
                span(*s),
                vars(ty_params),
                vector(bindings, |b| {
                    list("rec", vec![a(b.id.0), ty(&b.ty), expr(&b.rhs)])
                }),
                expr(body),
            ],
        ),
        CoreExpr::If {
            cond,
            then_br,
            else_br,
            span: s,
        } => list(
            "if",
            vec![span(*s), expr(cond), expr(then_br), expr(else_br)],
        ),
        CoreExpr::Case {
            scrutinee,
            scrutinee_ty,
            result_ty,
            arms,
            default,
            span: s,
        } => list(
            "case",
            vec![
                span(*s),
                expr(scrutinee),
                ty(scrutinee_ty),
                ty(result_ty),
                vector(arms, arm),
                match default {
                    Some(e) => list("some", vec![expr(e)]),
                    None => list("none", vec![]),
                },
            ],
        ),
        CoreExpr::VecLit {
            elem_ty,
            elems,
            span: s,
        } => list("vec-lit", vec![span(*s), ty(elem_ty), vector(elems, expr)]),
    }
}
impl Doc {
    fn render(&self, out: &mut String, depth: usize) {
        match self {
            Self::Atom(s) => out.push_str(s),
            Self::List(open, xs) => {
                out.push(*open);
                let multiline = xs
                    .iter()
                    .any(|x| matches!(x,Self::List(_,v) if !v.is_empty()));
                for (i, x) in xs.iter().enumerate() {
                    if i > 0 {
                        if multiline {
                            out.push('\n');
                            out.push_str(&"  ".repeat(depth + 1));
                        } else {
                            out.push(' ');
                        }
                    }
                    x.render(out, depth + 1);
                }
                out.push(if *open == '(' { ')' } else { ']' });
            }
        }
    }
    fn render_compact(&self, out: &mut String) {
        match self {
            Self::Atom(s) => out.push_str(s),
            Self::List(open, xs) => {
                out.push(*open);
                for (i, x) in xs.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    x.render_compact(out);
                }
                out.push(if *open == '(' { ')' } else { ']' });
            }
        }
    }
}
fn type_decl_doc(t: &CoreTypeDecl) -> Doc {
    let mut xs = vec![tid(t.id), string(&t.name), vars(&t.params), span(t.span)];
    xs.extend(t.ctors.iter().map(|c| {
        list(
            "ctor",
            vec![a(c.id.tag), string(&c.name), vector(&c.fields, ty)],
        )
    }));
    list("type", xs)
}
pub fn format_scheme(s: &TypeScheme) -> String {
    let mut out = String::new();
    scheme(s).render_compact(&mut out);
    out
}
pub fn format_type_decl(decl: &CoreTypeDecl) -> String {
    let mut out = String::new();
    type_decl_doc(decl).render_compact(&mut out);
    out
}
/// Emit deterministic Core text, preserving declaration and dependency order.
pub fn format_core(program: &CoreProgram) -> String {
    let types = program.types.iter().map(type_decl_doc).collect();
    let defs = program
        .defs
        .iter()
        .map(|d| {
            list(
                "def",
                vec![
                    string(&d.id.0),
                    scheme(&d.scheme),
                    list("deps", d.deps.iter().map(dep).collect()),
                    span(d.span),
                    expr(&d.body),
                ],
            )
        })
        .collect();
    let doc = list(
        "core-program",
        vec![
            list("version", vec![a(1)]),
            list("types", types),
            list("defs", defs),
        ],
    );
    let mut out = String::new();
    doc.render(&mut out, 0);
    out.push('\n');
    out
}

fn err(s: &Sexp, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(s.span, message)
}
fn items(s: &Sexp, delimiter: Delimiter) -> Result<&[Sexp]> {
    match &s.kind {
        SexpKind::List(d, xs) if *d == delimiter => Ok(xs),
        _ => Err(err(
            s,
            format!(
                "expected {} list",
                if delimiter == Delimiter::Paren {
                    "parenthesized"
                } else {
                    "bracketed"
                }
            ),
        )),
    }
}
struct Form<'a> {
    source: &'a Sexp,
    tag: &'a Sexp,
    name: &'a str,
    rest: &'a [Sexp],
}
impl<'a> Form<'a> {
    fn new(s: &'a Sexp) -> Result<Self> {
        let xs = items(s, Delimiter::Paren)?;
        let (tag, rest) = xs
            .split_first()
            .ok_or_else(|| err(s, "expected tagged form"))?;
        let name = tag.atom().ok_or_else(|| err(tag, "expected form tag"))?;
        Ok(Self {
            source: s,
            tag,
            name,
            rest,
        })
    }
    fn named(s: &'a Sexp, name: &str) -> Result<Self> {
        let f = Self::new(s)?;
        if f.name != name {
            return Err(err(f.tag, format!("expected {name} tag")));
        }
        Ok(f)
    }
    fn next(&mut self) -> Result<&'a Sexp> {
        let (x, rest) = self
            .rest
            .split_first()
            .ok_or_else(|| err(self.source, format!("missing field in {}", self.name)))?;
        self.rest = rest;
        Ok(x)
    }
    fn end(&self) -> Result<()> {
        match self.rest.first() {
            Some(s) => Err(err(s, format!("unexpected field in {}", self.name))),
            None => Ok(()),
        }
    }
    fn unknown(&self, kind: &str) -> Diagnostic {
        err(self.tag, format!("unknown {kind} tag {:?}", self.name))
    }
}
fn text(s: &Sexp) -> Result<String> {
    match &s.kind {
        SexpKind::Lit(Literal::String(s)) => Ok(s.clone()),
        _ => Err(err(s, "expected String literal")),
    }
}
fn uint<T: TryFrom<i64>>(s: &Sexp, name: &str) -> Result<T> {
    if let SexpKind::Lit(Literal::Int(n)) = s.kind {
        if let Ok(n) = T::try_from(n) {
            return Ok(n);
        }
    }
    Err(err(
        s,
        format!("{name} must be a non-negative integer in range"),
    ))
}
fn type_id(s: &Sexp) -> Result<TypeId> {
    let value = text(s)?;
    if value.len() != 16
        || !value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    {
        return Err(err(s, "TypeId must be a 16-character lowercase hex string"));
    }
    Ok(TypeId(
        u64::from_str_radix(&value, 16).expect("validated hex"),
    ))
}
fn parse_vec<T>(s: &Sexp, f: impl Fn(&Sexp) -> Result<T>) -> Result<Vec<T>> {
    items(s, Delimiter::Bracket)?.iter().map(f).collect()
}
fn parse_vars(s: &Sexp) -> Result<Vec<TyVarId>> {
    parse_vec(s, |s| Ok(TyVarId(uint(s, "TyVarId (u32)")?)))
}
fn local(s: &Sexp) -> Result<LocalId> {
    Ok(LocalId(uint(s, "LocalId (u32)")?))
}
fn parse_span(s: &Sexp) -> Result<Span> {
    let xs = items(s, Delimiter::Bracket)?;
    if xs.len() != 3 {
        return Err(err(s, "Span requires three u32 integers"));
    }
    Ok(Span {
        file_id: uint(&xs[0], "Span (u32)")?,
        start: uint(&xs[1], "Span (u32)")?,
        end: uint(&xs[2], "Span (u32)")?,
    })
}
fn parse_literal(s: &Sexp) -> Result<Literal> {
    match &s.kind {
        SexpKind::Lit(l) => Ok(l.clone()),
        SexpKind::List(Delimiter::Paren, xs) if xs.is_empty() => Ok(Literal::Unit),
        _ => Err(err(s, "expected literal")),
    }
}
fn parse_ty(s: &Sexp) -> Result<CoreType> {
    parse_ty_at(s, 1)
}
fn parse_ty_at(s: &Sexp, depth: usize) -> Result<CoreType> {
    if depth > MAX_CORE_DEPTH {
        return Err(err(s, "Core nesting depth limit exceeded"));
    }
    let mut f = Form::new(s)?;
    let t = match f.name {
        "var" => CoreType::Var(TyVarId(uint(f.next()?, "TyVarId (u32)")?)),
        "prim" => {
            let s = f.next()?;
            CoreType::Prim(
                PrimType::from_name(&text(s)?).ok_or_else(|| err(s, "unknown primitive type"))?,
            )
        }
        "vec" => CoreType::Vec(Box::new(parse_ty_at(f.next()?, depth + 1)?)),
        "fiber" => CoreType::Fiber(Box::new(parse_ty_at(f.next()?, depth + 1)?)),
        "chan" => CoreType::Chan(Box::new(parse_ty_at(f.next()?, depth + 1)?)),
        "int-map" => CoreType::IntMap(Box::new(parse_ty_at(f.next()?, depth + 1)?)),
        "str-map" => CoreType::StrMap(Box::new(parse_ty_at(f.next()?, depth + 1)?)),
        "adt" => CoreType::Adt(
            type_id(f.next()?)?,
            parse_vec(f.next()?, |s| parse_ty_at(s, depth + 1))?,
        ),
        "fun" => CoreType::fun(
            parse_ty_at(f.next()?, depth + 1)?,
            parse_ty_at(f.next()?, depth + 1)?,
        ),
        _ => return Err(f.unknown("type")),
    };
    f.end()?;
    Ok(t)
}
fn parse_scheme(s: &Sexp) -> Result<TypeScheme> {
    let mut f = Form::named(s, "scheme")?;
    let out = TypeScheme {
        vars: parse_vars(f.next()?)?,
        body: parse_ty(f.next()?)?,
    };
    f.end()?;
    Ok(out)
}
fn parse_dep(s: &Sexp) -> Result<DepRef> {
    let mut f = Form::new(s)?;
    let out = match f.name {
        "type-dep" => DepRef::Type {
            id: type_id(f.next()?)?,
        },
        "def-dep" => DepRef::Def {
            id: DefId(text(f.next()?)?),
            expected_scheme: parse_scheme(f.next()?)?,
        },
        _ => return Err(f.unknown("dependency")),
    };
    f.end()?;
    Ok(out)
}
fn parse_ctor_id(f: &mut Form<'_>) -> Result<CtorId> {
    Ok(CtorId {
        ty: type_id(f.next()?)?,
        tag: uint(f.next()?, "constructor tag (u16)")?,
    })
}
fn parse_arm(s: &Sexp, depth: usize) -> Result<CoreCaseArm> {
    let mut f = Form::new(s)?;
    let out = match f.name {
        "ctor-arm" => CoreCaseArm::Ctor {
            ctor: parse_ctor_id(&mut f)?,
            binders: parse_vec(f.next()?, |s| {
                let xs = items(s, Delimiter::Bracket)?;
                if xs.len() != 2 {
                    return Err(err(s, "binder requires LocalId and type"));
                }
                Ok((local(&xs[0])?, parse_ty(&xs[1])?))
            })?,
            body: parse_expr_at(f.next()?, depth)?,
        },
        "lit-arm" => CoreCaseArm::Lit {
            lit: parse_literal(f.next()?)?,
            body: parse_expr_at(f.next()?, depth)?,
        },
        _ => return Err(f.unknown("case arm")),
    };
    f.end()?;
    Ok(out)
}
fn parse_rec(s: &Sexp, depth: usize) -> Result<CoreRecBinding> {
    let mut f = Form::named(s, "rec")?;
    let out = CoreRecBinding {
        id: local(f.next()?)?,
        ty: parse_ty(f.next()?)?,
        rhs: parse_expr_at(f.next()?, depth)?,
    };
    f.end()?;
    Ok(out)
}
fn boxed(s: &Sexp, depth: usize) -> Result<Box<CoreExpr>> {
    Ok(Box::new(parse_expr_at(s, depth)?))
}
fn parse_default(s: &Sexp, depth: usize) -> Result<Option<Box<CoreExpr>>> {
    let mut f = Form::new(s)?;
    let out = match f.name {
        "none" => None,
        "some" => Some(boxed(f.next()?, depth)?),
        _ => return Err(f.unknown("default")),
    };
    f.end()?;
    Ok(out)
}
fn parse_expr(s: &Sexp) -> Result<CoreExpr> {
    parse_expr_at(s, 1)
}
fn parse_expr_at(s: &Sexp, depth: usize) -> Result<CoreExpr> {
    if depth > MAX_CORE_DEPTH {
        return Err(err(s, "Core nesting depth limit exceeded"));
    }
    let mut f = Form::new(s)?;
    if ![
        "lit", "local", "global", "ctor", "prim", "lam", "app", "let", "let-rec", "if", "case",
        "vec-lit",
    ]
    .contains(&f.name)
    {
        return Err(f.unknown("expression"));
    }
    let span = parse_span(f.next()?)?;
    let out = match f.name {
        "lit" => CoreExpr::Lit {
            span,
            val: parse_literal(f.next()?)?,
        },
        "local" => CoreExpr::Local {
            span,
            id: local(f.next()?)?,
            ty_args: parse_vec(f.next()?, parse_ty)?,
        },
        "global" => CoreExpr::Global {
            span,
            id: DefId(text(f.next()?)?),
            ty_args: parse_vec(f.next()?, parse_ty)?,
        },
        "ctor" => CoreExpr::Ctor {
            span,
            id: parse_ctor_id(&mut f)?,
            ty_args: parse_vec(f.next()?, parse_ty)?,
        },
        "prim" => CoreExpr::Prim {
            span,
            op: PrimOp(text(f.next()?)?),
            ty_args: parse_vec(f.next()?, parse_ty)?,
        },
        "lam" => CoreExpr::Lam {
            span,
            param: local(f.next()?)?,
            param_ty: parse_ty(f.next()?)?,
            body: boxed(f.next()?, depth + 1)?,
        },
        "app" => CoreExpr::App {
            span,
            func: boxed(f.next()?, depth + 1)?,
            arg: boxed(f.next()?, depth + 1)?,
        },
        "let" => CoreExpr::Let {
            span,
            id: local(f.next()?)?,
            ty_params: parse_vars(f.next()?)?,
            val_ty: parse_ty(f.next()?)?,
            rhs: boxed(f.next()?, depth + 1)?,
            body: boxed(f.next()?, depth + 1)?,
        },
        "let-rec" => CoreExpr::LetRec {
            span,
            ty_params: parse_vars(f.next()?)?,
            bindings: parse_vec(f.next()?, |s| parse_rec(s, depth + 1))?,
            body: boxed(f.next()?, depth + 1)?,
        },
        "if" => CoreExpr::If {
            span,
            cond: boxed(f.next()?, depth + 1)?,
            then_br: boxed(f.next()?, depth + 1)?,
            else_br: boxed(f.next()?, depth + 1)?,
        },
        "case" => CoreExpr::Case {
            span,
            scrutinee: boxed(f.next()?, depth + 1)?,
            scrutinee_ty: parse_ty(f.next()?)?,
            result_ty: parse_ty(f.next()?)?,
            arms: parse_vec(f.next()?, |s| parse_arm(s, depth + 1))?,
            default: parse_default(f.next()?, depth + 1)?,
        },
        "vec-lit" => CoreExpr::VecLit {
            span,
            elem_ty: parse_ty(f.next()?)?,
            elems: parse_vec(f.next()?, |s| parse_expr_at(s, depth + 1))?,
        },
        _ => unreachable!(),
    };
    f.end()?;
    Ok(out)
}
fn parse_decl(s: &Sexp) -> Result<CoreTypeDecl> {
    let mut f = Form::named(s, "type")?;
    let id = type_id(f.next()?)?;
    let name = text(f.next()?)?;
    let params = parse_vars(f.next()?)?;
    let span = parse_span(f.next()?)?;
    if f.rest.is_empty() {
        return Err(err(s, "type requires at least one constructor"));
    }
    let ctors = f
        .rest
        .iter()
        .map(|s| {
            let mut f = Form::named(s, "ctor")?;
            let out = CoreCtorDecl {
                id: CtorId {
                    ty: id,
                    tag: uint(f.next()?, "constructor tag (u16)")?,
                },
                name: text(f.next()?)?,
                fields: parse_vec(f.next()?, parse_ty)?,
            };
            f.end()?;
            Ok(out)
        })
        .collect::<Result<_>>()?;
    Ok(CoreTypeDecl {
        id,
        name,
        params,
        span,
        ctors,
    })
}
fn parse_def(s: &Sexp) -> Result<CoreDef> {
    let mut f = Form::named(s, "def")?;
    let id = DefId(text(f.next()?)?);
    let scheme = parse_scheme(f.next()?)?;
    let deps = Form::named(f.next()?, "deps")?
        .rest
        .iter()
        .map(parse_dep)
        .collect::<Result<_>>()?;
    let span = parse_span(f.next()?)?;
    let body = parse_expr(f.next()?)?;
    f.end()?;
    Ok(CoreDef {
        id,
        scheme,
        deps,
        span,
        body,
    })
}
// Bound the native reader before it builds its recursive S-expression tree.
// Strings, character tokens and comments are opaque to delimiter counting; the
// native lexer remains responsible for their actual lexical validation.
fn check_source_depth(file: FileId, source: &str) -> Result<()> {
    let bytes = source.as_bytes();
    let mut cursor = 0;
    let mut depth = 0usize;
    while cursor < bytes.len() {
        match bytes[cursor] {
            b';' => {
                while cursor < bytes.len() && bytes[cursor] != b'\n' {
                    cursor += 1;
                }
            }
            b'"' => {
                let width = if source[cursor..].starts_with("\"\"\"") {
                    3
                } else {
                    1
                };
                cursor += width;
                while cursor < bytes.len() {
                    if bytes[cursor] == b'\\' {
                        cursor = (cursor + 2).min(bytes.len());
                    } else if bytes[cursor..].starts_with(&[b'"'; 3][..width]) {
                        cursor += width;
                        break;
                    } else {
                        cursor += 1;
                    }
                }
            }
            b'#' if bytes.get(cursor + 1) == Some(&b'\\') => {
                cursor += 2;
                if cursor < bytes.len() {
                    cursor += source[cursor..].chars().next().unwrap().len_utf8();
                }
                while cursor < bytes.len()
                    && !bytes[cursor].is_ascii_whitespace()
                    && !b"()[];".contains(&bytes[cursor])
                {
                    cursor += 1;
                }
            }
            b'(' | b'[' => {
                depth += 1;
                if depth > MAX_CORE_SYNTAX_DEPTH {
                    return Err(Diagnostic::new(
                        Span::new(file, cursor, cursor + 1),
                        "Core nesting depth limit exceeded",
                    ));
                }
                cursor += 1;
            }
            b')' | b']' => {
                depth = depth.saturating_sub(1);
                cursor += 1;
            }
            _ => cursor += 1,
        }
    }
    Ok(())
}
/// Parse structure only. This does not establish Core's typing or safety invariants.
pub fn parse_core(file_id: FileId, source: &str) -> Result<CoreProgram> {
    check_source_depth(file_id, source)?;
    let forms = lexer::read(file_id, source)?;
    let first = forms.first().ok_or_else(|| {
        Diagnostic::new(Span::new(file_id, 0, source.len()), "expected core-program")
    })?;
    if let Some(extra) = forms.get(1) {
        return Err(err(extra, "trailing top-level form"));
    }
    let mut f = Form::named(first, "core-program")?;
    let mut version = Form::named(f.next()?, "version")?;
    let v = version.next()?;
    if !matches!(v.kind, SexpKind::Lit(Literal::Int(1))) {
        return Err(err(v, "unsupported Core version; expected 1"));
    }
    version.end()?;
    let types = Form::named(f.next()?, "types")?
        .rest
        .iter()
        .map(parse_decl)
        .collect::<Result<_>>()?;
    let defs = Form::named(f.next()?, "defs")?
        .rest
        .iter()
        .map(parse_def)
        .collect::<Result<_>>()?;
    f.end()?;
    Ok(CoreProgram { types, defs })
}
