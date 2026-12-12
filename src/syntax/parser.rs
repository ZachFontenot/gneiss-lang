use super::{
    ast::*,
    lexer::{self, Delimiter as D, Sexp, SexpKind as S},
};
use crate::{
    core::ir::Literal,
    diag::{Diagnostic, Result},
    span::{FileId, Span},
};
use std::collections::{BTreeMap, BTreeSet};
fn err(s: &Sexp, m: impl Into<String>) -> Diagnostic {
    Diagnostic::new(s.span, m)
}
fn list(s: &Sexp, d: D) -> Result<&[Sexp]> {
    match &s.kind {
        S::List(k, x) if *k == d => Ok(x),
        _ => Err(err(s, "unexpected delimiter or atom")),
    }
}
fn atom(s: &Sexp) -> Result<String> {
    s.atom()
        .map(str::to_owned)
        .ok_or_else(|| err(s, "expected identifier"))
}
fn named(s: &Sexp, up: bool) -> Result<String> {
    let n = atom(s)?;
    if if up {
        lexer::upper(&n)
    } else {
        lexer::lower(&n) && !reserved(&n)
    } {
        Ok(n)
    } else {
        Err(err(
            s,
            if up {
                "name must start with an uppercase letter"
            } else {
                "expected lowercase binding name"
            },
        ))
    }
}
fn reserved(s: &str) -> bool {
    [
        "module",
        "import",
        "as",
        "export",
        "define-type",
        "define-record",
        "decl",
        "define",
        "define-fn",
        "fn",
        "let",
        "if",
        "match",
        "and",
        "or",
        "~>",
        "->",
    ]
    .contains(&s)
}
fn module_path(s: &Sexp) -> Result<String> {
    let name = atom(s)?;
    if name.starts_with('/')
        || !name
            .split('.')
            .all(|part| lexer::lower(part) && !reserved(part))
    {
        return Err(err(s, "invalid module path"));
    }
    Ok(name)
}
fn import_export_item(s: &Sexp) -> Result<String> {
    let name = atom(s)?;
    if !(lexer::upper(&name) || lexer::lower(&name)) || reserved(&name) {
        return Err(err(
            s,
            "expected unqualified nonreserved import/export item",
        ));
    }
    Ok(name)
}
fn head(s: &Sexp) -> Option<&str> {
    if let S::List(D::Paren, x) = &s.kind {
        x.first()?.atom()
    } else {
        None
    }
}
pub fn parse(file: FileId, source: &str) -> Result<Module> {
    let forms = lexer::read(file, source)?;
    parse_forms(&forms).map_err(|mut error| {
        error.span.file_id = file;
        error
    })
}
pub fn parse_forms(forms: &[Sexp]) -> Result<Module> {
    if forms.first().and_then(head) != Some("module") {
        return Err(Diagnostic::new(
            forms.first().map(|s| s.span).unwrap_or_default(),
            "source must begin with (module path)",
        ));
    }
    let span = forms.first().map(|s| s.span).unwrap_or_default();
    let mut m = Module {
        name: "main".into(),
        imports: vec![],
        exports: None,
        types: vec![],
        defs: vec![],
        span,
    };
    let mut ds = vec![];
    let mut phase = 0;
    for (i, s) in forms.iter().enumerate() {
        match head(s) {
            Some("module") => {
                let x = list(s, D::Paren)?;
                if i != 0 || x.len() != 2 {
                    return Err(err(s, "module declaration must be first"));
                }
                m.name = module_path(&x[1])?;
            }
            Some("import") => {
                if phase != 0 {
                    return Err(err(s, "imports must precede exports and declarations"));
                }
                let x = list(s, D::Paren)?;
                if x.len() < 2 {
                    return Err(err(s, "missing import module"));
                }
                let module = module_path(&x[1])?;
                let mode = match x.len() {
                    2 => ImportMode::Qualified(None),
                    3 => {
                        let a = list(&x[2], D::Bracket)?;
                        if a.is_empty() {
                            return Err(err(s, "empty selective import"));
                        }
                        ImportMode::Selective(
                            a.iter().map(import_export_item).collect::<Result<_>>()?,
                        )
                    }
                    4 if x[2].atom() == Some("as") => {
                        ImportMode::Qualified(Some(named(&x[3], false)?))
                    }
                    _ => return Err(err(s, "malformed import")),
                };
                m.imports.push(Import {
                    module,
                    mode,
                    span: s.span,
                })
            }
            Some("export") => {
                if phase > 0 || m.exports.is_some() {
                    return Err(err(s, "export must precede declarations"));
                }
                phase = 1;
                m.exports = Some(
                    list(s, D::Paren)?[1..]
                        .iter()
                        .map(import_export_item)
                        .collect::<Result<_>>()?,
                )
            }
            Some("define-type" | "define-record") => {
                phase = 2;
                m.types.push(type_decl(s)?)
            }
            Some("define" | "define-fn" | "decl") => {
                phase = 2;
                ds.push(s.clone())
            }
            _ => return Err(err(s, "expected top-level declaration")),
        }
    }
    m.defs = definitions(&ds)?;
    Ok(m)
}
pub fn parse_type(xs: &[Sexp]) -> Result<Type> {
    if xs.is_empty() {
        return Err(Diagnostic::new(Span::default(), "empty type"));
    }
    let span = xs[0].span;
    if let Some(i) = xs.iter().position(|s| s.atom() == Some("->")) {
        if i == 0 || i + 1 == xs.len() {
            return Err(err(&xs[i], "missing arrow operand"));
        }
        return Ok(Type {
            kind: TypeKind::Fun(
                Box::new(parse_type(&xs[..i])?),
                Box::new(parse_type(&xs[i + 1..])?),
            ),
            span,
        });
    }
    let mut t = type_atom(&xs[0])?;
    for x in &xs[1..] {
        t = Type {
            kind: TypeKind::App(Box::new(t), Box::new(type_atom(x)?)),
            span,
        }
    }
    Ok(t)
}
fn type_atom(s: &Sexp) -> Result<Type> {
    let kind = match &s.kind {
        S::Atom(n) if !reserved(n) && n != "_" && n != ":" => TypeKind::Name(n.clone()),
        S::List(_, x) if x.is_empty() => return Err(err(s, "empty type")),
        S::List(D::Paren, x) => return parse_type(x),
        S::List(D::Bracket, x) => TypeKind::App(
            Box::new(Type {
                kind: TypeKind::Name("Vec".into()),
                span: s.span,
            }),
            Box::new(parse_type(x)?),
        ),
        _ => return Err(err(s, "expected type")),
    };
    Ok(Type { kind, span: s.span })
}
pub(crate) fn builtin_type_name(name: &str) -> bool {
    matches!(
        name,
        "Int"
            | "Bool"
            | "Unit"
            | "Char"
            | "String"
            | "Vec"
            | "IntMap"
            | "Switch"
            | "Source"
            | "Sink"
            | "Clock"
            | "Fs"
            | "Net"
            | "Fiber"
            | "Chan"
            | "StrMap"
    )
}
fn type_decl(s: &Sexp) -> Result<TypeDecl> {
    let x = list(s, D::Paren)?;
    if x.len() < 3 {
        return Err(err(s, "type requires constructors or fields"));
    }
    let (name, params) = if let S::List(D::Paren, h) = &x[1].kind {
        if h.len() < 2 {
            return Err(err(&x[1], "parameterized type needs parameters"));
        }
        (
            named(&h[0], true)?,
            h[1..]
                .iter()
                .map(|s| named(s, false))
                .collect::<Result<Vec<_>>>()?,
        )
    } else {
        (named(&x[1], true)?, vec![])
    };
    if builtin_type_name(&name) {
        let name_form = match &x[1].kind {
            S::List(D::Paren, h) => &h[0],
            _ => &x[1],
        };
        return Err(err(
            name_form,
            format!("cannot redefine built-in type '{name}'"),
        ));
    }
    if params.iter().collect::<BTreeSet<_>>().len() != params.len() {
        return Err(err(s, "duplicate type parameter"));
    }
    let record = x[0].atom() == Some("define-record");
    let mut ctors = vec![];
    let mut fields = vec![];
    let mut field_names = vec![];
    for c in &x[2..] {
        if record {
            let f = list(c, D::Bracket)?;
            if f.len() < 3 || f[1].atom() != Some(":") {
                return Err(err(c, "expected [field : Type]"));
            }
            field_names.push(named(&f[0], false)?);
            fields.push(parse_type(&f[2..])?)
        } else {
            let (name, fields) = match &c.kind {
                S::List(D::Paren, a) if a.len() > 1 => (
                    named(&a[0], true)?,
                    a[1..].iter().map(type_atom).collect::<Result<_>>()?,
                ),
                _ => (named(c, true)?, vec![]),
            };
            ctors.push(CtorDecl {
                name,
                fields,
                span: c.span,
            })
        }
    }
    if record {
        if field_names.iter().collect::<BTreeSet<_>>().len() != field_names.len() {
            return Err(err(s, "duplicate record field"));
        }
        ctors.push(CtorDecl {
            name: name.clone(),
            fields,
            span: s.span,
        })
    }
    Ok(TypeDecl {
        name,
        params,
        ctors,
        record_fields: record.then_some(field_names),
        span: s.span,
    })
}
fn param(s: &Sexp) -> Result<Param> {
    if s.atom() == Some("_") {
        return Ok(Param {
            name: "_".into(),
            annotation: None,
            span: s.span,
        });
    }
    if let S::List(D::Bracket, x) = &s.kind {
        if x.len() < 3 || x[1].atom() != Some(":") {
            return Err(err(s, "expected [name : Type]"));
        }
        Ok(Param {
            name: named(&x[0], false)?,
            annotation: Some(parse_type(&x[2..])?),
            span: s.span,
        })
    } else {
        Ok(Param {
            name: named(s, false)?,
            annotation: None,
            span: s.span,
        })
    }
}
fn definitions(xs: &[Sexp]) -> Result<Vec<Definition>> {
    let mut decls = BTreeMap::new();
    let mut defs = vec![];
    let mut names = BTreeSet::new();
    for s in xs {
        let x = list(s, D::Paren)?;
        if x.len() < 3 {
            return Err(err(s, "incomplete definition"));
        }
        if x[0].atom() == Some("decl") {
            if x.len() < 4 || x[2].atom() != Some(":") {
                return Err(err(s, "expected (decl name : Type)"));
            }
            let n = named(&x[1], false)?;
            if decls.insert(n, (parse_type(&x[3..])?, s.span)).is_some() {
                return Err(err(s, "duplicate decl"));
            }
            continue;
        }
        let (name, annotation, value) = if x[0].atom() == Some("define-fn") {
            let name = named(&x[1], false)?;
            let mut cs = vec![];
            let mut arity = None;
            for c in &x[2..] {
                let a = list(c, D::Bracket)?;
                if a.len() < 2 {
                    return Err(err(c, "clause needs body"));
                }
                let pats = list(&a[0], D::Paren)?;
                if pats.is_empty() || arity.is_some_and(|n| n != pats.len()) {
                    return Err(err(c, "function clauses must have equal positive arity"));
                }
                arity = Some(pats.len());
                let patterns = pats
                    .iter()
                    .map(|p| pattern(p, false))
                    .collect::<Result<Vec<_>>>()?;
                check_linear(&patterns)?;
                cs.push(FnClause {
                    patterns,
                    body: body(&a[1..], c.span)?,
                    span: c.span,
                })
            }
            (
                name,
                None,
                Expr {
                    kind: ExprKind::MatchFn(cs),
                    span: s.span,
                },
            )
        } else if let S::List(D::Paren, h) = &x[1].kind {
            if h.len() < 2 {
                return Err(err(&x[1], "function requires parameters"));
            }
            let name = named(&h[0], false)?;
            let ps = h[1..].iter().map(param).collect::<Result<_>>()?;
            (
                name,
                None,
                Expr {
                    kind: ExprKind::Fn(ps, body(&x[2..], s.span)?),
                    span: s.span,
                },
            )
        } else {
            if x.len() != 3 {
                return Err(err(s, "value definition requires one expression"));
            }
            let p = param(&x[1])?;
            if p.name == "_" {
                return Err(err(s, "definition cannot bind wildcard"));
            }
            (p.name, p.annotation, expr(&x[2])?)
        };
        if !names.insert(name.clone()) {
            return Err(err(s, "duplicate definition"));
        }
        defs.push(Definition {
            decl_span: None,
            name,
            annotation,
            value,
            span: s.span,
        })
    }
    for d in &mut defs {
        if let Some((t, span)) = decls.remove(&d.name) {
            if d.annotation.is_some() {
                return Err(Diagnostic::new(d.span, "both decl and inline annotation"));
            }
            d.decl_span = Some(span);
            d.annotation = Some(t)
        }
    }
    if let Some((n, (t, _))) = decls.into_iter().next() {
        return Err(Diagnostic::new(t.span, format!("orphaned decl {n}")));
    }
    Ok(defs)
}
fn body(xs: &[Sexp], span: Span) -> Result<Body> {
    let n = xs
        .iter()
        .take_while(|x| matches!(head(x), Some("define" | "define-fn" | "decl")))
        .count();
    if n == xs.len() {
        return Err(Diagnostic::new(span, "body requires an expression"));
    }
    Ok(Body {
        defs: definitions(&xs[..n])?,
        exprs: xs[n..].iter().map(expr).collect::<Result<_>>()?,
        span,
    })
}
pub fn expr(s: &Sexp) -> Result<Expr> {
    let kind = match &s.kind {
        S::Lit(v) => ExprKind::Lit(v.clone()),
        S::Atom(n) if !reserved(n) && n != "_" && n != ":" => ExprKind::Var(n.clone()),
        S::List(D::Bracket, x) => ExprKind::Vec(x.iter().map(expr).collect::<Result<_>>()?),
        S::List(D::Paren, x) => {
            if x.is_empty() {
                return Ok(Expr {
                    kind: ExprKind::Lit(Literal::Unit),
                    span: s.span,
                });
            }
            match x[0].atom() {
                Some("fn") if x.len() >= 3 => {
                    let ps = list(&x[1], D::Bracket)?;
                    if ps.is_empty() {
                        return Err(err(s, "fn requires a parameter"));
                    }
                    ExprKind::Fn(
                        ps.iter().map(param).collect::<Result<_>>()?,
                        body(&x[2..], s.span)?,
                    )
                }
                Some("let") if x.len() >= 3 => {
                    let b = list(&x[1], D::Bracket)?;
                    if b.len() % 2 != 0 {
                        return Err(err(b.last().unwrap(), "unmatched let binding"));
                    }
                    let mut bs = vec![];
                    for pair in b.chunks(2) {
                        bs.push((pattern(&pair[0], true)?, expr(&pair[1])?))
                    }
                    ExprKind::Let(bs, body(&x[2..], s.span)?)
                }
                Some("if") if x.len() == 4 => ExprKind::If(
                    Box::new(expr(&x[1])?),
                    Box::new(expr(&x[2])?),
                    Box::new(expr(&x[3])?),
                ),
                Some("and" | "or") if x.len() == 3 => {
                    let is_and = x[0].atom() == Some("and");
                    let lit = Expr {
                        kind: ExprKind::Lit(Literal::Bool(!is_and)),
                        span: s.span,
                    };
                    let right = expr(&x[2])?;
                    ExprKind::If(
                        Box::new(expr(&x[1])?),
                        Box::new(if is_and { right.clone() } else { lit.clone() }),
                        Box::new(if is_and { lit } else { right }),
                    )
                }
                Some("match") if x.len() >= 3 => {
                    let mut cs = vec![];
                    for c in &x[2..] {
                        let a = list(c, D::Bracket)?;
                        if a.len() < 2 {
                            return Err(err(c, "match clause needs body"));
                        }
                        cs.push(Clause {
                            pattern: pattern(&a[0], false)?,
                            body: body(&a[1..], c.span)?,
                            span: c.span,
                        })
                    }
                    ExprKind::Match(Box::new(expr(&x[1])?), cs)
                }
                Some("~>") if x.len() >= 3 => {
                    ExprKind::Pipeline(x[1..].iter().map(expr).collect::<Result<_>>()?)
                }
                Some(":") if x.len() >= 3 => {
                    ExprKind::Ascribe(Box::new(expr(&x[1])?), parse_type(&x[2..])?)
                }
                Some(k) if reserved(k) || k == ":" => return Err(err(s, "malformed special form")),
                _ => {
                    if x.len() < 2 {
                        return Err(err(s, "zero-argument application is not supported"));
                    }
                    let mut f = expr(&x[0])?;
                    for a in &x[1..] {
                        f = Expr {
                            kind: ExprKind::App(Box::new(f), Box::new(expr(a)?)),
                            span: s.span,
                        }
                    }
                    return Ok(f);
                }
            }
        }
        _ => return Err(err(s, "expected expression")),
    };
    Ok(Expr { kind, span: s.span })
}
fn pattern(s: &Sexp, is_let: bool) -> Result<Pattern> {
    let kind = match &s.kind {
        S::Atom(n) if n == "_" => PatternKind::Wild,
        S::Atom(n) if lexer::upper(n.rsplit('.').next().unwrap()) => {
            if is_let {
                return Err(err(
                    s,
                    "let requires a binding or constructor destructuring",
                ));
            }
            PatternKind::Ctor(n.clone(), vec![])
        }
        S::Atom(_) => PatternKind::Bind(named(s, false)?, None),
        S::Lit(v) if !is_let => PatternKind::Lit(v.clone()),
        S::List(D::Paren, x) if x.is_empty() && !is_let => PatternKind::Lit(Literal::Unit),
        S::List(D::Paren, x) if x.len() > 1 => {
            let n = atom(&x[0])?;
            if !lexer::upper(n.rsplit('.').next().unwrap()) {
                return Err(err(s, "constructor pattern requires uppercase name"));
            }
            PatternKind::Ctor(
                n,
                x[1..]
                    .iter()
                    .map(|p| pattern(p, is_let))
                    .collect::<Result<_>>()?,
            )
        }
        S::List(D::Bracket, _) if is_let => {
            let p = param(s)?;
            PatternKind::Bind(p.name, p.annotation)
        }
        _ => return Err(err(s, "invalid pattern")),
    };
    let p = Pattern { kind, span: s.span };
    check_linear(std::slice::from_ref(&p))?;
    Ok(p)
}
fn check_linear(ps: &[Pattern]) -> Result<()> {
    fn visit(p: &Pattern, n: &mut BTreeSet<String>) -> Result<()> {
        match &p.kind {
            PatternKind::Bind(s, _) => {
                if !n.insert(s.clone()) {
                    return Err(Diagnostic::new(
                        p.span,
                        format!("duplicate pattern variable {s}"),
                    ));
                }
            }
            PatternKind::Ctor(_, ps) => {
                for p in ps {
                    visit(p, n)?
                }
            }
            _ => {}
        }
        Ok(())
    }
    let mut names = BTreeSet::new();
    for p in ps {
        visit(p, &mut names)?
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arrow_and_application() {
        let s = lexer::read(0, "Result String a -> [a] -> Int").unwrap();
        let t = parse_type(&s).unwrap();
        let name = |n: &str, a, b| Type {
            kind: TypeKind::Name(n.into()),
            span: Span::new(0, a, b),
        };
        let app = |a: Type, b: Type| Type {
            span: a.span,
            kind: TypeKind::App(Box::new(a), Box::new(b)),
        };
        let fun = |a: Type, b: Type| Type {
            span: a.span,
            kind: TypeKind::Fun(Box::new(a), Box::new(b)),
        };
        assert_eq!(
            t,
            fun(
                app(
                    app(name("Result", 0, 6), name("String", 7, 13)),
                    name("a", 14, 15)
                ),
                fun(
                    app(name("Vec", 19, 22), name("a", 20, 21)),
                    name("Int", 26, 29)
                )
            )
        );
    }
    #[test]
    fn definitions_and_body() {
        let m = parse(
            0,
            "(module demo) (decl f : a -> a) (define (f x) x) (define v [(f 1) 2])",
        )
        .unwrap();
        assert!(m.defs[0].annotation.is_some());
        assert!(matches!(m.defs[1].value.kind, ExprKind::Vec(_)));
    }
    fn rejects(source: &str, message: &str, fragment: &str) {
        let error = parse(8, source).unwrap_err();
        assert_eq!(error.message, message, "{source}");
        let start = source.rfind(fragment).unwrap();
        assert_eq!(
            error.span,
            Span::new(8, start, start + fragment.len()),
            "{source}"
        );
    }
    #[test]
    fn rejects_malformed() {
        for (source, message, fragment) in [
            (
                "(define-type X bad)",
                "name must start with an uppercase letter",
                "bad",
            ),
            ("(define f (let [x] x))", "unmatched let binding", "x]"),
            (
                "(define f (fn [] 1))",
                "fn requires a parameter",
                "(fn [] 1)",
            ),
            ("(decl f : Int)", "orphaned decl f", "Int"),
            (
                "(define f (match x [(Pair x x) x]))",
                "duplicate pattern variable x",
                "x)",
            ),
            (
                "(define-fn f [(x) x] [(x y) y])",
                "function clauses must have equal positive arity",
                "[(x y) y]",
            ),
            (
                "(define (f x) x (define y 1))",
                "malformed special form",
                "(define y 1)",
            ),
        ] {
            let source = format!("(module test) {source}");
            let error = parse(8, &source).unwrap_err();
            assert_eq!(error.message, message, "{source}");
            let start = source.rfind(fragment).unwrap();
            let length = if fragment == "x]" || fragment == "x)" {
                1
            } else {
                fragment.len()
            };
            assert_eq!(error.span, Span::new(8, start, start + length), "{source}");
        }
    }
    #[test]
    fn rejects_reserved_module_segments() {
        for source in [
            "(module if)",
            "(module a.let)",
            "(module a) (import b.match)",
        ] {
            let fragment = if source.contains("b.match") {
                "b.match"
            } else if source.contains("a.let") {
                "a.let"
            } else {
                "if"
            };
            rejects(source, "invalid module path", fragment);
        }
    }
    #[test]
    fn rejects_invalid_import_export_items() {
        for keyword in ["import b", "export"] {
            for item in ["b.x", "b.Type", "if", "->", "_", ":"] {
                let source = if keyword == "export" {
                    format!("(module a) (export {item})")
                } else {
                    format!("(module a) (import b [{item}])")
                };
                rejects(
                    &source,
                    "expected unqualified nonreserved import/export item",
                    item,
                );
            }
        }
    }
    #[test]
    fn accepts_header_names_and_operator_items() {
        let m = parse(
            8,
            "(module alpha.beta) (import other.path [Thing name &&]) (export Thing name ||)",
        )
        .unwrap();
        assert_eq!(m.name, "alpha.beta");
        assert_eq!(m.exports.unwrap(), ["Thing", "name", "||"]);
        let ImportMode::Selective(items) = &m.imports[0].mode else {
            panic!("expected selective import")
        };
        assert_eq!(items, &["Thing", "name", "&&"]);
    }
}
