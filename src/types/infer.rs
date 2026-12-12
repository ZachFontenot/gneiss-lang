//! Rank-1 inference with rigid scoped annotation variables and explicit elaboration.
use super::{
    exhaust::{Compiler, Pat, Row},
    lower,
};
use crate::{
    core::ir::*,
    diag::{Diagnostic, Result},
    resolve::{Program, ValueRef},
    span::Span,
    syntax::ast::*,
    vm::prims,
};
use std::collections::{BTreeMap, BTreeSet};
type Env = BTreeMap<String, Binding>;
type Scope = BTreeMap<String, CoreType>;
#[derive(Clone)]
struct Binding {
    declaration: Option<Span>,
    target: Target,
    scheme: TypeScheme,
}
#[derive(Clone)]
enum Target {
    Local(LocalId),
    Global(DefId),
    Ctor(CtorId),
    Prim(prims::PrimOp),
    EnvField(usize, bool),
}
enum Expectation<'a> {
    General,
    Argument {
        name: Option<&'a str>,
        index: usize,
        declaration: Option<Span>,
    },
    Condition,
    IfBranches(Span),
    MatchBranch(usize, Span),
    Pattern,
    Declaration(&'a str, Span),
    Element(usize, Span),
    Sequence,
}

fn ordinal(n: usize) -> String {
    let suffix = match (n % 100, n % 10) {
        (11..=13, _) => "th",
        (_, 1) => "st",
        (_, 2) => "nd",
        (_, 3) => "rd",
        _ => "th",
    };
    format!("{n}{suffix}")
}

impl Expectation<'_> {
    fn mismatch(&self, span: Span, expected: &str, actual: &str) -> Diagnostic {
        use Expectation::*;
        let label = format!("expected `{expected}`, got `{actual}`");
        let message = match self {
            General => format!("type mismatch: cannot unify `{expected}` with `{actual}`"),
            Argument { name, index, .. } => format!("The {} argument to {} has the wrong type: {label}", ordinal(*index), name.map_or_else(|| "this function".into(), |n| format!("`{n}`"))),
            Condition => format!("The condition of `if` must be `Bool`, got `{actual}`"),
            IfBranches(_) => format!("The branches of `if` disagree: `then` has type `{expected}`, `else` has type `{actual}`"),
            MatchBranch(index, _) => format!("Branch {index} of `match` has type `{actual}`, expected `{expected}`"),
            Pattern => format!("Pattern has type `{actual}`, which does not match scrutinee type `{expected}`"),
            Declaration(name, _) => format!("Declaration type mismatch. Definition `{name}` does not match its `decl`: declared `{expected}`, inferred `{actual}`"),
            Element(index, _) => format!("Element {index} of vector has type `{actual}`, expected `{expected}`"),
            Sequence => format!("Non-final expression in body must have type `Unit`, got `{actual}`"),
        };
        let mut d = Diagnostic::new(span, message)
            .with_title("TYPE MISMATCH")
            .with_label(label);
        match self {
            Argument { declaration, .. } => {
                if let Some(note) = declaration {
                    d = d.with_note(*note, format!("This argument expects `{expected}` here"));
                }
                if let Some(h) = match (expected, actual) {
                    ("Bytes", "String") => {
                        Some("Encode the string as UTF-8 with `bytes-from-str`.")
                    }
                    ("String", "Bytes") => {
                        Some("Decode UTF-8 with `bytes-to-str` and handle the `Result`.")
                    }
                    ("String", "Int") => Some("Convert an `Int` to a `String` with `int->str`."),
                    ("Int", "String") => {
                        Some("Parse a `String` as an `Int` with `str->int` (returns `Option Int`).")
                    }
                    ("String", "Char") => {
                        Some("Convert a `Char` to a `String` with `(chars->str [c])`.")
                    }
                    ("Int", "Char") => {
                        Some("Convert a `Char` to its scalar value with `char->int`.")
                    }
                    _ => None,
                } {
                    d = d.with_hint(h);
                }
                d
            }
            IfBranches(s) => d.with_note(*s, format!("The `then` branch has type `{expected}`")),
            MatchBranch(_, s) => d.with_note(*s, format!("Branch 1 has type `{expected}`")),
            Declaration(_, s) => d.with_note(*s, format!("Declared here as `{expected}`")),
            Element(_, s) => d.with_note(*s, format!("Element 1 has type `{expected}`")),
            Sequence => d.with_hint("Bind its value with `let`, or remove it if unused."),
            _ => d,
        }
    }
}

enum Conflict {
    Mismatch,
    Rigid(TyVarId, CoreType),
    Occurs(TyVarId, CoreType),
}

struct Infer {
    next_ty: u32,
    next_local: u32,
    sub: BTreeMap<TyVarId, CoreType>,
    rigid: BTreeSet<TyVarId>,
    weak_globals: Vec<TyVarId>,
    annotation_names: BTreeMap<TyVarId, String>,
    types: BTreeMap<TypeId, CoreTypeDecl>,
    names: BTreeMap<String, (TypeId, usize)>,
}
impl Infer {
    fn fresh(&mut self) -> CoreType {
        let v = TyVarId(self.next_ty);
        self.next_ty += 1;
        CoreType::Var(v)
    }
    fn local(&mut self) -> LocalId {
        let id = LocalId(self.next_local);
        self.next_local += 1;
        id
    }
    fn zonk(&self, t: &CoreType) -> CoreType {
        match t {
            CoreType::Var(v) => self
                .sub
                .get(v)
                .map(|t| self.zonk(t))
                .unwrap_or_else(|| t.clone()),
            CoreType::Fun(a, b) => CoreType::fun(self.zonk(a), self.zonk(b)),
            CoreType::Vec(a) => CoreType::vec(self.zonk(a)),
            CoreType::Fiber(a) => CoreType::Fiber(Box::new(self.zonk(a))),
            CoreType::Chan(a) => CoreType::Chan(Box::new(self.zonk(a))),
            CoreType::IntMap(a) => CoreType::IntMap(Box::new(self.zonk(a))),
            CoreType::StrMap(a) => CoreType::StrMap(Box::new(self.zonk(a))),
            CoreType::Adt(id, args) => {
                CoreType::Adt(*id, args.iter().map(|a| self.zonk(a)).collect())
            }
            _ => t.clone(),
        }
    }
    fn unify(
        &mut self,
        expected: &CoreType,
        actual: &CoreType,
        span: Span,
        context: Expectation,
    ) -> Result<()> {
        self.solve(expected, actual)
            .map_err(|conflict| self.conflict_diagnostic(expected, actual, span, context, conflict))
    }

    fn conflict_diagnostic(
        &self,
        expected: &CoreType,
        actual: &CoreType,
        span: Span,
        context: Expectation,
        conflict: Conflict,
    ) -> Diagnostic {
        let (left, right) = match &conflict {
            Conflict::Mismatch => (self.zonk(expected), self.zonk(actual)),
            Conflict::Rigid(v, t) | Conflict::Occurs(v, t) => (CoreType::Var(*v), self.zonk(t)),
        };
        let mut vars = BTreeSet::new();
        lower::free(&left, &mut vars);
        lower::free(&right, &mut vars);
        let names = vars
            .into_iter()
            .filter_map(|v| self.annotation_names.get(&v).map(|n| (v, n.clone())))
            .collect();
        let mut printer = super::fmt::TypePrinter::new(&self.types, names);
        printer.disambiguate(&[&left, &right]);
        let left = printer.format(&left);
        let right = printer.format(&right);
        match conflict {
            Conflict::Mismatch => context.mismatch(span, &left, &right),
            Conflict::Rigid(..) => {
                let diagnostic = Diagnostic::new(span, format!("cannot unify rigid type variable `{left}` with `{right}`"))
                    .with_title("TYPE MISMATCH")
                    .with_hint("A type variable introduced by a polymorphic decl or annotation must work for every type.");
                if let Expectation::Declaration(_, note) = context {
                    diagnostic.with_note(note, "Polymorphic type declared here")
                } else {
                    diagnostic
                }
            }
            Conflict::Occurs(..) => Diagnostic::new(
                span,
                format!("infinite type (occurs check): `{left}` occurs inside `{right}`"),
            )
            .with_title("INFINITE TYPE"),
        }
    }
    fn solve(&mut self, a: &CoreType, b: &CoreType) -> std::result::Result<(), Conflict> {
        let a = self.zonk(a);
        let b = self.zonk(b);
        if a == b {
            return Ok(());
        }
        match (&a, &b) {
            (CoreType::Var(v), _) if !self.rigid.contains(v) => {
                let mut fv = BTreeSet::new();
                lower::free(&b, &mut fv);
                if fv.contains(v) {
                    return Err(Conflict::Occurs(*v, b));
                }
                self.sub.insert(*v, b);
                Ok(())
            }
            (_, CoreType::Var(v)) if !self.rigid.contains(v) => self.solve(&b, &a),
            (CoreType::Fun(a, b), CoreType::Fun(c, d)) => {
                self.solve(a, c)?;
                self.solve(b, d)
            }
            (CoreType::Vec(a), CoreType::Vec(b))
            | (CoreType::Fiber(a), CoreType::Fiber(b))
            | (CoreType::Chan(a), CoreType::Chan(b))
            | (CoreType::IntMap(a), CoreType::IntMap(b))
            | (CoreType::StrMap(a), CoreType::StrMap(b)) => self.solve(a, b),
            (CoreType::Adt(id, args), CoreType::Adt(j, bs))
                if id == j && args.len() == bs.len() =>
            {
                for (a, b) in args.iter().zip(bs) {
                    self.solve(a, b)?
                }
                Ok(())
            }
            (CoreType::Var(v), _) => Err(Conflict::Rigid(*v, b)),
            (_, CoreType::Var(v)) => Err(Conflict::Rigid(*v, a)),
            _ => Err(Conflict::Mismatch),
        }
    }
    fn instantiate(&mut self, s: &TypeScheme) -> (CoreType, Vec<CoreType>) {
        let args: Vec<_> = s.vars.iter().map(|_| self.fresh()).collect();
        let sub = s.vars.iter().copied().zip(args.iter().cloned()).collect();
        (lower::substitute(&s.body, &sub), args)
    }
    fn env_free(&self, env: &Env) -> BTreeSet<TyVarId> {
        let mut all = BTreeSet::new();
        for b in env.values() {
            if !matches!(b.target, Target::Local(_)) {
                continue;
            }
            let mut fv = BTreeSet::new();
            lower::free(&b.scheme.body, &mut fv);
            for v in &b.scheme.vars {
                fv.remove(v);
            }
            for v in fv {
                lower::free(&self.zonk(&CoreType::Var(v)), &mut all);
            }
        }
        for v in &self.weak_globals {
            lower::free(&self.zonk(&CoreType::Var(*v)), &mut all);
        }
        all
    }
    fn generalize(&self, ts: &[CoreType], env: &Env, scope: &Scope) -> Vec<TyVarId> {
        let mut fv = BTreeSet::new();
        for t in ts {
            lower::free(&self.zonk(t), &mut fv)
        }
        let mut ef = self.env_free(env);
        for t in scope.values() {
            lower::free(&self.zonk(t), &mut ef)
        }
        fv.difference(&ef).copied().collect()
    }
    // Expand prelude record helpers at the reference, without injecting
    // synthetic globals into every module and live delta.
    fn env_field(&mut self, index: usize, update: bool, span: Span) -> CoreExpr {
        let fields = prims::ENV_FIELDS.map(|(_, ty)| CoreType::Prim(ty));
        let env = CoreType::Adt(prims::ENV, vec![]);
        let ctor = CtorId {
            ty: prims::ENV,
            tag: 0,
        };
        let local = |id| CoreExpr::Local {
            id,
            ty_args: vec![],
            span,
        };
        let record = self.local();
        let binders: Vec<_> = fields.iter().map(|ty| (self.local(), ty.clone())).collect();
        let wrap = |body, result_ty| CoreExpr::Lam {
            param: record,
            param_ty: env.clone(),
            span,
            body: Box::new(CoreExpr::Case {
                scrutinee: Box::new(local(record)),
                scrutinee_ty: env.clone(),
                result_ty,
                arms: vec![CoreCaseArm::Ctor {
                    ctor,
                    binders: binders.clone(),
                    body,
                }],
                default: None,
                span,
            }),
        };
        if !update {
            return wrap(local(binders[index].0), fields[index].clone());
        }
        let param = self.local();
        let init = CoreExpr::Ctor {
            id: ctor,
            ty_args: vec![],
            span,
        };
        let body = binders
            .iter()
            .enumerate()
            .fold(init, |func, (i, (id, _))| CoreExpr::App {
                func: Box::new(func),
                arg: Box::new(local(if i == index { param } else { *id })),
                span,
            });
        CoreExpr::Lam {
            param,
            param_ty: fields[index].clone(),
            body: Box::new(wrap(body, env.clone())),
            span,
        }
    }
    fn reference(&mut self, b: &Binding, span: Span) -> (CoreExpr, CoreType) {
        let (t, ty_args) = self.instantiate(&b.scheme);
        let e = match &b.target {
            Target::EnvField(index, update) => self.env_field(*index, *update, span),
            Target::Local(id) => CoreExpr::Local {
                id: *id,
                ty_args,
                span,
            },
            Target::Global(id) => CoreExpr::Global {
                id: id.clone(),
                ty_args,
                span,
            },
            Target::Ctor(id) => CoreExpr::Ctor {
                id: *id,
                ty_args,
                span,
            },
            Target::Prim(op) => CoreExpr::Prim {
                op: op.clone(),
                ty_args,
                span,
            },
        };
        (e, t)
    }
    fn annotation(&mut self, ty: &Type, scope: &mut Scope, introduce: bool) -> Result<CoreType> {
        match &ty.kind {
            TypeKind::Fun(a, b) => Ok(CoreType::fun(
                self.annotation(a, scope, introduce)?,
                self.annotation(b, scope, introduce)?,
            )),
            _ => {
                let mut head = ty;
                let mut args = vec![];
                while let TypeKind::App(f, a) = &head.kind {
                    args.push(a.as_ref());
                    head = f
                }
                args.reverse();
                let TypeKind::Name(name) = &head.kind else {
                    return Err(Diagnostic::new(
                        ty.span,
                        "type application requires a type constructor",
                    ));
                };
                if name.chars().next().is_some_and(|c| c.is_ascii_lowercase())
                    && !name.contains('.')
                {
                    if !args.is_empty() {
                        return Err(Diagnostic::new(ty.span, "type variables cannot be applied"));
                    }
                    if let Some(t) = scope.get(name) {
                        return Ok(t.clone());
                    }
                    if !introduce {
                        return Err(Diagnostic::new(ty.span,format!("unbound annotation type variable `{name}`; introduce it in a decl or binding annotation")));
                    }
                    let t = self.fresh();
                    if let CoreType::Var(v) = t {
                        self.rigid.insert(v);
                        self.annotation_names.insert(v, name.clone());
                    }
                    scope.insert(name.clone(), t.clone());
                    return Ok(t);
                }
                let args: Vec<_> = args
                    .into_iter()
                    .map(|a| self.annotation(a, scope, introduce))
                    .collect::<Result<_>>()?;
                if let Some(p) = PrimType::from_name(name) {
                    if !args.is_empty() {
                        return Err(Diagnostic::new(
                            ty.span,
                            "primitive type takes no arguments",
                        ));
                    }
                    return Ok(CoreType::Prim(p));
                }
                if matches!(
                    name.as_str(),
                    "Vec" | "IntMap" | "Fiber" | "Chan" | "StrMap"
                ) {
                    if args.len() != 1 {
                        return Err(Diagnostic::new(
                            ty.span,
                            "collection type needs one argument",
                        ));
                    }
                    let a = Box::new(args[0].clone());
                    return Ok(match name.as_str() {
                        "Vec" => CoreType::Vec(a),
                        "Fiber" => CoreType::Fiber(a),
                        "Chan" => CoreType::Chan(a),
                        "IntMap" => CoreType::IntMap(a),
                        _ => CoreType::StrMap(a),
                    });
                }
                let (id, arity) = self.names.get(name).ok_or_else(|| {
                    crate::resolve::unknown_name(
                        head.span,
                        "UNKNOWN TYPE",
                        format!("unknown type `{name}`"),
                        name,
                        self.names
                            .keys()
                            .map(String::as_str)
                            .chain(crate::resolve::BUILTIN_TYPE_NAMES),
                    )
                })?;
                if args.len() != *arity {
                    return Err(Diagnostic::new(
                        ty.span,
                        format!("type `{name}` expects {arity} arguments"),
                    ));
                }
                Ok(CoreType::Adt(*id, args))
            }
        }
    }
    fn expr(&mut self, e: &Expr, env: &Env, scope: &Scope) -> Result<(CoreExpr, CoreType)> {
        let span = e.span;
        match &e.kind {
            ExprKind::Lit(val) => Ok((
                CoreExpr::Lit {
                    val: val.clone(),
                    span,
                },
                val.ty(),
            )),
            ExprKind::Var(n) => {
                let b = env.get(n).ok_or_else(|| {
                    crate::resolve::unknown_name(
                        span,
                        "UNKNOWN VALUE",
                        format!("unknown value `{n}`"),
                        n,
                        env.keys().map(String::as_str),
                    )
                })?;
                Ok(self.reference(b, span))
            }
            ExprKind::Vec(es) => {
                let elem_ty = self.fresh();
                let mut elems = vec![];
                for (index, e) in es.iter().enumerate() {
                    let (c, t) = self.expr(e, env, scope)?;
                    self.unify(
                        &elem_ty,
                        &t,
                        e.span,
                        Expectation::Element(index + 1, es[0].span),
                    )?;
                    elems.push(c)
                }
                Ok((
                    CoreExpr::VecLit {
                        elem_ty: elem_ty.clone(),
                        elems,
                        span,
                    },
                    CoreType::vec(elem_ty),
                ))
            }
            ExprKind::App(..) => {
                let mut args = Vec::new();
                let mut head = e;
                while let ExprKind::App(f, a) = &head.kind {
                    args.push((a.as_ref(), head.span));
                    head = f;
                }
                let name = if let ExprKind::Var(n) = &head.kind {
                    Some(n.as_str())
                } else {
                    None
                };
                let declaration = name.and_then(|n| env.get(n)?.declaration);
                let given = args.len();
                let (mut func, mut ft) = self.expr(head, env, scope)?;
                for (index, (arg, call_span)) in args.into_iter().rev().enumerate() {
                    let (a, at) = self.expr(arg, env, scope)?;
                    let t = self.fresh();
                    match self.zonk(&ft) {
                        CoreType::Fun(param, ret) => {
                            self.unify(
                                &param,
                                &at,
                                arg.span,
                                Expectation::Argument {
                                    name,
                                    index: index + 1,
                                    declaration,
                                },
                            )?;
                            self.unify(&ret, &t, call_span, Expectation::General)?;
                        }
                        CoreType::Var(_) => self.unify(
                            &ft,
                            &CoreType::fun(at, t.clone()),
                            arg.span,
                            Expectation::General,
                        )?,
                        other => {
                            let callee =
                                name.map_or_else(|| "This expression".into(), |n| format!("`{n}`"));
                            let ty = super::fmt::format_type(&other, &self.types);
                            let (span, title, message) = if index == 0 {
                                (
                                    head.span,
                                    "NOT A FUNCTION",
                                    format!("{callee} has type `{ty}` and cannot be called."),
                                )
                            } else {
                                let noun = if index == 1 { "argument" } else { "arguments" };
                                (arg.span, "TOO MANY ARGUMENTS", format!("{callee} accepts {index} {noun}, but was given {given}. Its result has type `{ty}`."))
                            };
                            return Err(Diagnostic::new(span, message).with_title(title));
                        }
                    }
                    func = CoreExpr::App {
                        func: Box::new(func),
                        arg: Box::new(a),
                        span: call_span,
                    };
                    ft = t;
                }
                Ok((func, ft))
            }
            ExprKind::Fn(params, body) => {
                let mut env = env.clone();
                let mut ps = vec![];
                let mut seen = BTreeSet::new();
                for p in params {
                    if p.name != "_" && !seen.insert(&p.name) {
                        return Err(Diagnostic::new(p.span, "duplicate function parameter"));
                    }
                    let t = if let Some(a) = &p.annotation {
                        self.annotation(a, &mut scope.clone(), false)?
                    } else {
                        self.fresh()
                    };
                    let id = self.local();
                    if p.name != "_" {
                        env.insert(
                            p.name.clone(),
                            Binding {
                                declaration: None,
                                target: Target::Local(id),
                                scheme: TypeScheme::mono(t.clone()),
                            },
                        );
                    }
                    ps.push((id, t));
                }
                let (mut c, mut t) = self.body(body, &env, scope)?;
                for (param, param_ty) in ps.into_iter().rev() {
                    t = CoreType::fun(param_ty.clone(), t);
                    c = CoreExpr::Lam {
                        param,
                        param_ty,
                        body: Box::new(c),
                        span,
                    }
                }
                Ok((c, t))
            }
            ExprKind::If(c, a, b) => {
                let (condition_span, then_span, else_span) = (c.span, a.span, b.span);
                let (c, ct) = self.expr(c, env, scope)?;
                self.unify(
                    &CoreType::Prim(PrimType::Bool),
                    &ct,
                    condition_span,
                    Expectation::Condition,
                )?;
                let (a, at) = self.expr(a, env, scope)?;
                let (b, bt) = self.expr(b, env, scope)?;
                self.unify(&at, &bt, else_span, Expectation::IfBranches(then_span))?;
                Ok((
                    CoreExpr::If {
                        cond: Box::new(c),
                        then_br: Box::new(a),
                        else_br: Box::new(b),
                        span,
                    },
                    at,
                ))
            }
            ExprKind::Ascribe(e, a) => {
                let at = self.annotation(a, &mut scope.clone(), false)?;
                let (c, t) = self.expr(e, env, scope)?;
                self.unify(&at, &t, span, Expectation::General)?;
                Ok((c, at))
            }
            ExprKind::Let(bs, body) => self.let_bindings(bs, body, env, scope),
            ExprKind::Pipeline(es) => {
                let (c, mut t) = self.expr(&es[0], env, scope)?;
                let mut steps = vec![];
                let mut id = self.local();
                steps.push((id, t.clone(), c));
                for stage in &es[1..] {
                    let (f, ft) = self.expr(stage, env, scope)?;
                    let out = self.fresh();
                    self.unify(
                        &ft,
                        &CoreType::fun(t.clone(), out.clone()),
                        stage.span,
                        Expectation::General,
                    )?;
                    let rhs = CoreExpr::App {
                        func: Box::new(f),
                        arg: Box::new(CoreExpr::Local {
                            id,
                            ty_args: vec![],
                            span,
                        }),
                        span,
                    };
                    id = self.local();
                    steps.push((id, out.clone(), rhs));
                    t = out
                }
                let mut c = CoreExpr::Local {
                    id,
                    ty_args: vec![],
                    span,
                };
                for (id, val_ty, rhs) in steps.into_iter().rev() {
                    c = CoreExpr::Let {
                        id,
                        ty_params: vec![],
                        val_ty,
                        rhs: Box::new(rhs),
                        body: Box::new(c),
                        span,
                    }
                }
                Ok((c, t))
            }
            ExprKind::Match(scrutinee, clauses) => {
                let (c, t) = self.expr(scrutinee, env, scope)?;
                let id = self.local();
                let cols = vec![(
                    CoreExpr::Local {
                        id,
                        ty_args: vec![],
                        span,
                    },
                    t.clone(),
                )];
                let rows: Vec<_> = clauses
                    .iter()
                    .map(|c| (vec![c.pattern.clone()], &c.body, c.span))
                    .collect();
                let (body, result) = self.patterns(cols, rows, env, scope, span)?;
                Ok((
                    CoreExpr::Let {
                        id,
                        ty_params: vec![],
                        val_ty: t,
                        rhs: Box::new(c),
                        body: Box::new(body),
                        span,
                    },
                    result,
                ))
            }
            ExprKind::MatchFn(clauses) => {
                let arity = clauses[0].patterns.len();
                let params: Vec<_> = (0..arity).map(|_| (self.local(), self.fresh())).collect();
                let cols = params
                    .iter()
                    .map(|(id, t)| {
                        (
                            CoreExpr::Local {
                                id: *id,
                                ty_args: vec![],
                                span,
                            },
                            t.clone(),
                        )
                    })
                    .collect();
                let rows = clauses
                    .iter()
                    .map(|c| (c.patterns.clone(), &c.body, c.span))
                    .collect();
                let (mut c, mut t) = self.patterns(cols, rows, env, scope, span)?;
                for (param, param_ty) in params.into_iter().rev() {
                    t = CoreType::fun(param_ty.clone(), t);
                    c = CoreExpr::Lam {
                        param,
                        param_ty,
                        body: Box::new(c),
                        span,
                    }
                }
                Ok((c, t))
            }
        }
    }
    fn pattern(
        &mut self,
        p: &Pattern,
        t: &CoreType,
        env: &mut Env,
        scope: &Scope,
        seen: &mut BTreeSet<String>,
        irrefutable: bool,
    ) -> Result<Pat> {
        match &p.kind {
            PatternKind::Wild => Ok(Pat::Wild),
            PatternKind::Bind(n, ann) => {
                if !seen.insert(n.clone()) {
                    return Err(Diagnostic::new(
                        p.span,
                        format!("duplicate pattern variable `{n}`"),
                    ));
                }
                if let Some(a) = ann {
                    let at = self.annotation(a, &mut scope.clone(), false)?;
                    self.unify(t, &at, p.span, Expectation::Pattern)?
                }
                let id = self.local();
                env.insert(
                    n.clone(),
                    Binding {
                        declaration: None,
                        target: Target::Local(id),
                        scheme: TypeScheme::mono(t.clone()),
                    },
                );
                Ok(Pat::Bind(id, t.clone()))
            }
            PatternKind::Lit(l) => {
                if irrefutable {
                    return Err(Diagnostic::new(
                        p.span,
                        "literal pattern is refutable; use match",
                    ));
                }
                self.unify(t, &l.ty(), p.span, Expectation::Pattern)?;
                Ok(Pat::Lit(l.clone()))
            }
            PatternKind::Ctor(n, ps) => {
                let b = env
                    .get(n)
                    .ok_or_else(|| {
                        crate::resolve::unknown_name(
                            p.span,
                            "UNKNOWN CONSTRUCTOR",
                            format!("unknown constructor `{n}`"),
                            n,
                            env.iter()
                                .filter(|(_, b)| matches!(b.target, Target::Ctor(_)))
                                .map(|(n, _)| n.as_str()),
                        )
                    })?
                    .clone();
                let Target::Ctor(id) = b.target else {
                    return Err(Diagnostic::new(p.span, "pattern name is not a constructor"));
                };
                if irrefutable && self.types[&id.ty].ctors.len() != 1 {
                    return Err(Diagnostic::new(
                        p.span,
                        format!("pattern `{n}` is refutable; use match"),
                    ));
                }
                let (mut ct, _) = self.instantiate(&b.scheme);
                let mut fields = vec![];
                while let CoreType::Fun(a, b) = ct {
                    fields.push(*a);
                    ct = *b
                }
                if fields.len() != ps.len() {
                    return Err(Diagnostic::new(
                        p.span,
                        "constructor pattern arity mismatch",
                    ));
                }
                self.unify(t, &ct, p.span, Expectation::Pattern)?;
                let pats = ps
                    .iter()
                    .zip(fields)
                    .map(|(p, t)| self.pattern(p, &t, env, scope, seen, irrefutable))
                    .collect::<Result<_>>()?;
                Ok(Pat::Ctor(id, pats))
            }
        }
    }
    fn zonk_pat(&self, p: &mut Pat) {
        match p {
            Pat::Bind(_, t) => *t = self.zonk(t),
            Pat::Ctor(_, ps) => {
                for p in ps {
                    self.zonk_pat(p)
                }
            }
            _ => {}
        }
    }
    fn patterns(
        &mut self,
        cols: Vec<(CoreExpr, CoreType)>,
        clauses: Vec<(Vec<Pattern>, &Body, Span)>,
        env: &Env,
        scope: &Scope,
        span: Span,
    ) -> Result<(CoreExpr, CoreType)> {
        let result = self.fresh();
        let mut rows = vec![];
        let mut spans = vec![];
        let first_arm = clauses[0].2;
        for (index, (patterns, body, cspan)) in clauses.into_iter().enumerate() {
            if patterns.len() != cols.len() {
                return Err(Diagnostic::new(
                    cspan,
                    "patterned function clauses have different arities",
                ));
            }
            let mut env = env.clone();
            let mut seen = BTreeSet::new();
            let pats = patterns
                .iter()
                .zip(&cols)
                .map(|(p, (_, t))| self.pattern(p, t, &mut env, scope, &mut seen, false))
                .collect::<Result<_>>()?;
            let (body, t) = self.body(body, &env, scope)?;
            self.unify(
                &result,
                &t,
                cspan,
                Expectation::MatchBranch(index + 1, first_arm),
            )?;
            rows.push(Row {
                pats,
                body,
                index,
                aliases: vec![],
            });
            spans.push(cspan)
        }
        for r in &mut rows {
            for p in &mut r.pats {
                self.zonk_pat(p)
            }
            lower::map_expr(&mut r.body, &|t| self.zonk(t))
        }
        let cols = cols.into_iter().map(|(e, t)| (e, self.zonk(&t))).collect();
        let result = self.zonk(&result);
        let mut compiler = Compiler {
            types: &self.types,
            next: &mut self.next_local,
            reached: BTreeSet::new(),
            span,
            result: result.clone(),
        };
        let core = compiler.compile(cols, rows)?;
        for (index, span) in spans.into_iter().enumerate() {
            if !compiler.reached.contains(&index) {
                return Err(Diagnostic::new(span, "unreachable pattern clause"));
            }
        }
        Ok((core, result))
    }
    /// A destructuring initializer is the definition of all of its binders.
    /// Annotation variables are therefore available throughout that initializer,
    /// and are generalized independently on each projected field afterward.
    fn binding_annotations(&mut self, p: &Pattern, scope: &mut Scope) -> Result<()> {
        match &p.kind {
            PatternKind::Bind(_, Some(ty)) => {
                self.annotation(ty, scope, true)?;
            }
            PatternKind::Ctor(_, fields) => {
                for p in fields {
                    self.binding_annotations(p, scope)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    fn let_bindings(
        &mut self,
        bs: &[(Pattern, Expr)],
        body: &Body,
        env: &Env,
        scope: &Scope,
    ) -> Result<(CoreExpr, CoreType)> {
        if bs.is_empty() {
            return self.body(body, env, scope);
        }
        let (p, e) = &bs[0];
        let span = p.span;
        let mut binding_scope = scope.clone();
        self.binding_annotations(p, &mut binding_scope)?;
        let introduced: Vec<_> = binding_scope
            .iter()
            .filter(|(n, _)| !scope.contains_key(*n))
            .filter_map(|(_, t)| {
                if let CoreType::Var(v) = t {
                    Some(*v)
                } else {
                    None
                }
            })
            .collect();
        let annotation = if let PatternKind::Bind(_, Some(a)) = &p.kind {
            Some(self.annotation(a, &mut binding_scope, false)?)
        } else {
            None
        };
        let (rhs, t) = self.expr(e, env, &binding_scope)?;
        if let Some(a) = annotation {
            self.unify(&a, &t, span, Expectation::General)?
        }
        let outer = self.env_free(env);
        if introduced.iter().any(|v| outer.contains(v)) {
            return Err(Diagnostic::new(
                span,
                "annotation type variable escapes into its environment",
            ));
        }
        if let PatternKind::Bind(n, _) = &p.kind {
            let vars = if is_non_expansive(&rhs) {
                self.generalize(std::slice::from_ref(&t), env, scope)
            } else {
                vec![]
            };
            let t = self.zonk(&t);
            let id = self.local();
            let mut env = env.clone();
            env.insert(
                n.clone(),
                Binding {
                    declaration: None,
                    target: Target::Local(id),
                    scheme: TypeScheme {
                        vars: vars.clone(),
                        body: t.clone(),
                    },
                },
            );
            let (c, result) = self.let_bindings(&bs[1..], body, &env, scope)?;
            return Ok((
                CoreExpr::Let {
                    id,
                    ty_params: vars,
                    val_ty: t,
                    rhs: Box::new(rhs),
                    body: Box::new(c),
                    span,
                },
                result,
            ));
        }
        if matches!(p.kind, PatternKind::Wild) {
            let id = self.local();
            let vars = if is_non_expansive(&rhs) {
                self.generalize(std::slice::from_ref(&t), env, scope)
            } else {
                vec![]
            };
            let (c, result) = self.let_bindings(&bs[1..], body, env, scope)?;
            return Ok((
                CoreExpr::Let {
                    id,
                    ty_params: vars,
                    val_ty: self.zonk(&t),
                    rhs: Box::new(rhs),
                    body: Box::new(c),
                    span,
                },
                result,
            ));
        }
        let mut pat_env = env.clone();
        let mut pat = self.pattern(
            p,
            &t,
            &mut pat_env,
            &binding_scope,
            &mut BTreeSet::new(),
            true,
        )?;
        let outer = self.env_free(env);
        if introduced.iter().any(|v| outer.contains(v)) {
            return Err(Diagnostic::new(
                span,
                "annotation type variable escapes into its environment",
            ));
        }
        let vars = if is_non_expansive(&rhs) {
            self.generalize(std::slice::from_ref(&t), env, scope)
        } else {
            vec![]
        };
        let t = self.zonk(&t);
        self.zonk_pat(&mut pat);
        let tmp = self.local();
        let mut projections = vec![];
        self.projections(
            &pat,
            &t,
            CoreExpr::Local {
                id: tmp,
                ty_args: vars.iter().map(|v| CoreType::Var(*v)).collect(),
                span,
            },
            &mut projections,
            span,
        );
        // Each pure projection receives independent type parameters: a polymorphic
        // destructuring binding has the same generalization as an ordinary let.
        let mut env = env.clone();
        let mut wrappers = vec![];
        for (id, pt, mut projection) in projections {
            let fresh_vars: Vec<_> = vars
                .iter()
                .map(|_| match self.fresh() {
                    CoreType::Var(v) => v,
                    _ => unreachable!(),
                })
                .collect();
            let sub = vars
                .iter()
                .copied()
                .zip(fresh_vars.iter().map(|v| CoreType::Var(*v)))
                .collect();
            let pt = lower::substitute(&pt, &sub);
            lower::map_expr(&mut projection, &|t| lower::substitute(t, &sub));
            let name = pat_env
                .iter()
                .find_map(|(n, b)| matches!(b.target,Target::Local(i)if i==id).then(|| n.clone()))
                .unwrap();
            env.insert(
                name,
                Binding {
                    declaration: None,
                    target: Target::Local(id),
                    scheme: TypeScheme {
                        vars: fresh_vars.clone(),
                        body: pt.clone(),
                    },
                },
            );
            wrappers.push((id, fresh_vars, pt, projection));
        }
        let (mut c, result) = self.let_bindings(&bs[1..], body, &env, scope)?;
        for (id, ty_params, val_ty, rhs) in wrappers.into_iter().rev() {
            c = CoreExpr::Let {
                id,
                ty_params,
                val_ty,
                rhs: Box::new(rhs),
                body: Box::new(c),
                span,
            }
        }
        Ok((
            CoreExpr::Let {
                id: tmp,
                ty_params: vars,
                val_ty: t,
                rhs: Box::new(rhs),
                body: Box::new(c),
                span,
            },
            result,
        ))
    }
    fn projections(
        &mut self,
        p: &Pat,
        t: &CoreType,
        value: CoreExpr,
        out: &mut Vec<(LocalId, CoreType, CoreExpr)>,
        span: Span,
    ) {
        match p {
            Pat::Bind(id, ty) => out.push((*id, ty.clone(), value)),
            Pat::Ctor(ctor, ps) => {
                let d = &self.types[&ctor.ty];
                let CoreType::Adt(_, args) = t else {
                    unreachable!()
                };
                let sub = d.params.iter().copied().zip(args.iter().cloned()).collect();
                let fields: Vec<_> = d
                    .ctors
                    .iter()
                    .find(|c| c.id == *ctor)
                    .unwrap()
                    .fields
                    .iter()
                    .map(|t| lower::substitute(t, &sub))
                    .collect();
                for (i, p) in ps.iter().enumerate() {
                    let binders: Vec<_> =
                        fields.iter().map(|t| (self.local(), t.clone())).collect();
                    let field = CoreExpr::Local {
                        id: binders[i].0,
                        ty_args: vec![],
                        span,
                    };
                    let mut nested = vec![];
                    self.projections(p, &fields[i], field, &mut nested, span);
                    for (id, ty, body) in nested {
                        out.push((
                            id,
                            ty.clone(),
                            CoreExpr::Case {
                                scrutinee: Box::new(value.clone()),
                                scrutinee_ty: t.clone(),
                                result_ty: ty,
                                arms: vec![CoreCaseArm::Ctor {
                                    ctor: *ctor,
                                    binders: binders.clone(),
                                    body,
                                }],
                                default: None,
                                span,
                            },
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    fn body(&mut self, b: &Body, env: &Env, scope: &Scope) -> Result<(CoreExpr, CoreType)> {
        let (env, groups) = self.definitions(&b.defs, env, scope, None)?;
        let mut expressions = vec![];
        let mut result = CoreType::Prim(PrimType::Unit);
        for (i, e) in b.exprs.iter().enumerate() {
            let (c, t) = self.expr(e, &env, scope)?;
            if i + 1 != b.exprs.len() {
                self.unify(
                    &CoreType::Prim(PrimType::Unit),
                    &t,
                    e.span,
                    Expectation::Sequence,
                )?
            }
            result = t.clone();
            expressions.push((c, t, e.span))
        }
        let (mut c, _, _) = expressions
            .pop()
            .ok_or_else(|| Diagnostic::new(b.span, "empty body"))?;
        for (rhs, val_ty, span) in expressions.into_iter().rev() {
            c = CoreExpr::Let {
                id: self.local(),
                ty_params: vec![],
                val_ty,
                rhs: Box::new(rhs),
                body: Box::new(c),
                span,
            }
        }
        for group in groups.into_iter().rev() {
            if group.recursive {
                let bindings = group
                    .items
                    .into_iter()
                    .map(|item| CoreRecBinding {
                        id: match item.target {
                            Target::Local(id) => id,
                            _ => unreachable!(),
                        },
                        ty: item.scheme.body,
                        rhs: item.body,
                    })
                    .collect();
                c = CoreExpr::LetRec {
                    ty_params: group.vars,
                    bindings,
                    body: Box::new(c),
                    span: group.span,
                }
            } else {
                let item = group.items.into_iter().next().unwrap();
                let Target::Local(id) = item.target else {
                    unreachable!()
                };
                c = CoreExpr::Let {
                    id,
                    ty_params: item.scheme.vars,
                    val_ty: item.scheme.body,
                    rhs: Box::new(item.body),
                    body: Box::new(c),
                    span: group.span,
                }
            }
        }
        Ok((c, result))
    }
    fn definitions(
        &mut self,
        defs: &[Definition],
        outer: &Env,
        scope: &Scope,
        module: Option<(&str, bool)>,
    ) -> Result<(Env, Vec<Group>)> {
        let mut env = outer.clone();
        let mut output = vec![];
        for indices in crate::resolve::groups(defs)? {
            let before = env.clone();
            let mut checking = vec![];
            let mut pending_annotations = vec![];
            for &i in &indices {
                let d = &defs[i];
                let mut scoped = scope.clone();
                let t = if let Some(a) = &d.annotation {
                    self.annotation(a, &mut scoped, true)?
                } else {
                    self.fresh()
                };
                if indices.len() > 1 {
                    let introduced: Vec<_> = scoped
                        .iter()
                        .filter(|(n, _)| !scope.contains_key(*n))
                        .filter_map(|(_, t)| {
                            if let CoreType::Var(v) = t {
                                Some(*v)
                            } else {
                                None
                            }
                        })
                        .collect();
                    for v in &introduced {
                        self.rigid.remove(v);
                    }
                    pending_annotations.push((d.span, introduced));
                }
                let target = if let Some((name, _)) = module {
                    Target::Global(DefId(format!("{name}.{}", d.name)))
                } else {
                    Target::Local(self.local())
                };
                env.insert(
                    d.name.clone(),
                    Binding {
                        declaration: d.decl_span,
                        target: target.clone(),
                        scheme: TypeScheme::mono(t.clone()),
                    },
                );
                checking.push((i, target, t, scoped));
            }
            let mut items = vec![];
            let mut group_introduced = vec![];
            for (i, target, t, scoped) in checking {
                let d = &defs[i];
                let (c, inferred) = self.expr(&d.value, &env, &scoped)?;
                self.unify(
                    &t,
                    &inferred,
                    d.span,
                    d.decl_span.map_or(Expectation::General, |span| {
                        Expectation::Declaration(&d.name, span)
                    }),
                )?;
                if module.is_some_and(|(_, entry)| entry) && d.name == "main" {
                    self.unify(
                        &t,
                        &CoreType::fun(
                            CoreType::vec(CoreType::Prim(PrimType::String)),
                            CoreType::Prim(PrimType::Int),
                        ),
                        d.span,
                        Expectation::General,
                    )?
                }
                let environment = self.env_free(&before);
                for (n, var) in &scoped {
                    if !scope.contains_key(n) {
                        if let CoreType::Var(v) = var {
                            if environment.contains(v) {
                                return Err(Diagnostic::new(
                                    d.span,
                                    "rigid annotation type variable escapes into environment",
                                ));
                            }
                            group_introduced.push((d.span, *v));
                        }
                    }
                }
                items.push(Item {
                    name: d.name.clone(),
                    declaration: d.decl_span,
                    target,
                    scheme: TypeScheme::mono(t),
                    body: c,
                    span: d.span,
                });
            }
            // Each annotation has its own universal scope. During a mutual
            // SCC, solve shared monotypes first, then check that every annotated
            // parameter is still independent and universal. This permits alpha-
            // equivalent sibling declarations without enabling specialization or
            // polymorphic recursion (all recursive occurrences shared monotypes).
            let mut environmental = self.env_free(&before);
            for t in scope.values() {
                lower::free(&self.zonk(t), &mut environmental);
            }
            for (span, introduced) in pending_annotations {
                let mut distinct = BTreeSet::new();
                for v in introduced {
                    let CoreType::Var(representative) = self.zonk(&CoreType::Var(v)) else {
                        return Err(Diagnostic::new(
                            span,
                            "cannot specialize rigid annotation type variable",
                        ));
                    };
                    if !distinct.insert(representative) || environmental.contains(&representative) {
                        return Err(Diagnostic::new(span, "rigid annotation type variables must remain independent of each other and the environment"));
                    }
                    self.rigid.insert(representative);
                }
            }
            let generalizable = items.iter().all(|i| is_non_expansive(&i.body));
            let candidate_vars = self.generalize(
                &items
                    .iter()
                    .map(|i| i.scheme.body.clone())
                    .collect::<Vec<_>>(),
                &before,
                scope,
            );
            let vars = if generalizable {
                candidate_vars
            } else {
                for (span, v) in group_introduced {
                    if let CoreType::Var(rep) = self.zonk(&CoreType::Var(v)) {
                        if candidate_vars.contains(&rep) {
                            return Err(Diagnostic::new(
                                span,
                                "polymorphic binding requires a non-expansive value",
                            ));
                        }
                    }
                }
                if module.is_some() {
                    self.weak_globals.extend(candidate_vars.iter().copied());
                }
                vec![]
            };
            for item in &mut items {
                item.scheme = TypeScheme {
                    vars: vars.clone(),
                    body: self.zonk(&item.scheme.body),
                };
                env.insert(
                    item.name.clone(),
                    Binding {
                        declaration: item.declaration,
                        target: item.target.clone(),
                        scheme: item.scheme.clone(),
                    },
                );
            }
            if module.is_some() {
                let schemes = items
                    .iter()
                    .map(|i| {
                        let Target::Global(id) = &i.target else {
                            unreachable!()
                        };
                        (id.clone(), i.scheme.clone())
                    })
                    .collect();
                for item in &mut items {
                    lower::recursive_globals(&mut item.body, &schemes)
                }
            }
            let recursive = items.len() > 1 || matches!(items[0].body, CoreExpr::Lam { .. });
            let span = items[0].span;
            output.push(Group {
                vars,
                items,
                recursive,
                span,
            });
        }
        Ok((env, output))
    }
}
struct Item {
    declaration: Option<Span>,
    name: String,
    target: Target,
    scheme: TypeScheme,
    body: CoreExpr,
    span: Span,
}
struct Group {
    vars: Vec<TyVarId>,
    items: Vec<Item>,
    recursive: bool,
    span: Span,
}

/// Infer modules in import order and emit explicit Core. Execution callers must
/// independently verify the result before compiling it to bytecode.
pub fn infer(program: &Program) -> Result<CoreProgram> {
    infer_with_globals(program, &BTreeMap::new())
}

/// Infer a live expression against already verified global schemes.
pub fn infer_with_globals(
    program: &Program,
    globals: &BTreeMap<DefId, TypeScheme>,
) -> Result<CoreProgram> {
    fn record_free(ty: &CoreType, max_ty: &mut u32) {
        let mut vars = BTreeSet::new();
        lower::free(ty, &mut vars);
        for v in vars {
            *max_ty = (*max_ty).max(v.0);
        }
    }
    let mut max_ty = 99u32;
    for scheme in globals.values() {
        for v in &scheme.vars {
            max_ty = max_ty.max(v.0);
        }
        record_free(&scheme.body, &mut max_ty);
    }
    for decl in &program.types {
        for v in &decl.params {
            max_ty = max_ty.max(v.0);
        }
        for ctor in &decl.ctors {
            for field in &ctor.fields {
                record_free(field, &mut max_ty);
            }
        }
    }
    let mut inference = Infer {
        next_ty: max_ty + 1,
        next_local: 0,
        sub: BTreeMap::new(),
        rigid: BTreeSet::new(),
        weak_globals: vec![],
        annotation_names: BTreeMap::new(),
        types: program.types.iter().map(|d| (d.id, d.clone())).collect(),
        names: BTreeMap::new(),
    };
    let mut known = globals.clone();
    let mut declarations = BTreeMap::new();
    let mut defs = vec![];
    for module in &program.modules {
        inference.names = module.types.clone();
        let mut env = Env::new();
        let record = CoreType::Adt(prims::ENV, vec![]);
        for (index, (name, field)) in prims::ENV_FIELDS.into_iter().enumerate() {
            let ty = CoreType::Prim(field);
            for (update, prefix, body) in [
                (false, "env-", CoreType::fun(record.clone(), ty.clone())),
                (
                    true,
                    "env-with-",
                    CoreType::fun(ty, CoreType::fun(record.clone(), record.clone())),
                ),
            ] {
                env.insert(
                    format!("{prefix}{name}"),
                    Binding {
                        declaration: None,
                        target: Target::EnvField(index, update),
                        scheme: TypeScheme::mono(body),
                    },
                );
            }
        }
        for (name, value) in &module.values {
            let (target, scheme) = match value {
                ValueRef::Prim(op) => (Target::Prim(op.clone()), prims::signature(op).unwrap()),
                ValueRef::Ctor(id) => {
                    let d = &inference.types[&id.ty];
                    let ctor = d.ctors.iter().find(|c| c.id == *id).unwrap();
                    let mut t =
                        CoreType::Adt(id.ty, d.params.iter().map(|v| CoreType::Var(*v)).collect());
                    for f in ctor.fields.iter().rev() {
                        t = CoreType::fun(f.clone(), t)
                    }
                    (
                        Target::Ctor(*id),
                        TypeScheme {
                            vars: d.params.clone(),
                            body: t,
                        },
                    )
                }
                ValueRef::Global(id) => {
                    let Some(scheme) = known.get(id) else {
                        continue;
                    };
                    (Target::Global(id.clone()), scheme.clone())
                }
            };
            let declaration = if let Target::Global(id) = &target {
                declarations.get(id).copied()
            } else {
                None
            };
            env.insert(
                name.clone(),
                Binding {
                    declaration,
                    target,
                    scheme,
                },
            );
        }
        for def in &module.defs {
            if let Some(span) = def.decl_span {
                declarations.insert(DefId(format!("{}.{}", module.name, def.name)), span);
            }
        }
        let (_, groups) = inference.definitions(
            &module.defs,
            &env,
            &Scope::new(),
            Some((&module.name, module.name == program.entry)),
        )?;
        let module_start = defs.len();
        for group in groups {
            for item in group.items {
                let Target::Global(id) = item.target else {
                    unreachable!()
                };
                defs.push(CoreDef {
                    id,
                    scheme: item.scheme,
                    body: item.body,
                    deps: vec![],
                    span: item.span,
                })
            }
        }
        for d in &mut defs[module_start..] {
            d.scheme.body = inference.zonk(&d.scheme.body);
            let mut free = BTreeSet::new();
            lower::free(&d.scheme.body, &mut free);
            let bound: BTreeSet<_> = d.scheme.vars.iter().copied().collect();
            let unresolved: BTreeMap<_, _> = free
                .difference(&bound)
                .map(|v| (*v, CoreType::Prim(PrimType::Unit)))
                .collect();
            if !unresolved.is_empty() {
                if d.id.0.ends_with(".$eval") {
                    d.scheme.body = lower::substitute(&d.scheme.body, &unresolved);
                } else {
                    return Err(Diagnostic::new(
                        d.span,
                        "polymorphic binding requires a non-expansive value",
                    ));
                }
            }
            known.insert(d.id.clone(), d.scheme.clone());
        }
        inference.weak_globals.clear();
    }
    // Meta variables that occur only in an erased intermediate type have no
    // observable type constraint; select Unit to close the explicit artifact.
    let mut retained = BTreeSet::new();
    for d in &defs {
        retained.extend(d.scheme.vars.iter().copied());
        quantifiers(&d.body, &mut retained)
    }
    for d in &mut defs {
        d.scheme.body = inference.zonk(&d.scheme.body);
        lower::map_expr(&mut d.body, &|t| {
            let t = inference.zonk(t);
            let mut free = BTreeSet::new();
            lower::free(&t, &mut free);
            let defaults = free
                .difference(&retained)
                .map(|v| (*v, CoreType::Prim(PrimType::Unit)))
                .collect();
            lower::substitute(&t, &defaults)
        });
    }
    let schemes: BTreeMap<_, _> = globals
        .iter()
        .map(|(id, scheme)| (id.clone(), scheme.clone()))
        .chain(defs.iter().map(|d| (d.id.clone(), d.scheme.clone())))
        .collect();
    for d in &mut defs {
        let mut globals = BTreeSet::new();
        let mut type_ids = BTreeSet::new();
        type_references(&d.scheme.body, &mut type_ids);
        dependency_references(&d.body, &mut globals, &mut type_ids, &inference.types);
        for id in &globals {
            type_references(&schemes[id].body, &mut type_ids);
        }
        d.deps = type_ids
            .into_iter()
            .map(|id| DepRef::Type { id })
            .chain(globals.into_iter().map(|id| DepRef::Def {
                expected_scheme: schemes[&id].clone(),
                id,
            }))
            .collect();
    }
    Ok(CoreProgram {
        types: program.types.clone(),
        defs,
    })
}
fn quantifiers(e: &CoreExpr, out: &mut BTreeSet<TyVarId>) {
    use CoreExpr::*;
    match e {
        Let {
            ty_params,
            rhs,
            body,
            ..
        } => {
            out.extend(ty_params);
            quantifiers(rhs, out);
            quantifiers(body, out)
        }
        LetRec {
            ty_params,
            bindings,
            body,
            ..
        } => {
            out.extend(ty_params);
            for b in bindings {
                quantifiers(&b.rhs, out)
            }
            quantifiers(body, out)
        }
        Lam { body, .. } => quantifiers(body, out),
        App { func, arg, .. } => {
            quantifiers(func, out);
            quantifiers(arg, out)
        }
        If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            quantifiers(cond, out);
            quantifiers(then_br, out);
            quantifiers(else_br, out)
        }
        Case {
            scrutinee,
            arms,
            default,
            ..
        } => {
            quantifiers(scrutinee, out);
            for a in arms {
                match a {
                    CoreCaseArm::Ctor { body, .. } | CoreCaseArm::Lit { body, .. } => {
                        quantifiers(body, out)
                    }
                }
            }
            if let Some(d) = default {
                quantifiers(d, out)
            }
        }
        VecLit { elems, .. } => {
            for e in elems {
                quantifiers(e, out)
            }
        }
        _ => {}
    }
}

fn type_references(t: &CoreType, out: &mut BTreeSet<TypeId>) {
    match t {
        CoreType::Adt(id, args) => {
            out.insert(*id);
            for t in args {
                type_references(t, out);
            }
        }
        CoreType::Fun(a, b) => {
            type_references(a, out);
            type_references(b, out);
        }
        CoreType::Vec(t)
        | CoreType::IntMap(t)
        | CoreType::Fiber(t)
        | CoreType::Chan(t)
        | CoreType::StrMap(t) => type_references(t, out),
        _ => {}
    }
}
/// Include explicit annotations as well as instantiated implicit signatures:
/// e.g. `str->int` introduces Option even when its result is discarded.
fn dependency_references(
    e: &CoreExpr,
    globals: &mut BTreeSet<DefId>,
    types: &mut BTreeSet<TypeId>,
    declarations: &BTreeMap<TypeId, CoreTypeDecl>,
) {
    use CoreExpr::*;
    match e {
        Lit { .. } => {}
        Global { id, ty_args, .. } => {
            globals.insert(id.clone());
            for t in ty_args {
                type_references(t, types);
            }
        }
        Local { ty_args, .. } => {
            for t in ty_args {
                type_references(t, types);
            }
        }
        Ctor { id, ty_args, .. } => {
            types.insert(id.ty);
            for t in ty_args {
                type_references(t, types);
            }
            let d = &declarations[&id.ty];
            let sub = d
                .params
                .iter()
                .copied()
                .zip(ty_args.iter().cloned())
                .collect();
            for field in &d.ctors.iter().find(|c| c.id == *id).unwrap().fields {
                type_references(&lower::substitute(field, &sub), types);
            }
        }
        Prim { op, ty_args, .. } => {
            let scheme = prims::signature(op).expect("inference resolved primitive");
            for t in ty_args {
                type_references(t, types);
            }
            let sub = scheme
                .vars
                .iter()
                .copied()
                .zip(ty_args.iter().cloned())
                .collect();
            type_references(&lower::substitute(&scheme.body, &sub), types);
        }
        Lam { param_ty, body, .. } => {
            type_references(param_ty, types);
            dependency_references(body, globals, types, declarations);
        }
        App { func, arg, .. } => {
            dependency_references(func, globals, types, declarations);
            dependency_references(arg, globals, types, declarations);
        }
        Let {
            val_ty, rhs, body, ..
        } => {
            type_references(val_ty, types);
            dependency_references(rhs, globals, types, declarations);
            dependency_references(body, globals, types, declarations);
        }
        LetRec { bindings, body, .. } => {
            for b in bindings {
                type_references(&b.ty, types);
                dependency_references(&b.rhs, globals, types, declarations);
            }
            dependency_references(body, globals, types, declarations);
        }
        If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            dependency_references(cond, globals, types, declarations);
            dependency_references(then_br, globals, types, declarations);
            dependency_references(else_br, globals, types, declarations);
        }
        VecLit { elem_ty, elems, .. } => {
            type_references(elem_ty, types);
            for e in elems {
                dependency_references(e, globals, types, declarations);
            }
        }
        Case {
            scrutinee,
            scrutinee_ty,
            result_ty,
            arms,
            default,
            ..
        } => {
            type_references(scrutinee_ty, types);
            type_references(result_ty, types);
            dependency_references(scrutinee, globals, types, declarations);
            for arm in arms {
                let body = match arm {
                    CoreCaseArm::Ctor {
                        ctor,
                        binders,
                        body,
                    } => {
                        types.insert(ctor.ty);
                        for (_, t) in binders {
                            type_references(t, types);
                        }
                        body
                    }
                    CoreCaseArm::Lit { body, .. } => body,
                };
                dependency_references(body, globals, types, declarations);
            }
            if let Some(e) = default {
                dependency_references(e, globals, types, declarations);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn checked(s: &str) -> Result<CoreProgram> {
        let p = crate::resolve::resolve_source(&format!("(module test) {s}"))?;
        let c = infer(&p)?;
        crate::core::verify::verify(&c)?;
        Ok(c)
    }
    #[test]
    fn polymorphic_destructuring_and_acyclic_definitions() {
        for source in [
 "(define (main args) (let [(Pair [id : a -> a] n) (Pair (fn [[x : a]] x) 42)] (if (id true) (id n) 0)))",
 "(define (main args) (let [(Pair id other) (Pair (fn [x] x) (fn [y] y)) a (id true) b (id 42)] (if a (other b) 0)))",
 "(define (main args) (define first (id true)) (define second (id 42)) (define (id x) x) (if first second 0))",
 "(define [id : a -> a] (fn [[x : a]] x)) (define (main args) (if (id true) (id 42) 0))",
 "(define (main args) (let [[id : a -> a] (fn [[x : a]] x)] (if (id true) (id 42) 0)))",
 "(define (loop x n) (if (int= n 0) x (loop x (- n 1)))) (define (main args) (if (loop true 2) (loop 42 2) 0))",
 "(decl f : a -> Int -> a) (decl g : b -> Int -> b) (define (f x n) (if (int= n 0) x (g x (- n 1)))) (define (g x n) (if (int= n 0) x (f x (- n 1))))",
 "(define-record (Box a) [value : a]) (define (main args) (let [box (box-with-value 42 (Box 1))] (box-value box)))",
 "(decl f : a -> b -> a) (define (f x y) (define (g [z : b]) x) (g y))",
 ]{
            let core=checked(source).unwrap_or_else(|e|panic!("{source}\n{e}"));
            if let Some(main)=core.defs.iter().find(|d|d.id.0=="test.main") {
                assert_eq!(main.scheme, TypeScheme::mono(CoreType::fun(CoreType::vec(CoreType::Prim(PrimType::String)),CoreType::Prim(PrimType::Int))));
            } else {
                let f=core.defs.iter().find(|d|d.id.0=="test.f").unwrap();
                let vars=&f.scheme.vars;
                let expected=if source.contains("decl g") {
                    assert_eq!(vars.len(),1);
                    CoreType::fun(CoreType::Var(vars[0]),CoreType::fun(CoreType::Prim(PrimType::Int),CoreType::Var(vars[0])))
                } else {
                    assert_eq!(vars.len(),2);
                    CoreType::fun(CoreType::Var(vars[0]),CoreType::fun(CoreType::Var(vars[1]),CoreType::Var(vars[0])))
                };
                assert_eq!(f.scheme.body,expected);
            }
        }
    }
    #[test]
    fn reject_escaping_skolems_and_unbound_annotations() {
        for (source, reason, offending) in [
            (
                "(define (f x) (let [[y : a] x] y))",
                "annotation type variable escapes",
                "[y : a]",
            ),
            (
                "(define (outer x) (let [[f : a -> a] (fn [y] x)] f))",
                "annotation type variable escapes",
                "[f : a -> a]",
            ),
            (
                "(define (outer x) (let [(Pair [f : a -> a] n) (Pair (fn [y] x) 1)] f))",
                "annotation type variable escapes",
                "(Pair [f : a -> a] n)",
            ),
            (
                "(define (f x) (let [(Pair [id : a -> a] n) (Pair (fn [y] 42) 1)] id))",
                "rigid type variable",
                "[id : a -> a]",
            ),
            (
                "(define (f [x : a]) x)",
                "unbound annotation type variable",
                "a",
            ),
            (
                "(define [id : a -> a] (fn [x] 42))",
                "rigid type variable",
                "(define [id : a -> a] (fn [x] 42))",
            ),
            (
                "(define (f x) (f [x]))",
                "infinite type (occurs check)",
                "(define (f x) (f [x]))",
            ),
            (
                "(define (f x) (match x [true 1] [false 2] [_ 3]))",
                "unreachable pattern clause",
                "[_ 3]",
            ),
        ] {
            let error = checked(source).expect_err(source);
            assert!(error.message.contains(reason), "{source}: {error}");
            assert_eq!(error.span.file_id, 0);
            let input = format!("(module test) {source}");
            assert_eq!(
                &input[error.span.start as usize..error.span.end as usize],
                offending,
                "{error}"
            );
        }
    }
    #[test]
    fn inferred_schemes_are_principal_and_dependencies_are_minimal() {
        let core=checked("(define-type Unused (Unused Int)) (define-record (Box a) [value : a]) (define answer 42) (define (id x) x) (define (constant x y) x) (define boxed (Box 7)) (define (unwrap b) (match b [(Box x) x])) (define read-int str->int) (define (discard s) (let [_ (str->int s)] 0)) (define alias boxed) (define combined (Pair (Some 1) (Box 2)))").unwrap();
        let def = |name: &str| {
            core.defs
                .iter()
                .find(|d| d.id.0 == format!("test.{name}"))
                .unwrap()
        };
        let int = CoreType::Prim(PrimType::Int);
        let box_id = core
            .types
            .iter()
            .find(|t| t.name.ends_with("Box"))
            .unwrap()
            .id;
        assert_eq!(def("answer").scheme, TypeScheme::mono(int.clone()));
        assert!(def("answer").deps.is_empty());
        for (name, count) in [("id", 1), ("constant", 2)] {
            let scheme = &def(name).scheme;
            assert_eq!(scheme.vars.len(), count);
            let a = CoreType::Var(scheme.vars[0]);
            let expected = if count == 1 {
                CoreType::fun(a.clone(), a)
            } else {
                CoreType::fun(a.clone(), CoreType::fun(CoreType::Var(scheme.vars[1]), a))
            };
            assert_eq!(scheme.body, expected);
            assert!(def(name).deps.is_empty());
        }
        let mut combined_ids = vec![prims::OPTION, prims::PAIR, box_id];
        combined_ids.sort();
        assert_eq!(
            def("combined").deps,
            combined_ids
                .into_iter()
                .map(|id| DepRef::Type { id })
                .collect::<Vec<_>>()
        );
        assert_eq!(
            def("boxed").scheme,
            TypeScheme::mono(CoreType::Adt(box_id, vec![int.clone()]))
        );
        assert_eq!(def("boxed").deps, vec![DepRef::Type { id: box_id }]);
        let unwrap = &def("unwrap").scheme;
        assert_eq!(unwrap.vars.len(), 1);
        let a = CoreType::Var(unwrap.vars[0]);
        assert_eq!(
            unwrap.body,
            CoreType::fun(CoreType::Adt(box_id, vec![a.clone()]), a)
        );
        assert_eq!(def("unwrap").deps, vec![DepRef::Type { id: box_id }]);
        assert_eq!(
            def("read-int").scheme,
            TypeScheme::mono(CoreType::fun(
                CoreType::Prim(PrimType::String),
                CoreType::Adt(prims::OPTION, vec![int.clone()])
            ))
        );
        assert_eq!(
            def("read-int").deps,
            vec![DepRef::Type { id: prims::OPTION }]
        );
        assert_eq!(
            def("discard").scheme,
            TypeScheme::mono(CoreType::fun(CoreType::Prim(PrimType::String), int))
        );
        assert_eq!(
            def("discard").deps,
            vec![DepRef::Type { id: prims::OPTION }]
        );
        assert_eq!(
            def("alias").deps,
            vec![
                DepRef::Type { id: box_id },
                DepRef::Def {
                    id: def("boxed").id.clone(),
                    expected_scheme: def("boxed").scheme.clone()
                }
            ]
        );
    }
}
