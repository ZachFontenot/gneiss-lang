//! Structural checks shared by all consumers of pre-ownership LIR.
use super::lir::*;
use crate::{
    core::ir::CtorId,
    diag::{Diagnostic, Result},
    span::Span,
};
use std::collections::{BTreeMap, BTreeSet};

fn check(ok: bool, span: Span, message: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Diagnostic::new(span, message))
    }
}

pub fn verify_lir(p: &LirProgram) -> Result<()> {
    let root = Span::default();
    let mut spans = BTreeSet::new();
    for span in &p.spans {
        check(spans.insert(span), *span, "duplicate LIR span")?;
    }
    for (&id, layout) in &p.types {
        check(
            layout.id == id && !layout.ctors.is_empty(),
            root,
            "invalid LIR type layout",
        )?;
        for (&tag, ctor) in &layout.ctors {
            check(
                ctor.id == CtorId { ty: id, tag } && ctor.nullary == (ctor.arity == 0),
                root,
                "invalid LIR constructor layout",
            )?;
        }
    }
    let mut names = BTreeSet::new();
    for global in &p.globals {
        check(names.insert(&global.id), root, "duplicate LIR global")?;
        let init = function(p, global.init_fn, root)?;
        check(
            init.params.is_empty(),
            root,
            "LIR initializer must be nullary",
        )?;
        check(
            global.is_function == global.direct_fn.is_some(),
            root,
            "invalid LIR function manifest",
        )?;
        if let Some(id) = global.direct_fn {
            let direct = function(p, id, root)?;
            check(
                !direct.params.is_empty()
                    && !direct.params[0].is_env
                    && init.result_ty == LirType::Fun,
                root,
                "invalid LIR global function",
            )?;
        }
    }
    let mut order = BTreeSet::new();
    for id in &p.init_order {
        check(
            (id.0 as usize) < p.globals.len() && order.insert(id),
            root,
            "invalid LIR initialization order",
        )?;
    }
    check(
        order.len() == p.globals.len(),
        root,
        "incomplete LIR initialization order",
    )?;
    for f in &p.functions {
        let span = *p
            .spans
            .get(f.span.0 as usize)
            .ok_or_else(|| Diagnostic::new(root, "invalid LIR SpanId"))?;
        let mut checker = Checker {
            p,
            span,
            bound: BTreeSet::new(),
        };
        checker.ty(f.result_ty)?;
        let mut scope = Scope::new();
        for (i, param) in f.params.iter().enumerate() {
            check(
                param.is_env == matches!(param.ty, LirType::Env(_)) && (!param.is_env || i == 0),
                span,
                "invalid LIR environment parameter",
            )?;
            checker.bind(&mut scope, param.var, param.ty)?;
        }
        checker.expr(&mut scope, &f.body, true)?;
    }
    Ok(())
}

fn function(p: &LirProgram, id: LirFnId, span: Span) -> Result<&LirFn> {
    p.functions
        .get(id.0 as usize)
        .ok_or_else(|| Diagnostic::new(span, "invalid LIR function ID"))
}

type Scope = BTreeMap<LirVar, LirType>;

fn lookup(scope: &Scope, var: LirVar, span: Span) -> Result<LirType> {
    scope
        .get(&var)
        .copied()
        .ok_or_else(|| Diagnostic::new(span, format!("out-of-scope LirVar {}", var.0)))
}

fn operands(scope: &Scope, vars: &[LirVar], span: Span) -> Result<()> {
    for &var in vars {
        lookup(scope, var, span)?;
    }
    Ok(())
}

struct Checker<'a> {
    p: &'a LirProgram,
    span: Span,
    // Shared across all arms, unlike lexical scope.
    bound: BTreeSet<LirVar>,
}

impl Checker<'_> {
    fn site(&self, id: SpanId) -> Result<Span> {
        self.p
            .spans
            .get(id.0 as usize)
            .copied()
            .ok_or_else(|| Diagnostic::new(self.span, "invalid LIR SpanId"))
    }

    fn ty(&self, ty: LirType) -> Result<()> {
        match ty {
            LirType::Adt(id) => check(
                self.p.types.contains_key(&id),
                self.span,
                "invalid LIR type ID",
            ),
            LirType::Env(0) => Err(Diagnostic::new(self.span, "empty LIR environment")),
            _ => Ok(()),
        }
    }

    fn bind(&mut self, scope: &mut Scope, var: LirVar, ty: LirType) -> Result<()> {
        self.ty(ty)?;
        check(self.bound.insert(var), self.span, "duplicate LirVar binder")?;
        scope.insert(var, ty);
        Ok(())
    }

    fn ctor(&self, id: CtorId, arity: usize) -> Result<()> {
        let layout = self
            .p
            .types
            .get(&id.ty)
            .and_then(|t| t.ctors.get(&id.tag))
            .ok_or_else(|| Diagnostic::new(self.span, "invalid LIR constructor ID"))?;
        check(
            layout.arity == arity,
            self.span,
            "LIR constructor field count mismatch",
        )
    }

    fn direct(
        &self,
        scope: &Scope,
        func: LirFnId,
        args: &[LirVar],
        pap: Option<u16>,
        span: Span,
    ) -> Result<()> {
        let params = &function(self.p, func, span)?.params;
        if let Some(total) = pap {
            check(
                usize::from(total) == params.len() && args.len() < params.len(),
                span,
                "MakePap arity mismatch",
            )?;
        } else {
            check(
                args.len() == params.len(),
                span,
                "CallDirect arity mismatch",
            )?;
        }
        if let Some(param) = params.first().filter(|p| p.is_env) {
            check(
                !args.is_empty() && lookup(scope, args[0], span)? == param.ty,
                span,
                "LIR environment argument mismatch",
            )?;
        }
        operands(scope, args, span)
    }

    fn apply(&self, scope: &Scope, func: LirVar, args: &[LirVar], site: SpanId) -> Result<()> {
        let span = self.site(site)?;
        lookup(scope, func, span)?;
        check(!args.is_empty(), span, "empty LIR application")?;
        operands(scope, args, span)
    }

    fn op(&self, scope: &Scope, ty: LirType, op: &LirOp) -> Result<()> {
        let span = self.span;
        check(
            matches!(ty, LirType::Env(_)) == matches!(op, LirOp::MakeSharedEnv { .. }),
            span,
            "invalid LIR environment binding",
        )?;
        match op {
            LirOp::Lit(_) => Ok(()),
            LirOp::Alias(var) => lookup(scope, *var, span).map(|_| ()),
            LirOp::LoadGlobal { global, span } => check(
                (global.0 as usize) < self.p.globals.len(),
                self.site(*span)?,
                "invalid LIR global ID",
            ),
            LirOp::MakeAdt { ctor, fields } => {
                self.ctor(*ctor, fields.len())?;
                operands(scope, fields, span)
            }
            LirOp::MakeVec { elems } => operands(scope, elems, span),
            LirOp::MakeSharedEnv { captures } => {
                check(
                    ty == LirType::Env(captures.len() as u32),
                    span,
                    "LIR capture count mismatch",
                )?;
                operands(scope, captures, span)
            }
            LirOp::ProjectEnv { env, index } => check(
                matches!(lookup(scope, *env, span)?, LirType::Env(n) if *index < n),
                span,
                "invalid ProjectEnv index",
            ),
            LirOp::MakePap {
                func,
                total_arity,
                captured_args,
            } => self.direct(scope, *func, captured_args, Some(*total_arity), span),
            LirOp::CallDirect { func, args, span } => {
                self.direct(scope, *func, args, None, self.site(*span)?)
            }
            LirOp::Apply { func, args, span } => self.apply(scope, *func, args, *span),
            LirOp::Prim { op, args, span } => {
                let site = self.site(*span)?;
                check(
                    args.len() == op.arity(),
                    site,
                    "LIR primitive arity mismatch",
                )?;
                operands(scope, args, site)
            }
        }
    }

    fn expr(&mut self, scope: &mut Scope, mut expr: &LirExpr, tail: bool) -> Result<()> {
        let span = self.span;
        loop {
            match expr {
                LirExpr::Let { var, ty, op, body } => {
                    // Check before binding: no forward references or cyclic environments.
                    self.op(scope, *ty, op)?;
                    self.bind(scope, *var, *ty)?;
                    expr = body;
                }
                LirExpr::Join {
                    var,
                    ty,
                    value,
                    body,
                } => {
                    check(
                        matches!(value.as_ref(), LirExpr::If { result_ty, .. } | LirExpr::Case { result_ty, .. } if result_ty == ty)
                            && !matches!(ty, LirType::Env(_)),
                        span,
                        "invalid LIR branch join",
                    )?;
                    self.expr(&mut scope.clone(), value, false)?;
                    self.bind(scope, *var, *ty)?;
                    expr = body;
                }
                LirExpr::If {
                    cond,
                    then_br,
                    else_br,
                    result_ty,
                } => {
                    self.ty(*result_ty)?;
                    lookup(scope, *cond, span)?;
                    self.expr(&mut scope.clone(), then_br, tail)?;
                    expr = else_br;
                }
                LirExpr::Case {
                    scrutinee,
                    scrutinee_ty,
                    arms,
                    default,
                    result_ty,
                } => {
                    self.ty(*result_ty)?;
                    self.ty(*scrutinee_ty)?;
                    lookup(scope, *scrutinee, span)?;
                    let mut ctors = BTreeSet::new();
                    let mut lits = BTreeSet::new();
                    for arm in arms {
                        let mut inner = scope.clone();
                        let body = match arm {
                            LirCaseArm::Ctor {
                                ctor,
                                binders,
                                body,
                            } => {
                                self.ctor(*ctor, binders.len())?;
                                check(
                                    *scrutinee_ty == LirType::Adt(ctor.ty) && ctors.insert(*ctor),
                                    span,
                                    "wrong or duplicate LIR constructor arm",
                                )?;
                                for &(var, ty) in binders {
                                    check(
                                        !matches!(ty, LirType::Env(_)),
                                        span,
                                        "invalid LIR environment field",
                                    )?;
                                    self.bind(&mut inner, var, ty)?;
                                }
                                body
                            }
                            LirCaseArm::Lit { lit, body } => {
                                check(
                                    *scrutinee_ty == LirType::from(&lit.ty()) && lits.insert(lit),
                                    span,
                                    "wrong or duplicate LIR literal arm",
                                )?;
                                body
                            }
                        };
                        self.expr(&mut inner, body, tail)?;
                    }
                    if let Some(body) = default {
                        expr = body;
                    } else {
                        let exhaustive = match scrutinee_ty {
                            LirType::Adt(id) => ctors.len() == self.p.types[id].ctors.len(),
                            LirType::Bool => lits.len() == 2,
                            LirType::Unit => lits.len() == 1,
                            _ => false,
                        };
                        return check(exhaustive, span, "non-exhaustive LIR case");
                    }
                }
                LirExpr::Return(var) => return lookup(scope, *var, span).map(|_| ()),
                LirExpr::TailCallDirect { func, args, span } => {
                    let site = self.site(*span)?;
                    check(tail, site, "tail call in LIR join value")?;
                    return self.direct(scope, *func, args, None, site);
                }
                LirExpr::TailApply { func, args, span } => {
                    check(tail, self.site(*span)?, "tail call in LIR join value")?;
                    return self.apply(scope, *func, args, *span);
                }
            }
        }
    }
}
