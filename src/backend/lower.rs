//! Verified Core to closure-converted ANF.
use super::lir::*;
use crate::{
    core::{
        ir::*,
        verify::{substitute, verify},
    },
    diag::Result,
    span::Span,
    vm::prims::{self, PrimId},
};
use std::collections::{BTreeMap, BTreeSet};

pub fn lower_program(program: &CoreProgram) -> Result<LirProgram> {
    verify(program)?;
    let mut lower = Lower::default();
    for decl in &program.types {
        let mut ctors = BTreeMap::new();
        for ctor in &decl.ctors {
            lower.ctors.insert(ctor.id, (decl, ctor));
            ctors.insert(
                ctor.id.tag,
                CtorLayout {
                    id: ctor.id,
                    arity: ctor.fields.len(),
                    nullary: ctor.fields.is_empty(),
                },
            );
        }
        lower
            .out
            .types
            .insert(decl.id, TypeLayout { id: decl.id, ctors });
    }
    // Reserve every entry before lowering any body (including recursive SCCs).
    for (i, def) in program.defs.iter().enumerate() {
        let init_fn = lower.reserve();
        let direct_fn = matches!(def.body, CoreExpr::Lam { .. }).then(|| lower.reserve());
        lower.globals.insert(&def.id, (LirGlobalId(i as u32), def));
        lower.out.globals.push(LirGlobal {
            id: def.id.clone(),
            is_function: direct_fn.is_some(),
            init_fn,
            direct_fn,
        });
    }
    let mut seen = BTreeSet::new();
    for (i, def) in program.defs.iter().enumerate() {
        lower.visit(def, &mut seen);
        lower.free.clear();
        lower.free_vars(&def.body);
        let global = &lower.out.globals[i];
        let init = global.init_fn;
        let mut builder = Builder::default();
        let body = if let Some(func) = global.direct_fn {
            lower.lambda(func, &def.body, &[], &BTreeMap::new());
            let direct = Direct::new(func, &def.body, None);
            let var = builder.emit(LirType::Fun, direct.pap(vec![]));
            builder.finish(LirExpr::Return(var), true)
        } else {
            lower.finish_block(&mut builder, &def.body, true).0
        };
        let span = lower.span(def.span);
        lower.functions[init.0 as usize] = Some(LirFn {
            params: vec![],
            result_ty: (&def.scheme.body).into(),
            body,
            span,
            use_call_span: false,
        });
    }
    lower.out.functions = lower
        .functions
        .into_iter()
        .map(|f| f.expect("reserved function"))
        .collect();
    Ok(lower.out)
}

#[derive(Default)]
struct Lower<'a> {
    out: LirProgram,
    functions: Vec<Option<LirFn>>,
    spans: BTreeMap<Span, SpanId>,
    globals: BTreeMap<&'a DefId, (LirGlobalId, &'a CoreDef)>,
    ctors: BTreeMap<CtorId, (&'a CoreTypeDecl, &'a CoreCtorDecl)>,
    // Core node identity is only a lookup key; never iterate in address order.
    free: BTreeMap<*const CoreExpr, BTreeSet<LocalId>>,
}

#[derive(Clone, Copy)]
struct Direct {
    func: LirFnId,
    arity: usize,
    env: Option<LirVar>,
}

impl Direct {
    fn new(func: LirFnId, mut e: &CoreExpr, env: Option<LirVar>) -> Self {
        let mut arity = 0;
        while let CoreExpr::Lam { body, .. } = e {
            arity += 1;
            e = body;
        }
        Self { func, arity, env }
    }

    fn pap(self, args: Vec<LirVar>) -> LirOp {
        LirOp::MakePap {
            func: self.func,
            total_arity: (self.arity + usize::from(self.env.is_some())) as u16,
            captured_args: self.env.into_iter().chain(args).collect(),
        }
    }
}

#[derive(Clone, Copy)]
enum Local {
    Var(LirVar),
    Direct(Direct),
}

enum Binding {
    Op(LirOp),
    Join(Box<LirExpr>),
}

#[derive(Default)]
struct Builder {
    next: u32,
    locals: BTreeMap<LocalId, (Local, TypeScheme)>,
    pending: Vec<(LirVar, LirType, Binding)>,
    params: Vec<LirParam>,
}

impl Builder {
    fn fresh(&mut self) -> LirVar {
        let var = LirVar(self.next);
        self.next += 1;
        var
    }

    fn param(&mut self, ty: LirType) -> LirVar {
        let var = self.fresh();
        self.params.push(LirParam {
            var,
            ty,
            is_env: matches!(ty, LirType::Env(_)),
        });
        var
    }

    fn emit(&mut self, ty: LirType, op: LirOp) -> LirVar {
        let var = self.fresh();
        self.pending.push((var, ty, Binding::Op(op)));
        var
    }

    fn finish(&mut self, mut end: LirExpr, tail: bool) -> LirExpr {
        for (var, ty, binding) in self.pending.drain(..).rev() {
            let returned = tail && matches!(end, LirExpr::Return(v) if v == var);
            end = match binding {
                Binding::Op(LirOp::CallDirect { func, args, span }) if returned => {
                    LirExpr::TailCallDirect { func, args, span }
                }
                Binding::Op(LirOp::Apply { func, args, span }) if returned => {
                    LirExpr::TailApply { func, args, span }
                }
                Binding::Op(op) => LirExpr::Let {
                    var,
                    ty,
                    op,
                    body: Box::new(end),
                },
                Binding::Join(value) => LirExpr::Join {
                    var,
                    ty,
                    value,
                    body: Box::new(end),
                },
            };
        }
        end
    }
}

fn instantiate(scheme: &TypeScheme, args: &[CoreType]) -> CoreType {
    let subst = scheme
        .vars
        .iter()
        .copied()
        .zip(args.iter().cloned())
        .collect();
    substitute(&scheme.body, &subst)
}

fn arrow(ty: CoreType) -> (CoreType, CoreType) {
    let CoreType::Fun(input, output) = ty else {
        unreachable!("verified application")
    };
    (*input, *output)
}

#[derive(Clone, Copy)]
enum Target {
    Direct(Direct),
    Prim(PrimId),
    Ctor(CtorId, usize),
}

impl Target {
    fn arity(self) -> usize {
        match self {
            Self::Direct(d) => d.arity,
            Self::Prim(op) => op.arity(),
            Self::Ctor(_, arity) => arity,
        }
    }

    fn call(self, args: Vec<LirVar>, span: SpanId) -> LirOp {
        match self {
            Self::Direct(d) => LirOp::CallDirect {
                func: d.func,
                args: d.env.into_iter().chain(args).collect(),
                span,
            },
            Self::Prim(op) => LirOp::Prim { op, args, span },
            Self::Ctor(ctor, _) => LirOp::MakeAdt { ctor, fields: args },
        }
    }
}

impl<'a> Lower<'a> {
    fn reserve(&mut self) -> LirFnId {
        let id = LirFnId(self.functions.len() as u32);
        self.functions.push(None);
        id
    }

    fn span(&mut self, span: Span) -> SpanId {
        *self.spans.entry(span).or_insert_with(|| {
            let id = SpanId(self.out.spans.len() as u32);
            self.out.spans.push(span);
            id
        })
    }

    fn visit(&mut self, def: &'a CoreDef, seen: &mut BTreeSet<LirGlobalId>) {
        let global = self.globals[&def.id].0;
        if !seen.insert(global) {
            return;
        }
        for dep in &def.deps {
            if let DepRef::Def { id, .. } = dep {
                self.visit(self.globals[id].1, seen);
            }
        }
        self.out.init_order.push(global);
    }

    // Compute once bottom-up. Remove binders only from their lexical subtree:
    // siblings (even a let RHS and its body) can reuse a LocalId.
    fn free_vars(&mut self, e: &CoreExpr) -> BTreeSet<LocalId> {
        use CoreExpr::*;
        let mut free = BTreeSet::new();
        match e {
            Local { id, .. } => {
                free.insert(*id);
            }
            Lam { param, body, .. } => {
                free = self.free_vars(body);
                free.remove(param);
                self.free.insert(e, free.clone());
            }
            App { func, arg, .. } => {
                free = self.free_vars(func);
                free.extend(self.free_vars(arg));
            }
            Let { id, rhs, body, .. } => {
                free = self.free_vars(body);
                free.remove(id);
                free.extend(self.free_vars(rhs));
            }
            LetRec { bindings, body, .. } => {
                free = self.free_vars(body);
                for b in bindings {
                    free.extend(self.free_vars(&b.rhs));
                }
                for b in bindings {
                    free.remove(&b.id);
                }
            }
            If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                free = self.free_vars(cond);
                free.extend(self.free_vars(then_br));
                free.extend(self.free_vars(else_br));
            }
            Case {
                scrutinee,
                arms,
                default,
                ..
            } => {
                free = self.free_vars(scrutinee);
                for arm in arms {
                    match arm {
                        CoreCaseArm::Ctor { binders, body, .. } => {
                            let mut inner = self.free_vars(body);
                            for (id, _) in binders {
                                inner.remove(id);
                            }
                            free.extend(inner);
                        }
                        CoreCaseArm::Lit { body, .. } => free.extend(self.free_vars(body)),
                    }
                }
                if let Some(body) = default {
                    free.extend(self.free_vars(body));
                }
            }
            VecLit { elems, .. } => {
                for elem in elems {
                    free.extend(self.free_vars(elem));
                }
            }
            Lit { .. } | Global { .. } | Ctor { .. } | Prim { .. } => {}
        }
        free
    }

    fn capture(
        &self,
        b: &mut Builder,
        free: BTreeSet<LocalId>,
    ) -> (Option<LirVar>, Vec<(LocalId, TypeScheme)>) {
        let mut captures = vec![];
        let mut slots = vec![];
        for id in free {
            let (local, scheme) = b.locals[&id].clone();
            slots.push((id, scheme));
            captures.push(match local {
                Local::Var(var) => var,
                Local::Direct(d) => b.emit(LirType::Fun, d.pap(vec![])),
            });
        }
        let env = (!captures.is_empty()).then(|| {
            b.emit(
                LirType::Env(captures.len() as u32),
                LirOp::MakeSharedEnv { captures },
            )
        });
        (env, slots)
    }

    fn lambda(
        &mut self,
        func: LirFnId,
        mut e: &CoreExpr,
        slots: &[(LocalId, TypeScheme)],
        siblings: &BTreeMap<LocalId, (&CoreRecBinding, LirFnId)>,
    ) -> CoreType {
        let CoreExpr::Lam { span, .. } = e else {
            unreachable!()
        };
        let span = self.span(*span);
        let mut b = Builder::default();
        let env = (!slots.is_empty()).then(|| b.param(LirType::Env(slots.len() as u32)));
        for (i, (id, scheme)) in slots.iter().enumerate() {
            let var = b.emit(
                (&scheme.body).into(),
                LirOp::ProjectEnv {
                    env: env.unwrap(),
                    index: i as u32,
                },
            );
            b.locals.insert(*id, (Local::Var(var), scheme.clone()));
        }
        // Install only referenced siblings. A large sparse group should not
        // clone every sibling's type into every lifted function.
        for id in &self.free[&std::ptr::from_ref(e)] {
            let Some((binding, target)) = siblings.get(id) else {
                continue;
            };
            let direct = Direct::new(*target, &binding.rhs, env);
            b.locals.insert(
                binding.id,
                (Local::Direct(direct), TypeScheme::mono(binding.ty.clone())),
            );
        }
        let mut inputs = vec![];
        while let CoreExpr::Lam {
            param,
            param_ty,
            body,
            ..
        } = e
        {
            let var = b.param(param_ty.into());
            b.locals.insert(
                *param,
                (Local::Var(var), TypeScheme::mono(param_ty.clone())),
            );
            inputs.push(param_ty);
            e = body;
        }
        let (body, mut result) = self.finish_block(&mut b, e, true);
        self.functions[func.0 as usize] = Some(LirFn {
            params: b.params,
            result_ty: (&result).into(),
            body,
            span,
            use_call_span: false,
        });
        for input in inputs.into_iter().rev() {
            result = CoreType::fun(input.clone(), result);
        }
        result
    }

    fn group(&mut self, b: &mut Builder, bindings: &[CoreRecBinding], ty_params: &[TyVarId]) {
        let mut free = BTreeSet::new();
        let mut siblings = BTreeMap::new();
        for binding in bindings {
            free.extend(&self.free[&std::ptr::from_ref(&binding.rhs)]);
            siblings.insert(binding.id, (binding, self.reserve()));
        }
        for binding in bindings {
            free.remove(&binding.id);
        }
        let (env, slots) = self.capture(b, free);
        for binding in bindings {
            let func = siblings[&binding.id].1;
            self.lambda(func, &binding.rhs, &slots, &siblings);
            let direct = Direct::new(func, &binding.rhs, env);
            let scheme = TypeScheme {
                vars: ty_params.to_vec(),
                body: binding.ty.clone(),
            };
            b.locals.insert(binding.id, (Local::Direct(direct), scheme));
        }
    }

    fn finish_block(&mut self, b: &mut Builder, e: &CoreExpr, tail: bool) -> (LirExpr, CoreType) {
        let (end, ty) = self.expr(b, e, tail);
        (b.finish(end, tail), ty)
    }

    fn branch(&mut self, b: &mut Builder, e: &CoreExpr, tail: bool) -> (LirExpr, CoreType) {
        let outer = std::mem::take(&mut b.pending);
        let result = self.finish_block(b, e, tail);
        b.pending = outer;
        result
    }

    fn value(&mut self, b: &mut Builder, e: &CoreExpr) -> (LirVar, CoreType) {
        let (end, ty) = self.expr(b, e, false);
        let var = match end {
            LirExpr::Return(var) => var,
            branch => {
                let var = b.fresh();
                b.pending
                    .push((var, (&ty).into(), Binding::Join(Box::new(branch))));
                var
            }
        };
        (var, ty)
    }

    fn expr(&mut self, b: &mut Builder, e: &CoreExpr, tail: bool) -> (LirExpr, CoreType) {
        use CoreExpr::{App, Case, Ctor, Global, If, Lam, Let, LetRec, Lit, Prim, VecLit};
        let (var, ty) = match e {
            Lit { val, .. } => (
                b.emit((&val.ty()).into(), LirOp::Lit(val.clone())),
                val.ty(),
            ),
            VecLit { elem_ty, elems, .. } => {
                let elems = elems.iter().map(|x| self.value(b, x).0).collect();
                (
                    b.emit(LirType::Vec, LirOp::MakeVec { elems }),
                    CoreType::vec(elem_ty.clone()),
                )
            }
            Let {
                id,
                ty_params,
                val_ty,
                rhs,
                body,
                ..
            } => {
                let (rhs, _) = self.value(b, rhs);
                let var = b.emit(val_ty.into(), LirOp::Alias(rhs));
                let scheme = TypeScheme {
                    vars: ty_params.clone(),
                    body: val_ty.clone(),
                };
                b.locals.insert(*id, (Local::Var(var), scheme));
                let result = self.expr(b, body, tail);
                b.locals.remove(id);
                return result;
            }
            LetRec {
                bindings,
                ty_params,
                body,
                ..
            } => {
                self.group(b, bindings, ty_params);
                let result = self.expr(b, body, tail);
                for binding in bindings {
                    b.locals.remove(&binding.id);
                }
                return result;
            }
            If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                let cond = self.value(b, cond).0;
                let (then_br, ty) = self.branch(b, then_br, tail);
                let else_br = self.branch(b, else_br, tail).0;
                return (
                    LirExpr::If {
                        cond,
                        then_br: Box::new(then_br),
                        else_br: Box::new(else_br),
                        result_ty: (&ty).into(),
                    },
                    ty,
                );
            }
            Case {
                scrutinee,
                scrutinee_ty,
                result_ty,
                arms,
                default,
                ..
            } => {
                let scrutinee = self.value(b, scrutinee).0;
                let arms = arms.iter().map(|arm| self.arm(b, arm, tail)).collect();
                let default = default
                    .as_deref()
                    .map(|e| Box::new(self.branch(b, e, tail).0));
                return (
                    LirExpr::Case {
                        scrutinee,
                        scrutinee_ty: scrutinee_ty.into(),
                        arms,
                        default,
                        result_ty: result_ty.into(),
                    },
                    result_ty.clone(),
                );
            }
            App { .. }
            | Prim { .. }
            | Ctor { .. }
            | CoreExpr::Local { .. }
            | Global { .. }
            | Lam { .. } => self.application(b, e),
        };
        (LirExpr::Return(var), ty)
    }

    fn arm(&mut self, b: &mut Builder, arm: &CoreCaseArm, tail: bool) -> LirCaseArm {
        match arm {
            CoreCaseArm::Lit { lit, body } => LirCaseArm::Lit {
                lit: lit.clone(),
                body: self.branch(b, body, tail).0,
            },
            CoreCaseArm::Ctor {
                ctor,
                binders,
                body,
            } => {
                let fields = binders
                    .iter()
                    .map(|(id, ty)| {
                        let var = b.fresh();
                        b.locals
                            .insert(*id, (Local::Var(var), TypeScheme::mono(ty.clone())));
                        (var, ty.into())
                    })
                    .collect();
                let body = self.branch(b, body, tail).0;
                for (id, _) in binders {
                    b.locals.remove(id);
                }
                LirCaseArm::Ctor {
                    ctor: *ctor,
                    binders: fields,
                    body,
                }
            }
        }
    }

    fn wrapper(&mut self, target: Target, mut ty: CoreType, span: SpanId) -> Direct {
        let func = self.reserve();
        let mut b = Builder::default();
        let mut args = vec![];
        for _ in 0..target.arity() {
            let (input, output) = arrow(ty);
            args.push(b.param((&input).into()));
            ty = output;
        }
        let result_ty = (&ty).into();
        let var = b.emit(result_ty, target.call(args, span));
        let body = b.finish(LirExpr::Return(var), true);
        self.functions[func.0 as usize] = Some(LirFn {
            params: b.params,
            result_ty,
            body,
            span,
            use_call_span: matches!(target, Target::Prim(_)),
        });
        Direct {
            func,
            arity: target.arity(),
            env: None,
        }
    }

    fn application(&mut self, b: &mut Builder, mut head: &CoreExpr) -> (LirVar, CoreType) {
        let mut args = vec![];
        while let CoreExpr::App { func, arg, span } = head {
            args.push((arg.as_ref(), *span));
            head = func;
        }
        args.reverse();
        let (target, mut ty, origin) = match head {
            CoreExpr::Global { id, ty_args, span } => {
                let (global, def) = self.globals[id];
                let ty = instantiate(&def.scheme, ty_args);
                let Some(func) = self.out.globals[global.0 as usize].direct_fn else {
                    let span = self.span(*span);
                    let var = b.emit((&ty).into(), LirOp::LoadGlobal { global, span });
                    return self.apply(b, var, ty, &args);
                };
                (
                    Target::Direct(Direct::new(func, &def.body, None)),
                    ty,
                    *span,
                )
            }
            CoreExpr::Local { id, ty_args, span } => {
                let (local, scheme) = &b.locals[id];
                let ty = instantiate(scheme, ty_args);
                match *local {
                    Local::Var(var) => return self.apply(b, var, ty, &args),
                    Local::Direct(d) => (Target::Direct(d), ty, *span),
                }
            }
            CoreExpr::Lam { span, .. } => {
                let (env, slots) = self.capture(b, self.free[&std::ptr::from_ref(head)].clone());
                let func = self.reserve();
                let ty = self.lambda(func, head, &slots, &BTreeMap::new());
                (Target::Direct(Direct::new(func, head, env)), ty, *span)
            }
            CoreExpr::Prim { op, ty_args, span } => {
                let ty = instantiate(&prims::signature(op).unwrap(), ty_args);
                (Target::Prim(PrimId::from_op(op).unwrap()), ty, *span)
            }
            CoreExpr::Ctor { id, ty_args, span } => {
                let (decl, ctor) = self.ctors[id];
                let subst = decl
                    .params
                    .iter()
                    .copied()
                    .zip(ty_args.iter().cloned())
                    .collect();
                let mut ty = CoreType::Adt(id.ty, ty_args.clone());
                for field in ctor.fields.iter().rev() {
                    ty = CoreType::fun(substitute(field, &subst), ty);
                }
                (Target::Ctor(*id, ctor.fields.len()), ty, *span)
            }
            _ => {
                let (var, ty) = self.value(b, head);
                return self.apply(b, var, ty, &args);
            }
        };
        let (prefix, rest) = args.split_at(args.len().min(target.arity()));
        let span = self.span(prefix.last().map_or(origin, |(_, span)| *span));
        let partial = (prefix.len() < target.arity()).then(|| match target {
            Target::Direct(d) => d,
            _ => self.wrapper(target, ty.clone(), span),
        });
        let mut inputs = vec![];
        for (arg, _) in prefix {
            inputs.push(self.value(b, arg).0);
            ty = arrow(ty).1;
        }
        let op = match partial {
            Some(d) => d.pap(inputs),
            None => target.call(inputs, span),
        };
        let var = b.emit((&ty).into(), op);
        self.apply(b, var, ty, rest)
    }

    // An unknown function can perform effects at *each* curried stage.
    // Finish the preceding call before even evaluating the next argument.
    fn apply(
        &mut self,
        b: &mut Builder,
        mut func: LirVar,
        mut ty: CoreType,
        args: &[(&CoreExpr, Span)],
    ) -> (LirVar, CoreType) {
        for (arg, span) in args {
            let arg = self.value(b, arg).0;
            ty = arrow(ty).1;
            func = b.emit(
                (&ty).into(),
                LirOp::Apply {
                    func,
                    args: vec![arg],
                    span: self.span(*span),
                },
            );
        }
        (func, ty)
    }
}
