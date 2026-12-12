//! Independent syntax-directed checking of explicit Core. No inference machinery is used here.
use crate::{
    core::ir::*,
    diag::{Diagnostic, Result},
    span::Span,
    vm::prims,
};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
};

type Locals = BTreeMap<LocalId, TypeScheme>;
type Vars = BTreeSet<TyVarId>;
fn error<T>(span: Span, message: impl Into<String>) -> Result<T> {
    Err(Diagnostic::new(span, message))
}
fn equal(actual: &CoreType, expected: &CoreType, span: Span) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        error(
            span,
            format!("Core type mismatch: expected {expected:?}, got {actual:?}"),
        )
    }
}
/// Capture-free substitution: Core types contain no binders.
pub fn substitute(ty: &CoreType, subst: &BTreeMap<TyVarId, CoreType>) -> CoreType {
    use CoreType::*;
    match ty {
        Var(v) => subst.get(v).cloned().unwrap_or_else(|| ty.clone()),
        Prim(_) => ty.clone(),
        Vec(t) => Vec(Box::new(substitute(t, subst))),
        Fiber(t) => Fiber(Box::new(substitute(t, subst))),
        Chan(t) => Chan(Box::new(substitute(t, subst))),
        IntMap(t) => IntMap(Box::new(substitute(t, subst))),
        StrMap(t) => StrMap(Box::new(substitute(t, subst))),
        Fun(a, b) => CoreType::fun(substitute(a, subst), substitute(b, subst)),
        Adt(id, ts) => Adt(*id, ts.iter().map(|t| substitute(t, subst)).collect()),
    }
}
/// Walk before any recursive comparison, clone, or substitution of untrusted IR.
fn check_type_depth(ty: &CoreType, span: Span) -> Result<()> {
    check_substitution_depth(ty, &BTreeMap::new(), span)
}
fn check_substitution_depth(
    ty: &CoreType,
    subst: &BTreeMap<TyVarId, CoreType>,
    span: Span,
) -> Result<()> {
    check_substitution_depth_at(ty, subst, span, 1)
}
fn check_substitution_depth_at(
    ty: &CoreType,
    subst: &BTreeMap<TyVarId, CoreType>,
    span: Span,
    depth: usize,
) -> Result<()> {
    let mut pending = vec![(ty, depth, true)];
    while let Some((ty, depth, replace)) = pending.pop() {
        if depth > MAX_CORE_DEPTH {
            return error(span, "Core nesting depth limit exceeded");
        }
        match ty {
            CoreType::Var(v) if replace => {
                if let Some(replacement) = subst.get(v) {
                    pending.push((replacement, depth, false));
                }
            }
            CoreType::Vec(t)
            | CoreType::IntMap(t)
            | CoreType::Fiber(t)
            | CoreType::Chan(t)
            | CoreType::StrMap(t) => {
                pending.push((t, depth + 1, replace));
            }
            CoreType::Fun(a, b) => {
                pending.push((a, depth + 1, replace));
                pending.push((b, depth + 1, replace));
            }
            CoreType::Adt(_, args) => {
                pending.extend(args.iter().map(|t| (t, depth + 1, replace)));
            }
            _ => {}
        }
    }
    Ok(())
}
fn check_def_depth(def: &CoreDef) -> Result<()> {
    check_type_depth(&def.scheme.body, def.span)?;
    for dep in &def.deps {
        if let DepRef::Def {
            expected_scheme, ..
        } = dep
        {
            check_type_depth(&expected_scheme.body, def.span)?;
        }
    }
    let mut pending = vec![(&def.body, 1)];
    while let Some((expr, depth)) = pending.pop() {
        use CoreExpr::*;
        let span = match expr {
            Lit { span, .. }
            | Local { span, .. }
            | Global { span, .. }
            | Ctor { span, .. }
            | Prim { span, .. }
            | Lam { span, .. }
            | App { span, .. }
            | Let { span, .. }
            | LetRec { span, .. }
            | If { span, .. }
            | VecLit { span, .. }
            | Case { span, .. } => *span,
        };
        if depth > MAX_CORE_DEPTH {
            return error(span, "Core nesting depth limit exceeded");
        }
        match expr {
            Lit { .. } => {}
            Local { ty_args, .. }
            | Global { ty_args, .. }
            | Ctor { ty_args, .. }
            | Prim { ty_args, .. } => {
                for ty in ty_args {
                    check_type_depth(ty, span)?;
                }
            }
            Lam { param_ty, body, .. } => {
                check_type_depth(param_ty, span)?;
                pending.push((body, depth + 1));
            }
            App { func, arg, .. } => {
                pending.push((func, depth + 1));
                pending.push((arg, depth + 1));
            }
            Let {
                val_ty, rhs, body, ..
            } => {
                check_type_depth(val_ty, span)?;
                pending.push((rhs, depth + 1));
                pending.push((body, depth + 1));
            }
            LetRec { bindings, body, .. } => {
                for binding in bindings {
                    check_type_depth(&binding.ty, span)?;
                    pending.push((&binding.rhs, depth + 1));
                }
                pending.push((body, depth + 1));
            }
            If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                pending.push((cond, depth + 1));
                pending.push((then_br, depth + 1));
                pending.push((else_br, depth + 1));
            }
            VecLit { elem_ty, elems, .. } => {
                check_type_depth(elem_ty, span)?;
                pending.extend(elems.iter().map(|e| (e, depth + 1)));
            }
            Case {
                scrutinee,
                scrutinee_ty,
                result_ty,
                arms,
                default,
                ..
            } => {
                check_type_depth(scrutinee_ty, span)?;
                check_type_depth(result_ty, span)?;
                pending.push((scrutinee, depth + 1));
                for arm in arms {
                    let body = match arm {
                        CoreCaseArm::Ctor { binders, body, .. } => {
                            for (_, ty) in binders {
                                check_type_depth(ty, span)?;
                            }
                            body
                        }
                        CoreCaseArm::Lit { body, .. } => body,
                    };
                    pending.push((body, depth + 1));
                }
                if let Some(body) = default {
                    pending.push((body, depth + 1));
                }
            }
        }
    }
    Ok(())
}
fn check_program_depth(program: &CoreProgram) -> Result<()> {
    for decl in &program.types {
        for ctor in &decl.ctors {
            for field in &ctor.fields {
                check_type_depth(field, decl.span)?;
            }
        }
    }
    for def in &program.defs {
        check_def_depth(def)?;
    }
    Ok(())
}

/// Iterative Kosaraju: a long dependency chain must not consume the host stack.
fn check_top_level_cycles(program: &CoreProgram) -> Result<()> {
    let indices: BTreeMap<_, _> = program
        .defs
        .iter()
        .enumerate()
        .map(|(i, def)| (&def.id, i))
        .collect();
    let mut edges = vec![Vec::new(); program.defs.len()];
    let mut reverse = edges.clone();
    for (i, def) in program.defs.iter().enumerate() {
        for dep in &def.deps {
            if let DepRef::Def { id, .. } = dep {
                let target = indices[id]; // All dependencies were validated first.
                edges[i].push(target);
                reverse[target].push(i);
            }
        }
    }
    let mut seen = vec![false; edges.len()];
    let mut order = Vec::new();
    for start in 0..edges.len() {
        let mut pending = vec![(start, false)];
        while let Some((node, finished)) = pending.pop() {
            if finished {
                order.push(node);
            } else if !seen[node] {
                seen[node] = true;
                pending.push((node, true));
                pending.extend(edges[node].iter().map(|&next| (next, false)));
            }
        }
    }
    seen.fill(false);
    for start in order.into_iter().rev() {
        if seen[start] {
            continue;
        }
        let mut pending = vec![start];
        let mut component = Vec::new();
        while let Some(node) = pending.pop() {
            if !seen[node] {
                seen[node] = true;
                component.push(node);
                pending.extend(&reverse[node]);
            }
        }
        if component.len() > 1 || edges[start].contains(&start) {
            for node in component {
                let def = &program.defs[node];
                if !matches!(def.body, CoreExpr::Lam { .. }) {
                    return error(
                        def.span,
                        "Core recursive cycle requires a syntactic Lam body",
                    );
                }
            }
        }
    }
    Ok(())
}

struct Checker<'a> {
    types: BTreeMap<TypeId, &'a CoreTypeDecl>,
    defs: BTreeMap<DefId, &'a CoreDef>,
    type_deps: BTreeSet<TypeId>,
    def_deps: BTreeSet<DefId>,
    check_deps: bool,
    used_types: RefCell<BTreeSet<TypeId>>,
    used_defs: RefCell<BTreeSet<DefId>>,
}
impl Checker<'_> {
    fn ty(&self, ty: &CoreType, vars: &Vars, span: Span) -> Result<()> {
        use CoreType::*;
        match ty {
            Var(v) if !vars.contains(v) => error(span, format!("unbound Core type variable {v:?}")),
            Var(_) | Prim(_) => Ok(()),
            Vec(t) | IntMap(t) | Fiber(t) | Chan(t) | StrMap(t) => self.ty(t, vars, span),
            Fun(a, b) => {
                self.ty(a, vars, span)?;
                self.ty(b, vars, span)
            }
            Adt(id, args) => {
                let decl = self
                    .types
                    .get(id)
                    .ok_or_else(|| Diagnostic::new(span, "unknown Core TypeId"))?;
                if self.check_deps && !self.type_deps.contains(id) {
                    return error(span, "undeclared Core type dependency");
                }
                if self.check_deps {
                    self.used_types.borrow_mut().insert(*id);
                }
                if args.len() != decl.params.len() {
                    return error(span, "Core type constructor arity mismatch");
                }
                for arg in args {
                    self.ty(arg, vars, span)?;
                }
                Ok(())
            }
        }
    }
    fn extend_vars(&self, outer: &Vars, added: &[TyVarId], span: Span) -> Result<Vars> {
        let mut vars = outer.clone();
        for v in added {
            if !vars.insert(*v) {
                return error(span, "duplicate or shadowed Core type binder");
            }
        }
        Ok(vars)
    }
    fn instantiate(
        &self,
        scheme: &TypeScheme,
        args: &[CoreType],
        vars: &Vars,
        span: Span,
    ) -> Result<CoreType> {
        if scheme.vars.len() != args.len() {
            return error(span, "Core type application arity mismatch");
        }
        for t in args {
            self.ty(t, vars, span)?;
        }
        let subst = scheme
            .vars
            .iter()
            .copied()
            .zip(args.iter().cloned())
            .collect();
        check_substitution_depth(&scheme.body, &subst, span)?;
        let ty = substitute(&scheme.body, &subst);
        self.ty(&ty, vars, span)?;
        Ok(ty)
    }
    fn bind(&self, locals: &mut Locals, id: LocalId, scheme: TypeScheme, span: Span) -> Result<()> {
        if locals.insert(id, scheme).is_some() {
            return error(span, "duplicate Core local identity");
        }
        Ok(())
    }
    fn expr(&self, e: &CoreExpr, locals: &Locals, vars: &Vars) -> Result<CoreType> {
        use CoreExpr::*;
        match e {
            Lit { val, .. } => Ok(val.ty()),
            Local { id, ty_args, span } => {
                let scheme = locals
                    .get(id)
                    .ok_or_else(|| Diagnostic::new(*span, "unbound Core local"))?;
                self.instantiate(scheme, ty_args, vars, *span)
            }
            Global { id, ty_args, span } => {
                if !self.def_deps.contains(id) {
                    return error(*span, "undeclared Core global dependency");
                }
                let def = self
                    .defs
                    .get(id)
                    .ok_or_else(|| Diagnostic::new(*span, "unknown Core global"))?;
                self.used_defs.borrow_mut().insert(id.clone());
                let scheme_vars = self.extend_vars(&Vars::new(), &def.scheme.vars, *span)?;
                self.ty(&def.scheme.body, &scheme_vars, *span)?;
                self.instantiate(&def.scheme, ty_args, vars, *span)
            }
            Ctor { id, ty_args, span } => {
                let decl = self
                    .types
                    .get(&id.ty)
                    .ok_or_else(|| Diagnostic::new(*span, "unknown constructor type"))?;
                let ctor = decl
                    .ctors
                    .iter()
                    .find(|c| c.id == *id)
                    .ok_or_else(|| Diagnostic::new(*span, "unknown constructor tag"))?;
                if ctor.fields.len() >= MAX_CORE_DEPTH {
                    return error(*span, "Core nesting depth limit exceeded");
                }
                // A flat constructor declaration synthesizes a curried function.
                // Check its eventual depth before constructing that recursive type.
                for (index, field) in ctor.fields.iter().enumerate() {
                    check_substitution_depth_at(field, &BTreeMap::new(), *span, index + 2)?;
                }
                let mut body = CoreType::Adt(
                    id.ty,
                    decl.params.iter().map(|v| CoreType::Var(*v)).collect(),
                );
                for field in ctor.fields.iter().rev() {
                    body = CoreType::fun(field.clone(), body)
                }
                self.instantiate(
                    &TypeScheme {
                        vars: decl.params.clone(),
                        body,
                    },
                    ty_args,
                    vars,
                    *span,
                )
            }
            Prim { op, ty_args, span } => {
                let scheme = prims::signature(op)
                    .ok_or_else(|| Diagnostic::new(*span, "unknown Core primitive"))?;
                self.instantiate(&scheme, ty_args, vars, *span)
            }
            Lam {
                param,
                param_ty,
                body,
                span,
            } => {
                self.ty(param_ty, vars, *span)?;
                let mut inner = locals.clone();
                self.bind(
                    &mut inner,
                    *param,
                    TypeScheme::mono(param_ty.clone()),
                    *span,
                )?;
                let result = self.expr(body, &inner, vars)?;
                check_substitution_depth_at(param_ty, &BTreeMap::new(), *span, 2)?;
                check_substitution_depth_at(&result, &BTreeMap::new(), *span, 2)?;
                Ok(CoreType::fun(param_ty.clone(), result))
            }
            App { func, arg, span } => {
                let f = self.expr(func, locals, vars)?;
                let a = self.expr(arg, locals, vars)?;
                if let CoreType::Fun(input, output) = f {
                    equal(&a, &input, *span)?;
                    Ok(*output)
                } else {
                    error(*span, "Core application of non-function")
                }
            }
            Let {
                id,
                ty_params,
                val_ty,
                rhs,
                body,
                span,
            } => {
                if !ty_params.is_empty() && !is_non_expansive(rhs) {
                    return error(*span, "polymorphic binding requires a non-expansive value");
                }
                let inner_vars = self.extend_vars(vars, ty_params, *span)?;
                self.ty(val_ty, &inner_vars, *span)?;
                equal(&self.expr(rhs, locals, &inner_vars)?, val_ty, *span)?;
                let mut inner = locals.clone();
                self.bind(
                    &mut inner,
                    *id,
                    TypeScheme {
                        vars: ty_params.clone(),
                        body: val_ty.clone(),
                    },
                    *span,
                )?;
                let result = self.expr(body, &inner, vars).map_err(|err| {
                    if ty_params
                        .iter()
                        .any(|v| err.message == format!("unbound Core type variable {v:?}"))
                    {
                        Diagnostic::new(err.span, "Core Let type parameter escapes its scope")
                    } else {
                        err
                    }
                })?;
                self.ty(&result, vars, *span)?;
                Ok(result)
            }
            LetRec {
                ty_params,
                bindings,
                body,
                span,
            } => {
                if bindings.is_empty() {
                    return error(*span, "empty Core recursive group");
                }
                let inner_vars = self.extend_vars(vars, ty_params, *span)?;
                let mut mono = locals.clone();
                for binding in bindings {
                    if !matches!(binding.ty, CoreType::Fun(..))
                        || !matches!(binding.rhs, Lam { .. })
                    {
                        return error(
                            *span,
                            "Core LetRec requires a function type and syntactic Lam RHS",
                        );
                    }
                    self.ty(&binding.ty, &inner_vars, *span)?;
                    self.bind(
                        &mut mono,
                        binding.id,
                        TypeScheme::mono(binding.ty.clone()),
                        *span,
                    )?;
                }
                for binding in bindings {
                    equal(
                        &self.expr(&binding.rhs, &mono, &inner_vars)?,
                        &binding.ty,
                        *span,
                    )?;
                }
                let mut generalized = locals.clone();
                for binding in bindings {
                    self.bind(
                        &mut generalized,
                        binding.id,
                        TypeScheme {
                            vars: ty_params.clone(),
                            body: binding.ty.clone(),
                        },
                        *span,
                    )?;
                }
                let result = self.expr(body, &generalized, vars)?;
                self.ty(&result, vars, *span)?;
                Ok(result)
            }
            If {
                cond,
                then_br,
                else_br,
                span,
            } => {
                equal(
                    &self.expr(cond, locals, vars)?,
                    &CoreType::Prim(PrimType::Bool),
                    *span,
                )?;
                let t = self.expr(then_br, locals, vars)?;
                equal(&self.expr(else_br, locals, vars)?, &t, *span)?;
                Ok(t)
            }
            VecLit {
                elem_ty,
                elems,
                span,
            } => {
                self.ty(elem_ty, vars, *span)?;
                for e in elems {
                    equal(&self.expr(e, locals, vars)?, elem_ty, *span)?;
                }
                check_substitution_depth_at(elem_ty, &BTreeMap::new(), *span, 2)?;
                Ok(CoreType::vec(elem_ty.clone()))
            }
            Case {
                scrutinee,
                scrutinee_ty,
                result_ty,
                arms,
                default,
                span,
            } => {
                self.ty(scrutinee_ty, vars, *span)?;
                self.ty(result_ty, vars, *span)?;
                equal(&self.expr(scrutinee, locals, vars)?, scrutinee_ty, *span)?;
                let mut ctors = BTreeSet::new();
                let mut lits = BTreeSet::new();
                for arm in arms {
                    let mut inner = locals.clone();
                    let body = match arm {
                        CoreCaseArm::Ctor {
                            ctor,
                            binders,
                            body,
                        } => {
                            let CoreType::Adt(id, args) = scrutinee_ty else {
                                return error(*span, "constructor arm over non-ADT");
                            };
                            if *id != ctor.ty || !ctors.insert(*ctor) {
                                return error(*span, "wrong or duplicate Core constructor arm");
                            }
                            let decl = self.types[id];
                            let c = decl.ctors.iter().find(|c| c.id == *ctor).ok_or_else(|| {
                                Diagnostic::new(*span, "unknown Core case constructor")
                            })?;
                            if binders.len() != c.fields.len() {
                                return error(*span, "Core case field count mismatch");
                            }
                            let subst = decl
                                .params
                                .iter()
                                .copied()
                                .zip(args.iter().cloned())
                                .collect();
                            for ((local, ty), field) in binders.iter().zip(&c.fields) {
                                self.ty(ty, vars, *span)?;
                                check_substitution_depth(field, &subst, *span)?;
                                equal(ty, &substitute(field, &subst), *span)?;
                                self.bind(&mut inner, *local, TypeScheme::mono(ty.clone()), *span)?;
                            }
                            body
                        }
                        CoreCaseArm::Lit { lit, body } => {
                            equal(&lit.ty(), scrutinee_ty, *span)?;
                            if !lits.insert(lit.clone()) {
                                return error(*span, "duplicate Core literal arm");
                            }
                            body
                        }
                    };
                    equal(&self.expr(body, &inner, vars)?, result_ty, *span)?;
                }
                if let Some(body) = default {
                    equal(&self.expr(body, locals, vars)?, result_ty, *span)?;
                }
                let exhaustive = match scrutinee_ty {
                    CoreType::Adt(id, _) => ctors.len() == self.types[id].ctors.len(),
                    CoreType::Prim(PrimType::Bool) => {
                        lits.contains(&Literal::Bool(true)) && lits.contains(&Literal::Bool(false))
                    }
                    CoreType::Prim(PrimType::Unit) => lits.contains(&Literal::Unit),
                    CoreType::Prim(PrimType::Int | PrimType::Char | PrimType::String) => false,
                    // Opaque types have no literal or constructor case domain.
                    _ => return error(*span, "Core Case requires an ADT or literal domain"),
                };
                if !exhaustive && default.is_none() {
                    return error(*span, "non-exhaustive Core Case");
                }
                Ok(result_ty.clone())
            }
        }
    }
}
fn verify_single_def<'a>(checker: &mut Checker<'a>, def: &'a CoreDef) -> Result<()> {
    checker.type_deps.clear();
    checker.def_deps.clear();
    checker.check_deps = false;
    for dep in &def.deps {
        match dep {
            DepRef::Type { id } => {
                if !checker.types.contains_key(id) || !checker.type_deps.insert(*id) {
                    return error(def.span, "unknown or duplicate type dependency");
                }
            }
            DepRef::Def {
                id,
                expected_scheme,
            } => {
                let target = checker
                    .defs
                    .get(id)
                    .ok_or_else(|| Diagnostic::new(def.span, "unknown global dependency"))?;
                if target.scheme != *expected_scheme || !checker.def_deps.insert(id.clone()) {
                    return error(def.span, "mismatched or duplicate global dependency");
                }
            }
        }
    }
    checker.check_deps = true;
    for dep in &def.deps {
        if let DepRef::Def {
            expected_scheme, ..
        } = dep
        {
            let vars = checker.extend_vars(&Vars::new(), &expected_scheme.vars, def.span)?;
            checker.ty(&expected_scheme.body, &vars, def.span)?;
        }
    }
    checker.used_types.borrow_mut().clear();
    checker.used_defs.borrow_mut().clear();
    let vars = checker.extend_vars(&Vars::new(), &def.scheme.vars, def.span)?;
    if !def.scheme.vars.is_empty() && !is_non_expansive(&def.body) {
        return error(
            def.span,
            "polymorphic binding requires a non-expansive value",
        );
    }
    checker.ty(&def.scheme.body, &vars, def.span)?;
    equal(
        &checker.expr(&def.body, &Locals::new(), &vars)?,
        &def.scheme.body,
        def.span,
    )?;
    if *checker.used_defs.borrow() != checker.def_deps {
        return error(def.span, "unused Core global dependency");
    }
    if *checker.used_types.borrow() != checker.type_deps {
        return error(def.span, "unused Core type dependency");
    }
    Ok(())
}

/// Verify a single fresh definition against an already-verified base program.
/// Equivalent to `verify(base + def)` when `base` has already passed `verify`.
pub fn verify_def(base: &CoreProgram, def: &CoreDef) -> Result<()> {
    check_def_depth(def)?;
    let mut checker = Checker {
        types: base.types.iter().map(|d| (d.id, d)).collect(),
        defs: base.defs.iter().map(|d| (d.id.clone(), d)).collect(),
        type_deps: BTreeSet::new(),
        def_deps: BTreeSet::new(),
        check_deps: false,
        used_types: RefCell::new(BTreeSet::new()),
        used_defs: RefCell::new(BTreeSet::new()),
    };
    if checker.defs.insert(def.id.clone(), def).is_some() {
        return error(def.span, "duplicate Core DefId");
    }
    verify_single_def(&mut checker, def)?;
    let self_ref = def
        .deps
        .iter()
        .any(|dep| matches!(dep, DepRef::Def { id, .. } if *id == def.id));
    if self_ref && !matches!(def.body, CoreExpr::Lam { .. }) {
        return error(def.span, "cyclic Core top-level definition must be a Lam");
    }
    Ok(())
}

/// Alpha-normalize a scheme by renumbering its bound type variables in exact
/// binder-list order: `scheme.vars[i]` maps to `TyVarId(i)`. Quantifier order is
/// observable because `CoreExpr::Global` zips `ty_args` positionally with
/// `scheme.vars`, so `forall [0, 1]. 0 -> 1 -> 0` and `forall [1, 0]. 0 -> 1 -> 0`
/// instantiate differently and must not compare equal. Uniform renaming that
/// preserves binder order (e.g. `[0, 1]` to `[10, 20]`) still normalizes the same.
///
/// Returns `None` when `vars` repeats a binder, since no unambiguous positional
/// mapping exists; such a scheme is malformed and never alpha-equal to anything.
fn alpha_normalize_scheme(scheme: &TypeScheme) -> Option<TypeScheme> {
    fn walk(ty: &CoreType, names: &BTreeMap<TyVarId, TyVarId>) -> CoreType {
        match ty {
            CoreType::Var(id) => CoreType::Var(*names.get(id).unwrap_or(id)),
            CoreType::Vec(t) => CoreType::Vec(Box::new(walk(t, names))),
            CoreType::Fiber(t) => CoreType::Fiber(Box::new(walk(t, names))),
            CoreType::Chan(t) => CoreType::Chan(Box::new(walk(t, names))),
            CoreType::IntMap(t) => CoreType::IntMap(Box::new(walk(t, names))),
            CoreType::StrMap(t) => CoreType::StrMap(Box::new(walk(t, names))),
            CoreType::Adt(id, args) => {
                CoreType::Adt(*id, args.iter().map(|t| walk(t, names)).collect())
            }
            CoreType::Fun(a, b) => CoreType::fun(walk(a, names), walk(b, names)),
            _ => ty.clone(),
        }
    }
    let mut names = BTreeMap::new();
    for (index, var) in scheme.vars.iter().enumerate() {
        if names.insert(*var, TyVarId(index as u32)).is_some() {
            return None;
        }
    }
    Some(TypeScheme {
        vars: (0..scheme.vars.len() as u32).map(TyVarId).collect(),
        body: walk(&scheme.body, &names),
    })
}

/// Alpha-equivalence: bound `TyVarId`s may be uniformly renamed, but quantifier
/// order, the number of quantifiers, and the nominal structure of the body must
/// match.
fn schemes_alpha_equal(a: &TypeScheme, b: &TypeScheme) -> bool {
    match (alpha_normalize_scheme(a), alpha_normalize_scheme(b)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// Reject any non-function cycle introduced by the delta, including a cycle that
/// closes through an unchanged `base` definition. Every newly introduced cycle
/// contains a delta definition, so it lies entirely inside the delta's forward
/// dependency closure. Only SCCs that contain a non-`Lam` definition are invalid;
/// pre-existing all-`Lam` recursion in `base` stays admissible.
fn check_delta_cycles(
    defs: &BTreeMap<DefId, &CoreDef>,
    delta_ids: &BTreeSet<DefId>,
    delta: &[CoreDef],
) -> Result<()> {
    let mut reachable: BTreeSet<DefId> = BTreeSet::new();
    let mut pending: Vec<&DefId> = delta_ids.iter().collect();
    while let Some(id) = pending.pop() {
        if !reachable.insert(id.clone()) {
            continue;
        }
        if let Some(def) = defs.get(id) {
            for dep in &def.deps {
                if let DepRef::Def { id, .. } = dep {
                    if defs.contains_key(id) && !reachable.contains(id) {
                        pending.push(id);
                    }
                }
            }
        }
    }
    let nodes: Vec<DefId> = reachable.into_iter().collect();
    let index: BTreeMap<DefId, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, id)| (id.clone(), i))
        .collect();
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    let mut reverse: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (i, id) in nodes.iter().enumerate() {
        let def = defs[id];
        for dep in &def.deps {
            if let DepRef::Def { id: target, .. } = dep {
                if let Some(&j) = index.get(target) {
                    edges[i].push(j);
                    reverse[j].push(i);
                }
            }
        }
    }
    // Iterative Kosaraju: deep dependency chains must not consume the host stack.
    let mut seen = vec![false; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());
    for start in 0..nodes.len() {
        let mut pending = vec![(start, false)];
        while let Some((node, finished)) = pending.pop() {
            if finished {
                order.push(node);
            } else if !seen[node] {
                seen[node] = true;
                pending.push((node, true));
                pending.extend(edges[node].iter().map(|&next| (next, false)));
            }
        }
    }
    seen.fill(false);
    for &start in order.iter().rev() {
        if seen[start] {
            continue;
        }
        let mut pending = vec![start];
        let mut component = Vec::new();
        while let Some(node) = pending.pop() {
            if !seen[node] {
                seen[node] = true;
                component.push(node);
                pending.extend(&reverse[node]);
            }
        }
        let cyclic = component.len() > 1 || edges[start].contains(&start);
        if !cyclic {
            continue;
        }
        let has_non_lambda = component.iter().any(|&node| {
            let def = defs[&nodes[node]];
            !matches!(def.body, CoreExpr::Lam { .. })
        });
        if !has_non_lambda {
            continue;
        }
        // Attribute the failure to the edited definition in this component so
        // callers get a delta span rather than an untouched base span. Prefer a
        // non-`Lam` delta member, then any delta member.
        let members: BTreeSet<usize> = component.iter().copied().collect();
        let edited: Vec<&CoreDef> = delta
            .iter()
            .filter(|def| index.get(&def.id).is_some_and(|i| members.contains(i)))
            .collect();
        let span = edited
            .iter()
            .find(|def| !matches!(def.body, CoreExpr::Lam { .. }))
            .or_else(|| edited.first())
            .map(|def| def.span)
            .unwrap_or_else(|| {
                let node = component
                    .iter()
                    .copied()
                    .find(|&node| !matches!(defs[&nodes[node]].body, CoreExpr::Lam { .. }))
                    .expect("a non-lambda member exists");
                defs[&nodes[node]].span
            });
        return error(span, "cyclic Core top-level definition must be a Lam");
    }
    Ok(())
}

/// Verify a delta of replacement and/or fresh definitions against an
/// already-verified base program.
///
/// This is equivalent to `verify(base ∪ delta)`, where a delta definition with
/// an existing `DefId` replaces the base definition, while avoiding re-checking
/// the trusted base. `base` must have already passed [`verify`]. Checks are
/// purely syntax-directed: no unification, generalization, or pattern-matrix
/// compilation runs here.
pub fn verify_delta<'a>(base: &'a CoreProgram, delta: &'a [CoreDef]) -> Result<()> {
    if delta.is_empty() {
        return Ok(());
    }
    for def in delta {
        check_def_depth(def)?;
    }
    let mut delta_ids = BTreeSet::new();
    for def in delta {
        if !delta_ids.insert(def.id.clone()) {
            return error(def.span, "duplicate Core DefId");
        }
    }
    // Base definitions are trusted, but a replacement may not silently change a
    // scheme. A replacement still referenced by an unchanged base definition
    // must keep its exact scheme: that unchanged dependent records the original
    // `TyVarId`s in its `expected_scheme`, which full `verify(base ∪ delta)`
    // checks by exact equality. A replacement with no unchanged dependents may
    // still rename its binders positionally (alpha-equivalence).
    let mut referenced_by_unchanged: BTreeSet<DefId> = BTreeSet::new();
    for base_def in &base.defs {
        if delta_ids.contains(&base_def.id) {
            continue;
        }
        for dep in &base_def.deps {
            if let DepRef::Def { id, .. } = dep {
                if delta_ids.contains(id) {
                    referenced_by_unchanged.insert(id.clone());
                }
            }
        }
    }
    let mut defs: BTreeMap<DefId, &'a CoreDef> =
        base.defs.iter().map(|d| (d.id.clone(), d)).collect();
    for def in delta {
        if let Some(original) = defs.get(&def.id) {
            let scheme_matches = if referenced_by_unchanged.contains(&def.id) {
                def.scheme == original.scheme
            } else {
                schemes_alpha_equal(&def.scheme, &original.scheme)
            };
            if !scheme_matches {
                return error(def.span, "delta definition scheme mismatch");
            }
        }
    }
    for def in delta {
        defs.insert(def.id.clone(), def);
    }
    let mut checker = Checker {
        types: base.types.iter().map(|d| (d.id, d)).collect(),
        defs,
        type_deps: BTreeSet::new(),
        def_deps: BTreeSet::new(),
        check_deps: false,
        used_types: RefCell::new(BTreeSet::new()),
        used_defs: RefCell::new(BTreeSet::new()),
    };
    for def in delta {
        verify_single_def(&mut checker, def)?;
    }
    check_delta_cycles(&checker.defs, &delta_ids, delta)
}

/// Verify all declarations and bodies before bytecode compilation. Input may be hostile or buggy Core.
pub fn verify(program: &CoreProgram) -> Result<()> {
    check_program_depth(program)?;
    let mut checker = Checker {
        types: BTreeMap::new(),
        defs: BTreeMap::new(),
        type_deps: BTreeSet::new(),
        def_deps: BTreeSet::new(),
        check_deps: false,
        used_types: RefCell::new(BTreeSet::new()),
        used_defs: RefCell::new(BTreeSet::new()),
    };
    for decl in &program.types {
        if checker.types.insert(decl.id, decl).is_some() {
            return error(decl.span, "duplicate Core TypeId");
        }
    }
    for def in &program.defs {
        if checker.defs.insert(def.id.clone(), def).is_some() {
            return error(def.span, "duplicate Core DefId");
        }
    }
    // Primitive implementations construct these tags directly. Their layout is
    // part of the kernel ABI and cannot be redefined by a Core producer.
    for canonical in prims::prelude_types() {
        if let Some(decl) = checker.types.get(&canonical.id) {
            if decl.params != canonical.params || decl.ctors != canonical.ctors {
                return error(decl.span, "invalid canonical prelude type layout");
            }
        }
    }
    for decl in &program.types {
        let vars = checker.extend_vars(&Vars::new(), &decl.params, decl.span)?;
        if decl.ctors.is_empty() {
            return error(decl.span, "Core ADT requires constructors");
        }
        let mut tags = BTreeSet::new();
        for ctor in &decl.ctors {
            if ctor.id.ty != decl.id || !tags.insert(ctor.id.tag) {
                return error(decl.span, "invalid or duplicate constructor identity");
            }
            for field in &ctor.fields {
                checker.ty(field, &vars, decl.span)?;
            }
        }
    }
    for def in &program.defs {
        verify_single_def(&mut checker, def)?;
    }
    check_top_level_cycles(program)
}
