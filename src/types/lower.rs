//! Type substitution and final elaboration helpers. No inference lives in Core.
use crate::core::ir::*;
use std::collections::{BTreeMap, BTreeSet};
pub fn substitute(t: &CoreType, s: &BTreeMap<TyVarId, CoreType>) -> CoreType {
    use CoreType::*;
    match t {
        Var(v) => s.get(v).cloned().unwrap_or_else(|| t.clone()),
        Prim(_) => t.clone(),
        Vec(a) => Vec(Box::new(substitute(a, s))),
        Fiber(a) => Fiber(Box::new(substitute(a, s))),
        Chan(a) => Chan(Box::new(substitute(a, s))),
        IntMap(a) => IntMap(Box::new(substitute(a, s))),
        StrMap(a) => StrMap(Box::new(substitute(a, s))),
        Adt(id, args) => Adt(*id, args.iter().map(|a| substitute(a, s)).collect()),
        Fun(a, b) => CoreType::fun(substitute(a, s), substitute(b, s)),
    }
}
pub fn free(t: &CoreType, out: &mut BTreeSet<TyVarId>) {
    use CoreType::*;
    match t {
        Var(v) => {
            out.insert(*v);
        }
        Prim(_) => {}
        Vec(a) | IntMap(a) | Fiber(a) | Chan(a) | StrMap(a) => free(a, out),
        Adt(_, args) => {
            for a in args {
                free(a, out)
            }
        }
        Fun(a, b) => {
            free(a, out);
            free(b, out)
        }
    }
}
pub fn map_expr(e: &mut CoreExpr, f: &impl Fn(&CoreType) -> CoreType) {
    use CoreExpr::*;
    match e {
        Lit { .. } => {}
        Local { ty_args, .. }
        | Global { ty_args, .. }
        | Ctor { ty_args, .. }
        | Prim { ty_args, .. } => {
            for t in ty_args {
                *t = f(t)
            }
        }
        Lam { param_ty, body, .. } => {
            *param_ty = f(param_ty);
            map_expr(body, f)
        }
        App { func, arg, .. } => {
            map_expr(func, f);
            map_expr(arg, f)
        }
        Let {
            val_ty, rhs, body, ..
        } => {
            *val_ty = f(val_ty);
            map_expr(rhs, f);
            map_expr(body, f)
        }
        LetRec { bindings, body, .. } => {
            for b in bindings {
                b.ty = f(&b.ty);
                map_expr(&mut b.rhs, f)
            }
            map_expr(body, f)
        }
        If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            map_expr(cond, f);
            map_expr(then_br, f);
            map_expr(else_br, f)
        }
        Case {
            scrutinee,
            scrutinee_ty,
            result_ty,
            arms,
            default,
            ..
        } => {
            map_expr(scrutinee, f);
            *scrutinee_ty = f(scrutinee_ty);
            *result_ty = f(result_ty);
            for a in arms {
                match a {
                    CoreCaseArm::Ctor { binders, body, .. } => {
                        for (_, t) in binders {
                            *t = f(t)
                        }
                        map_expr(body, f)
                    }
                    CoreCaseArm::Lit { body, .. } => map_expr(body, f),
                }
            }
            if let Some(d) = default {
                map_expr(d, f)
            }
        }
        VecLit { elem_ty, elems, .. } => {
            *elem_ty = f(elem_ty);
            for e in elems {
                map_expr(e, f)
            }
        }
    }
}
/// Recursive global occurrences were inferred monomorphically. Explicit Core
/// references instantiate the final SCC scheme with its shared parameters.
pub fn recursive_globals(e: &mut CoreExpr, schemes: &BTreeMap<DefId, TypeScheme>) {
    use CoreExpr::*;
    match e {
        Global { id, ty_args, .. } if schemes.contains_key(id) => {
            *ty_args = schemes[id].vars.iter().map(|v| CoreType::Var(*v)).collect()
        }
        Lam { body, .. } => recursive_globals(body, schemes),
        App { func, arg, .. } => {
            recursive_globals(func, schemes);
            recursive_globals(arg, schemes)
        }
        Let { rhs, body, .. } => {
            recursive_globals(rhs, schemes);
            recursive_globals(body, schemes)
        }
        LetRec { bindings, body, .. } => {
            for b in bindings {
                recursive_globals(&mut b.rhs, schemes)
            }
            recursive_globals(body, schemes)
        }
        If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            recursive_globals(cond, schemes);
            recursive_globals(then_br, schemes);
            recursive_globals(else_br, schemes)
        }
        Case {
            scrutinee,
            arms,
            default,
            ..
        } => {
            recursive_globals(scrutinee, schemes);
            for a in arms {
                match a {
                    CoreCaseArm::Ctor { body, .. } | CoreCaseArm::Lit { body, .. } => {
                        recursive_globals(body, schemes)
                    }
                }
            }
            if let Some(d) = default {
                recursive_globals(d, schemes)
            }
        }
        VecLit { elems, .. } => {
            for e in elems {
                recursive_globals(e, schemes)
            }
        }
        _ => {}
    }
}
