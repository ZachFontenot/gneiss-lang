use gneiss::{
    backend::{lir::*, lower::lower_program, verify::verify_lir},
    core::ir::*,
    resolve,
    span::Span,
    types::infer,
    vm::{compile, prims::PrimId},
};
use std::path::Path;

fn core(source: &str) -> CoreProgram {
    infer::infer(&resolve::resolve_source(source).unwrap()).unwrap()
}

fn checked(program: &CoreProgram) -> LirProgram {
    let lir = lower_program(program).unwrap();
    verify_lir(&lir).unwrap();
    lir
}

fn global<'a>(p: &'a LirProgram, name: &str) -> &'a LirGlobal {
    p.globals
        .iter()
        .find(|g| g.id == DefId(name.into()))
        .unwrap()
}

fn direct(p: &LirProgram, name: &str) -> LirFnId {
    global(p, name).direct_fn.unwrap()
}

fn entry<'a>(p: &'a LirProgram, name: &str) -> &'a LirFn {
    let g = global(p, name);
    &p.functions[g.direct_fn.unwrap_or(g.init_fn).0 as usize]
}

fn linear(mut e: &LirExpr) -> (Vec<&LirOp>, &LirExpr) {
    let mut ops = vec![];
    while let LirExpr::Let { op, body, .. } = e {
        ops.push(op);
        e = body;
    }
    (ops, e)
}

const CALLS: &str = "(module calls)
    (decl add : Int -> Int -> Int)
    (define (add x y) (+ x y))
    (decl exact : Int -> Int)
    (define (exact x) (add x 2))
    (decl partial : Int -> Int)
    (define partial (add 1))
    (decl choose : Bool -> (Int -> Int))
    (define (choose b) (if b partial (add 3)))
    (decl more : Int -> Int)
    (define (more x) (+ (choose true (/ 1 x)) 4))
    (decl plus : Int -> Int -> Int)
    (define plus +)
    (decl pair : Int -> Pair Int Int)
    (define pair (Pair 2))
    (decl wrap : Int -> Option Int)
    (define wrap Some)";

#[test]
fn uncurrying_wrappers_and_ordered_over_application() {
    let program = core(CALLS);
    let p = checked(&program);
    assert_eq!(p, lower_program(&program).unwrap());
    let add = direct(&p, "calls.add");
    assert_eq!(p.functions[add.0 as usize].params.len(), 2);
    assert!(matches!(linear(&entry(&p,"calls.exact").body).1,
        LirExpr::TailCallDirect { func, args, .. } if *func == add && args.len() == 2));
    assert!(
        matches!(linear(&entry(&p,"calls.partial").body).0.as_slice(),
        [_, LirOp::MakePap { func, total_arity: 2, captured_args }] if *func == add && captured_args.len() == 1)
    );
    let (ops, _) = linear(&entry(&p, "calls.more").body);
    let [LirOp::Lit(LirLit::Bool(true)), LirOp::CallDirect { func, .. }, LirOp::Lit(LirLit::Int(1)), LirOp::Prim {
        op: PrimId::Div,
        span,
        ..
    }, LirOp::Apply { .. }, LirOp::Lit(LirLit::Int(4)), LirOp::Prim {
        op: PrimId::Add, ..
    }] = ops.as_slice()
    else {
        panic!("{ops:?}")
    };
    assert_eq!(*func, direct(&p, "calls.choose"));
    let origin = p.spans[span.0 as usize];
    assert_eq!(
        &CALLS[origin.start as usize..origin.end as usize],
        "(/ 1 x)"
    );
    for (name, arity, count) in [
        ("calls.plus", 2, 0),
        ("calls.pair", 2, 1),
        ("calls.wrap", 1, 0),
    ] {
        let ops = linear(&entry(&p, name).body).0;
        let LirOp::MakePap {
            func,
            total_arity,
            captured_args,
        } = ops.last().unwrap()
        else {
            panic!()
        };
        assert_eq!((*total_arity, captured_args.len()), (arity, count));
        let shim = &p.functions[func.0 as usize];
        assert_eq!(shim.use_call_span, name == "calls.plus");
        match &shim.body {
            LirExpr::Let {
                op: LirOp::Prim {
                    op: PrimId::Add, ..
                },
                ..
            } => assert_eq!(name, "calls.plus"),
            LirExpr::Let {
                op: LirOp::MakeAdt { fields, .. },
                ..
            } => assert_eq!(fields.len(), arity as usize),
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn dynamic_calls_and_vectors_preserve_curried_staging() {
    let p = checked(&core(
        "(module order)
        (decl run : (Int -> Int -> Int) -> Vec Int)
        (define (run f) [(f (/ 1 2) (/ 3 4)) (/ 5 6)])
        (decl tail : (Int -> Int) -> Int)
        (define (tail f) (f 4))",
    ));
    let ops = linear(&entry(&p, "order.run").body).0;
    let stages: Vec<_> = ops
        .iter()
        .filter_map(|op| match op {
            LirOp::Lit(LirLit::Int(i)) => Some(*i),
            LirOp::Prim {
                op: PrimId::Div, ..
            } => Some(-1),
            LirOp::Apply { .. } => Some(-2),
            LirOp::MakeVec { .. } => Some(-3),
            _ => None,
        })
        .collect();
    assert_eq!(stages, [1, 2, -1, -2, 3, 4, -1, -2, 5, 6, -1, -3]);
    assert!(matches!(
        linear(&entry(&p, "order.tail").body).1,
        LirExpr::TailApply { .. }
    ));
}

#[test]
fn one_external_environment_for_mutual_recursion() {
    let p = checked(&core(
        "(module parity)
        (decl run : Bool -> Int -> Bool)
        (define (run flag n)
            (define (even? k) (if (int= k 0) flag (odd? (- k 1))))
            (define (odd? k) (if (int= k 0) false (even? (- k 1))))
            (even? n))",
    ));
    let run = entry(&p, "parity.run");
    let LirExpr::Let {
        var: env,
        op: LirOp::MakeSharedEnv { captures },
        body,
        ..
    } = &run.body
    else {
        panic!("{run:?}")
    };
    assert_eq!(captures, &[run.params[0].var]);
    let LirExpr::TailCallDirect {
        func: even, args, ..
    } = body.as_ref()
    else {
        panic!()
    };
    assert_eq!(args, &[*env, run.params[1].var]);
    let sibling = |id: LirFnId| {
        let f = &p.functions[id.0 as usize];
        assert!(f.params[0].is_env);
        let (ops, end) = linear(&f.body);
        assert!(
            matches!(ops.as_slice(), [LirOp::ProjectEnv { env, index: 0 }, _, LirOp::Prim { .. }] if *env == f.params[0].var)
        );
        let LirExpr::If { else_br, .. } = end else {
            panic!()
        };
        let LirExpr::TailCallDirect { func, args, .. } = linear(else_br).1 else {
            panic!()
        };
        assert_eq!(args[0], f.params[0].var);
        *func
    };
    let odd = sibling(*even);
    assert_ne!(odd, *even);
    assert_eq!(sibling(odd), *even);
}

#[test]
fn escaping_recursion_captures_only_the_environment() {
    let mut p = checked(&core(
        "(module escape)
        (decl make : Int -> (Int -> Int))
        (define (make x)
          (define (loop k) (if (int= k 0) x (loop (- k 1))))
          loop)
        (decl closed : Int -> (Int -> Int))
        (define (closed x)
          (define (loop k) (if (int= k 0) 0 (loop (- k 1))))
          loop)",
    ));
    let closed = entry(&p, "escape.closed");
    assert!(matches!(linear(&closed.body).0.as_slice(),
        [LirOp::MakePap { total_arity: 1, captured_args, .. }] if captured_args.is_empty()));
    let make = entry(&p, "escape.make");
    let LirExpr::Let {
        var,
        op: LirOp::MakeSharedEnv { captures },
        body,
        ..
    } = &make.body
    else {
        panic!("{make:?}")
    };
    assert_eq!(captures, &[make.params[0].var]);
    let LirExpr::Let {
        op:
            LirOp::MakePap {
                func,
                total_arity: 2,
                captured_args,
            },
        ..
    } = body.as_ref()
    else {
        panic!("{body:?}")
    };
    assert_eq!(captured_args, &[*var]);
    let target = func.0 as usize;
    let f = &mut p.functions[target];
    let origin = p.spans[f.span.0 as usize];
    let LirExpr::Let {
        op: LirOp::ProjectEnv { index, .. },
        ..
    } = &mut f.body
    else {
        panic!()
    };
    *index = 1;
    reject(&p, "invalid ProjectEnv index", origin);
}

#[test]
fn lowering_rejects_invalid_core_at_the_original_span() {
    let mut program = core("(module bad) (decl x : Int) (define x 1)");
    let def = program
        .defs
        .iter_mut()
        .find(|d| d.id == DefId("bad.x".into()))
        .unwrap();
    let span = Span::new(3, 12, 17);
    def.body = CoreExpr::Local {
        id: LocalId(37),
        ty_args: vec![],
        span,
    };
    let err = lower_program(&program).unwrap_err();
    assert!(err.message.contains("unbound Core local"), "{err}");
    assert_eq!(err.span, span);
}

#[test]
fn branch_values_join_without_duplicating_the_continuation() {
    let p = checked(&core(
        "(module branches)
        (decl run : Bool -> Int)
        (define (run b) (+ (if b (let [x 1] x) (let [x 2] x)) 3))",
    ));
    let LirExpr::Join { value, body, .. } = &entry(&p, "branches.run").body else {
        panic!()
    };
    let LirExpr::If {
        then_br, else_br, ..
    } = value.as_ref()
    else {
        panic!()
    };
    assert_ne!(linear(then_br).1, linear(else_br).1);
    assert!(matches!(
        linear(body).0.as_slice(),
        [
            _,
            LirOp::Prim {
                op: PrimId::Add,
                ..
            }
        ]
    ));
}

#[test]
fn external_core_reuses_case_fields_and_let_ids_in_siblings() {
    let mut program = core(
        "(module reuse)
        (define-type Choice (Left Int) (Right Int))
        (decl unpack : Choice -> Int)
        (define (unpack c) (match c [(Left x) x] [(Right y) y]))",
    );
    let def = program
        .defs
        .iter_mut()
        .find(|d| d.id == DefId("reuse.unpack".into()))
        .unwrap();
    let span = def.span;
    let CoreExpr::Lam {
        param,
        param_ty,
        body,
        ..
    } = &mut def.body
    else {
        panic!()
    };
    let CoreType::Adt(id, _) = param_ty else {
        panic!()
    };
    let int = CoreType::Prim(PrimType::Int);
    let local = |id| CoreExpr::Local {
        id,
        ty_args: vec![],
        span,
    };
    let decl = program.types.iter().find(|t| t.id == *id).unwrap();
    **body = CoreExpr::Case {
        scrutinee: Box::new(local(*param)),
        scrutinee_ty: param_ty.clone(),
        result_ty: int.clone(),
        arms: decl
            .ctors
            .iter()
            .map(|ctor| CoreCaseArm::Ctor {
                ctor: ctor.id,
                binders: vec![(LocalId(900), int.clone())],
                body: CoreExpr::Let {
                    id: LocalId(901),
                    ty_params: vec![],
                    val_ty: int.clone(),
                    rhs: Box::new(local(LocalId(900))),
                    body: Box::new(local(LocalId(901))),
                    span,
                },
            })
            .collect(),
        default: None,
        span,
    };
    let p = checked(&program);
    let LirExpr::Case { arms, .. } = &entry(&p, "reuse.unpack").body else {
        panic!()
    };
    let mut vars = std::collections::BTreeSet::new();
    for arm in arms {
        let LirCaseArm::Ctor {
            binders,
            body:
                LirExpr::Let {
                    var,
                    op: LirOp::Alias(rhs),
                    ..
                },
            ..
        } = arm
        else {
            panic!()
        };
        assert_eq!(*rhs, binders[0].0);
        assert!(vars.insert(*rhs) && vars.insert(*var));
    }
    assert_eq!(vars.len(), 4);
}

#[test]
fn manifest_matches_vm_dependency_postorder() {
    let mut program = core(
        "(module init)
        (decl start : Int) (define start (read-value 2))
        (decl read-value : Int -> Int) (define (read-value x) (+ x base))
        (decl base : Int) (define base 40)",
    );
    program.defs.sort_by(|a, b| b.id.cmp(&a.id));
    let vm = compile::compile(&program).unwrap();
    let p = checked(&program);
    let order: Vec<_> = p
        .init_order
        .iter()
        .map(|g| p.globals[g.0 as usize].id.clone())
        .collect();
    assert_eq!(order, vm.initializers);
    assert_eq!(order.first(), Some(&DefId("init.base".into())));
    for g in &p.globals {
        assert_eq!(g.is_function, vm.functions.contains(&g.id));
    }
}

#[test]
fn stdlib_and_compiler_modules() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for path in [
        "stdlib/gneiss/map.gneiss",
        "stdlib/gneiss/vec.gneiss",
        "compiler/gneiss/compiler/ast.gneiss",
    ] {
        let resolved = resolve::load_with_roots(
            &root.join(path),
            &[
                root.join("stdlib"),
                root.join("compiler"),
                root.join("tools"),
            ],
        )
        .unwrap();
        let program = infer::infer(&resolved).unwrap();
        let p = checked(&program);
        assert_eq!(p.globals.len(), program.defs.len());
        assert_eq!(p.types.len(), program.types.len());
        assert!(p.spans.iter().any(|s| s.file_id != 0));
    }
}

fn reject(p: &LirProgram, message: &str, span: Span) {
    let err = verify_lir(p).unwrap_err();
    assert!(err.message.contains(message), "{err}");
    assert_eq!(err.span, span);
}

#[test]
fn verifier_rejects_invalid_binders_calls_and_spans() {
    let mut p = checked(&core(CALLS));
    let id = direct(&p, "calls.add");
    let f = &p.functions[id.0 as usize];
    let origin = p.spans[f.span.0 as usize];
    let x = f.params[0].var;
    let site = Span::new(7, 8, 12);
    let span = SpanId(p.spans.len() as u32);
    p.spans.push(site);
    let bind = |var, op| LirExpr::Let {
        var,
        ty: LirType::Int,
        op,
        body: Box::new(LirExpr::Return(var)),
    };
    let v = LirVar(99);
    let call = |span| LirOp::CallDirect {
        func: id,
        args: vec![x],
        span,
    };
    for (body, msg, expected) in [
        (bind(x, LirOp::Alias(x)), "duplicate LirVar binder", origin),
        (LirExpr::Return(v), "out-of-scope LirVar", origin),
        (bind(v, call(span)), "CallDirect arity mismatch", site),
        (
            LirExpr::TailCallDirect {
                func: LirFnId(u32::MAX),
                args: vec![x],
                span,
            },
            "invalid LIR function ID",
            site,
        ),
        (
            bind(
                v,
                LirOp::LoadGlobal {
                    global: LirGlobalId(u32::MAX),
                    span,
                },
            ),
            "invalid LIR global ID",
            site,
        ),
        (
            bind(
                v,
                LirOp::MakeAdt {
                    ctor: CtorId {
                        ty: TypeId(u64::MAX),
                        tag: 0,
                    },
                    fields: vec![],
                },
            ),
            "invalid LIR constructor ID",
            origin,
        ),
        (
            bind(
                v,
                LirOp::MakeAdt {
                    ctor: CtorId {
                        ty: gneiss::vm::prims::PAIR,
                        tag: 0,
                    },
                    fields: vec![x],
                },
            ),
            "constructor field count mismatch",
            origin,
        ),
        (
            bind(v, call(SpanId(u32::MAX))),
            "invalid LIR SpanId",
            origin,
        ),
        (
            bind(
                v,
                LirOp::MakePap {
                    func: id,
                    total_arity: 3,
                    captured_args: vec![],
                },
            ),
            "MakePap arity mismatch",
            origin,
        ),
        (
            bind(
                v,
                LirOp::MakePap {
                    func: id,
                    total_arity: 2,
                    captured_args: vec![x, x],
                },
            ),
            "MakePap arity mismatch",
            origin,
        ),
        (
            bind(
                v,
                LirOp::Prim {
                    op: PrimId::Add,
                    args: vec![x],
                    span,
                },
            ),
            "primitive arity mismatch",
            site,
        ),
        (
            bind(v, LirOp::ProjectEnv { env: x, index: 0 }),
            "invalid ProjectEnv index",
            origin,
        ),
        (
            LirExpr::Let {
                var: v,
                ty: LirType::Env(1),
                op: LirOp::MakeSharedEnv { captures: vec![v] },
                body: Box::new(LirExpr::Return(v)),
            },
            "out-of-scope LirVar",
            origin,
        ),
        (
            LirExpr::If {
                cond: x,
                then_br: Box::new(bind(v, LirOp::Alias(x))),
                else_br: Box::new(LirExpr::Return(v)),
                result_ty: LirType::Int,
            },
            "out-of-scope LirVar",
            origin,
        ),
        (
            LirExpr::If {
                cond: x,
                then_br: Box::new(bind(v, LirOp::Alias(x))),
                else_br: Box::new(bind(v, LirOp::Alias(x))),
                result_ty: LirType::Int,
            },
            "duplicate LirVar binder",
            origin,
        ),
    ] {
        p.functions[id.0 as usize].body = body;
        reject(&p, msg, expected);
    }
}
