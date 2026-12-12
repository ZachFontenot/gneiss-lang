use gneiss::{
    core::{
        ir::*,
        verify::{verify, verify_delta},
    },
    span::Span,
    vm::prims::{self, PrimOp},
};
fn span() -> Span {
    Span::new(7, 10, 20)
}
fn int() -> CoreType {
    CoreType::Prim(PrimType::Int)
}
fn lit(n: i64) -> CoreExpr {
    CoreExpr::Lit {
        val: Literal::Int(n),
        span: span(),
    }
}
fn program(body: CoreExpr, ty: CoreType) -> CoreProgram {
    let mut types = std::collections::BTreeSet::new();
    let mut pending = vec![&ty];
    if let CoreExpr::Case { scrutinee_ty, .. } = &body {
        pending.push(scrutinee_ty);
    }
    while let Some(ty) = pending.pop() {
        match ty {
            CoreType::Adt(id, args) => {
                types.insert(*id);
                pending.extend(args);
            }
            CoreType::Fun(a, b) => {
                pending.push(a);
                pending.push(b);
            }
            CoreType::Vec(t)
            | CoreType::IntMap(t)
            | CoreType::Fiber(t)
            | CoreType::Chan(t)
            | CoreType::StrMap(t) => pending.push(t),
            _ => {}
        }
    }
    CoreProgram {
        types: prims::prelude_types(),
        defs: vec![CoreDef {
            id: DefId("test.value".into()),
            scheme: TypeScheme::mono(ty),
            body,
            deps: types.into_iter().map(|id| DepRef::Type { id }).collect(),
            span: span(),
        }],
    }
}
fn value_def(p: &mut CoreProgram) -> &mut CoreDef {
    p.defs.iter_mut().find(|d| d.id.0 == "test.value").unwrap()
}
fn reject(p: CoreProgram, reason: &str) {
    let err = verify(&p).expect_err("malformed Core must be rejected");
    assert_eq!(err.span, span());
    assert!(
        err.message.contains(reason),
        "expected {reason:?}, got {err}"
    );
}
#[test]
fn handle_heads_have_exactly_one_argument() {
    use gneiss::core::sexp;
    let mut core = program(lit(1), int());
    core.types.clear();
    let text = sexp::format_core(&core);
    for head in ["fiber", "chan"] {
        let missing = format!("({head})");
        let extra = format!("({head} (prim \"Int\") (prim \"Clock\"))");
        for (form, offending, reason) in [
            (&missing, missing.as_str(), "missing field"),
            (&extra, "(prim \"Clock\")", "unexpected field"),
        ] {
            let input = text.replace("(prim \"Int\")", form);
            let err = sexp::parse_core(7, &input).unwrap_err();
            let start = input.find(offending).unwrap();
            assert_eq!(err.span, Span::new(7, start, start + offending.len()));
            assert!(
                err.message.contains(&format!("{reason} in {head}")),
                "{err}"
            );
        }
    }
}

#[test]
fn concurrency_layouts_and_primitive_dependencies_are_exact() {
    for (name, id) in [
        ("fiber-await", prims::FIBER_ERROR),
        ("chan-send", prims::CHAN_ERROR),
        ("select", prims::SELECT_CASE),
        ("select", prims::SELECT_RESULT),
        ("with-env", prims::ENV),
    ] {
        let op = PrimOp(name.into());
        let scheme = prims::signature(&op).unwrap();
        let mut p = program(
            CoreExpr::Prim {
                op,
                ty_args: scheme.vars.iter().copied().map(CoreType::Var).collect(),
                span: span(),
            },
            scheme.body,
        );
        value_def(&mut p).scheme.vars = scheme.vars;
        verify(&p).unwrap();
        let mut forged = p.clone();
        let decl = forged.types.iter_mut().find(|decl| decl.id == id).unwrap();
        decl.span = span();
        decl.ctors
            .iter_mut()
            .find(|c| c.id.tag == 0)
            .unwrap()
            .fields
            .push(int());
        reject(forged, "invalid canonical prelude type layout");
        value_def(&mut p).deps.retain(|dep| dep != &DepRef::Type { id });
        reject(p, "undeclared Core type dependency");
        let mut extra = program(lit(1), int());
        value_def(&mut extra).deps.push(DepRef::Type { id });
        reject(extra, "unused Core type dependency");
    }
}

#[test]
fn handle_substitution_is_invariant_and_channel_allocation_is_expansive() {
    for (name, input) in [
        ("fiber-cancel", CoreType::Fiber(Box::new(int()))),
        ("chan-close", CoreType::Chan(Box::new(int()))),
    ] {
        reject(
            program(
                CoreExpr::Prim {
                    op: PrimOp(name.into()),
                    ty_args: vec![CoreType::Prim(PrimType::String)],
                    span: span(),
                },
                CoreType::fun(input, CoreType::Prim(PrimType::Unit)),
            ),
            "Core type mismatch",
        );
    }
    let var = TyVarId(23);
    let mut p = program(
        CoreExpr::App {
            func: Box::new(CoreExpr::Prim {
                op: PrimOp("chan-make".into()),
                ty_args: vec![CoreType::Var(var)],
                span: span(),
            }),
            arg: Box::new(lit(0)),
            span: span(),
        },
        CoreType::Chan(Box::new(CoreType::Var(var))),
    );
    value_def(&mut p).scheme.vars.push(var);
    reject(p, "polymorphic binding requires a non-expansive value");
}

#[test]
fn accepts_explicit_polymorphic_let() {
    let a = CoreType::Var(TyVarId(30));
    let p = program(
        CoreExpr::Let {
            id: LocalId(1),
            ty_params: vec![TyVarId(30)],
            val_ty: CoreType::fun(a.clone(), a.clone()),
            rhs: Box::new(CoreExpr::Lam {
                param: LocalId(2),
                param_ty: a,
                body: Box::new(CoreExpr::Local {
                    id: LocalId(2),
                    ty_args: vec![],
                    span: span(),
                }),
                span: span(),
            }),
            body: Box::new(CoreExpr::App {
                func: Box::new(CoreExpr::Local {
                    id: LocalId(1),
                    ty_args: vec![int()],
                    span: span(),
                }),
                arg: Box::new(lit(3)),
                span: span(),
            }),
            span: span(),
        },
        int(),
    );
    verify(&p).unwrap();
}
#[test]
fn n9_rejects_ill_typed_app() {
    reject(
        program(
            CoreExpr::App {
                func: Box::new(lit(1)),
                arg: Box::new(lit(2)),
                span: span(),
            },
            int(),
        ),
        "application of non-function",
    );
}
#[test]
fn n9_rejects_non_exhaustive_option() {
    reject(
        program(
            CoreExpr::Case {
                scrutinee: Box::new(CoreExpr::Ctor {
                    id: CtorId {
                        ty: prims::OPTION,
                        tag: 0,
                    },
                    ty_args: vec![int()],
                    span: span(),
                }),
                scrutinee_ty: CoreType::Adt(prims::OPTION, vec![int()]),
                result_ty: int(),
                arms: vec![CoreCaseArm::Ctor {
                    ctor: CtorId {
                        ty: prims::OPTION,
                        tag: 1,
                    },
                    binders: vec![(LocalId(2), int())],
                    body: lit(0),
                }],
                default: None,
                span: span(),
            },
            int(),
        ),
        "non-exhaustive Core Case",
    );
}
#[test]
fn n9_rejects_non_lambda_letrec() {
    reject(
        program(
            CoreExpr::LetRec {
                ty_params: vec![],
                bindings: vec![CoreRecBinding {
                    id: LocalId(0),
                    ty: CoreType::fun(int(), int()),
                    rhs: CoreExpr::App {
                        func: Box::new(CoreExpr::Prim {
                            op: PrimOp("+".into()),
                            ty_args: vec![],
                            span: span(),
                        }),
                        arg: Box::new(lit(1)),
                        span: span(),
                    },
                }],
                body: Box::new(lit(0)),
                span: span(),
            },
            int(),
        ),
        "LetRec requires a function type and syntactic Lam RHS",
    );
}
#[test]
fn rejects_wrong_constructor_field_type() {
    reject(
        program(
            CoreExpr::Case {
                scrutinee: Box::new(CoreExpr::Ctor {
                    id: CtorId {
                        ty: prims::OPTION,
                        tag: 0,
                    },
                    ty_args: vec![int()],
                    span: span(),
                }),
                scrutinee_ty: CoreType::Adt(prims::OPTION, vec![int()]),
                result_ty: int(),
                arms: vec![CoreCaseArm::Ctor {
                    ctor: CtorId {
                        ty: prims::OPTION,
                        tag: 1,
                    },
                    binders: vec![(LocalId(2), CoreType::Prim(PrimType::Bool))],
                    body: lit(0),
                }],
                default: Some(Box::new(lit(1))),
                span: span(),
            },
            int(),
        ),
        "Core type mismatch",
    );
}
#[test]
fn rejects_unbound_type_and_local() {
    reject(
        program(
            CoreExpr::Local {
                id: LocalId(3),
                ty_args: vec![],
                span: span(),
            },
            int(),
        ),
        "unbound Core local",
    );
    reject(
        program(
            CoreExpr::VecLit {
                elem_ty: CoreType::Var(TyVarId(5)),
                elems: vec![],
                span: span(),
            },
            CoreType::vec(CoreType::Var(TyVarId(5))),
        ),
        "unbound Core type variable",
    );
}
#[test]
fn rejects_missing_type_dependency() {
    let mut p = program(
        CoreExpr::Ctor {
            id: CtorId {
                ty: prims::OPTION,
                tag: 0,
            },
            ty_args: vec![int()],
            span: span(),
        },
        CoreType::Adt(prims::OPTION, vec![int()]),
    );
    p.defs[0].deps.clear();
    reject(p, "undeclared Core type dependency");
}
#[test]
fn rejects_missing_and_mismatched_global_dependency() {
    let mut p = program(lit(1), int());
    let mut target = p.defs[0].clone();
    target.id = DefId("test.other".into());
    p.defs.push(target.clone());
    p.defs[0].body = CoreExpr::Global {
        id: target.id.clone(),
        ty_args: vec![],
        span: span(),
    };
    reject(p.clone(), "undeclared Core global dependency");
    p.defs[0].deps.push(DepRef::Def {
        id: target.id,
        expected_scheme: TypeScheme::mono(CoreType::Prim(PrimType::Bool)),
    });
    reject(p, "mismatched or duplicate global dependency");
}
#[test]
fn rejects_type_parameter_escape() {
    let make = |arg: CoreType| {
        program(
            CoreExpr::Let {
                id: LocalId(1),
                ty_params: vec![TyVarId(9)],
                val_ty: CoreType::vec(CoreType::Var(TyVarId(9))),
                rhs: Box::new(CoreExpr::VecLit {
                    elem_ty: CoreType::Var(TyVarId(9)),
                    elems: vec![],
                    span: span(),
                }),
                // The whole expression returns Int in both versions. Only the illegal
                // type argument differs; no result-type mismatch can mask the escape.
                body: Box::new(CoreExpr::Let {
                    id: LocalId(2),
                    ty_params: vec![],
                    val_ty: CoreType::vec(arg.clone()),
                    rhs: Box::new(CoreExpr::Local {
                        id: LocalId(1),
                        ty_args: vec![arg],
                        span: span(),
                    }),
                    body: Box::new(lit(0)),
                    span: span(),
                }),
                span: span(),
            },
            int(),
        )
    };
    verify(&make(int())).unwrap();
    reject(
        make(CoreType::Var(TyVarId(9))),
        "Core Let type parameter escapes its scope",
    );
}

#[test]
fn all_primitive_signatures_have_unique_bound_variables() {
    for name in prims::NAMES {
        let op = PrimOp((*name).into());
        let scheme = prims::signature(&op).unwrap();
        let mut p = program(
            CoreExpr::Prim {
                op,
                ty_args: scheme.vars.iter().copied().map(CoreType::Var).collect(),
                span: span(),
            },
            scheme.body.clone(),
        );
        p.defs[0].scheme = scheme;
        verify(&p).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn rejects_forged_primitive_adt_layouts() {
    for id in [prims::OPTION, prims::RESULT, prims::PAIR] {
        let mut p = program(lit(0), int());
        let decl = p.types.iter_mut().find(|d| d.id == id).unwrap();
        decl.span = span();
        let ctor = decl
            .ctors
            .iter_mut()
            .find(|c| !c.fields.is_empty())
            .unwrap();
        ctor.fields[0] = CoreType::Prim(PrimType::Bool);
        reject(p, "invalid canonical prelude type layout");
    }
}

fn identity(param: u32, ty: CoreType) -> CoreExpr {
    CoreExpr::Lam {
        param: LocalId(param),
        param_ty: ty,
        body: Box::new(CoreExpr::Local {
            id: LocalId(param),
            ty_args: vec![],
            span: span(),
        }),
        span: span(),
    }
}
#[test]
fn accepts_polymorphic_letrec_and_instantiates_outside_group() {
    let a = CoreType::Var(TyVarId(40));
    let p = program(
        CoreExpr::LetRec {
            ty_params: vec![TyVarId(40)],
            bindings: vec![CoreRecBinding {
                id: LocalId(1),
                ty: CoreType::fun(a.clone(), a.clone()),
                rhs: CoreExpr::Lam {
                    param: LocalId(2),
                    param_ty: a,
                    body: Box::new(CoreExpr::If {
                        cond: Box::new(CoreExpr::Lit {
                            val: Literal::Bool(true),
                            span: span(),
                        }),
                        then_br: Box::new(CoreExpr::Local {
                            id: LocalId(2),
                            ty_args: vec![],
                            span: span(),
                        }),
                        else_br: Box::new(CoreExpr::App {
                            func: Box::new(CoreExpr::Local {
                                id: LocalId(1),
                                ty_args: vec![],
                                span: span(),
                            }),
                            arg: Box::new(CoreExpr::Local {
                                id: LocalId(2),
                                ty_args: vec![],
                                span: span(),
                            }),
                            span: span(),
                        }),
                        span: span(),
                    }),
                    span: span(),
                },
            }],
            body: Box::new(CoreExpr::App {
                func: Box::new(CoreExpr::Local {
                    id: LocalId(1),
                    ty_args: vec![int()],
                    span: span(),
                }),
                arg: Box::new(lit(42)),
                span: span(),
            }),
            span: span(),
        },
        int(),
    );
    verify(&p).unwrap();
}
#[test]
fn rejects_letrec_non_function_type_with_lambda_rhs() {
    reject(
        program(
            CoreExpr::LetRec {
                ty_params: vec![],
                bindings: vec![CoreRecBinding {
                    id: LocalId(1),
                    ty: int(),
                    rhs: identity(2, int()),
                }],
                body: Box::new(lit(0)),
                span: span(),
            },
            int(),
        ),
        "LetRec requires a function type and syntactic Lam RHS",
    );
}
#[test]
fn rejects_duplicate_type_and_definition_identities() {
    let mut p = program(lit(0), int());
    let mut duplicate = p.types[0].clone();
    duplicate.span = span();
    p.types.push(duplicate);
    reject(p, "duplicate Core TypeId");
    let mut p = program(lit(0), int());
    p.defs.push(p.defs[0].clone());
    reject(p, "duplicate Core DefId");
}
fn literal_case(value: Literal, arms: Vec<Literal>, default: bool) -> CoreProgram {
    program(
        CoreExpr::Case {
            scrutinee: Box::new(CoreExpr::Lit {
                val: value.clone(),
                span: span(),
            }),
            scrutinee_ty: value.ty(),
            result_ty: int(),
            arms: arms
                .into_iter()
                .map(|value| CoreCaseArm::Lit {
                    lit: value,
                    body: lit(0),
                })
                .collect(),
            default: default.then(|| Box::new(lit(0))),
            span: span(),
        },
        int(),
    )
}
#[test]
fn rejects_duplicate_case_literal_and_constructor_arms() {
    reject(
        literal_case(
            Literal::Bool(true),
            vec![Literal::Bool(true), Literal::Bool(true)],
            true,
        ),
        "duplicate Core literal arm",
    );
    let ctor = CtorId {
        ty: prims::OPTION,
        tag: 0,
    };
    let arm = CoreCaseArm::Ctor {
        ctor,
        binders: vec![],
        body: lit(0),
    };
    reject(
        program(
            CoreExpr::Case {
                scrutinee: Box::new(CoreExpr::Ctor {
                    id: ctor,
                    ty_args: vec![int()],
                    span: span(),
                }),
                scrutinee_ty: CoreType::Adt(prims::OPTION, vec![int()]),
                result_ty: int(),
                arms: vec![arm.clone(), arm],
                default: Some(Box::new(lit(0))),
                span: span(),
            },
            int(),
        ),
        "duplicate Core constructor arm",
    );
}
#[test]
fn rejects_infinite_literal_domains_without_default() {
    for value in [
        Literal::Int(1),
        Literal::Char('a'),
        Literal::String("x".into()),
    ] {
        verify(&literal_case(value.clone(), vec![value.clone()], true)).unwrap();
        reject(
            literal_case(value.clone(), vec![value], false),
            "non-exhaustive Core Case",
        );
    }
}
#[test]
fn rejects_boolean_case_missing_false() {
    reject(
        literal_case(Literal::Bool(true), vec![Literal::Bool(true)], false),
        "non-exhaustive Core Case",
    );
    verify(&literal_case(
        Literal::Bool(true),
        vec![Literal::Bool(true), Literal::Bool(false)],
        false,
    ))
    .unwrap();
}

#[test]
fn rejects_unused_and_duplicate_dependencies() {
    let mut p = program(lit(0), int());
    p.defs[0].deps.push(DepRef::Type { id: prims::OPTION });
    reject(p.clone(), "unused Core type dependency");
    p.defs[0].deps.push(DepRef::Type { id: prims::OPTION });
    reject(p, "duplicate type dependency");

    let mut p = program(lit(0), int());
    let mut target = p.defs[0].clone();
    target.id = DefId("test.target".into());
    p.defs[0].deps.push(DepRef::Def {
        id: target.id.clone(),
        expected_scheme: target.scheme.clone(),
    });
    p.defs.push(target);
    reject(p.clone(), "unused Core global dependency");
    let duplicate = p.defs[0].deps[0].clone();
    p.defs[0].deps.push(duplicate);
    reject(p, "duplicate global dependency");
}

#[test]
fn rejects_top_level_non_function_cycles() {
    for count in [1, 2] {
        let mut p = program(lit(0), int());
        p.defs = (0..count)
            .map(|i| CoreDef {
                id: DefId(format!("test.value{i}")),
                scheme: TypeScheme::mono(int()),
                body: CoreExpr::Global {
                    id: DefId(format!("test.value{}", (i + 1) % count)),
                    ty_args: vec![],
                    span: span(),
                },
                deps: vec![DepRef::Def {
                    id: DefId(format!("test.value{}", (i + 1) % count)),
                    expected_scheme: TypeScheme::mono(int()),
                }],
                span: span(),
            })
            .collect();
        reject(p, "recursive cycle requires a syntactic Lam body");
    }
}

#[test]
fn rejects_hostile_type_and_expression_depth_before_recursive_operations() {
    let mut ty = int();
    for _ in 0..32_000 {
        ty = CoreType::vec(ty);
    }
    let mut p = program(lit(0), ty);
    let err = verify(&p).unwrap_err();
    assert!(err.message.contains("nesting depth limit exceeded"));
    assert_eq!(err.span, span());
    // The caller owns malformed IR; dismantle it iteratively as well.
    let mut ty = std::mem::replace(&mut p.defs[0].scheme.body, int());
    while let CoreType::Vec(inner) = ty {
        ty = *inner;
    }

    let mut body = lit(0);
    for _ in 0..32_000 {
        body = CoreExpr::If {
            cond: Box::new(CoreExpr::Lit {
                val: Literal::Bool(true),
                span: span(),
            }),
            then_br: Box::new(body),
            else_br: Box::new(lit(0)),
            span: span(),
        };
    }
    let mut p = program(body, int());
    let err = verify(&p).unwrap_err();
    assert!(err.message.contains("nesting depth limit exceeded"));
    assert_eq!(err.span, span());
    let mut body = std::mem::replace(&mut p.defs[0].body, lit(0));
    while let CoreExpr::If { then_br, .. } = body {
        body = *then_br;
    }
}

#[test]
fn accepts_type_and_expression_at_depth_limit() {
    let mut ty = int();
    for _ in 1..MAX_CORE_DEPTH {
        ty = CoreType::vec(ty);
    }
    let mut p = program(lit(0), int());
    p.defs[0].scheme = TypeScheme::mono(CoreType::fun(ty.clone(), ty.clone()));
    p.defs[0].body = identity(0, ty);
    // The function wrapper itself puts this scheme one past the boundary.
    reject(p, "nesting depth limit exceeded");

    let mut body = lit(0);
    for _ in 1..MAX_CORE_DEPTH {
        body = CoreExpr::If {
            cond: Box::new(CoreExpr::Lit {
                val: Literal::Bool(true),
                span: span(),
            }),
            then_br: Box::new(body),
            else_br: Box::new(lit(0)),
            span: span(),
        };
    }
    verify(&program(body, int())).unwrap();
}

#[test]
fn rejects_generated_types_exceeding_depth_limit() {
    // Flat constructor metadata must be bounded before building a function chain.
    let id = TypeId(999);
    let ctor = CtorId { ty: id, tag: 0 };
    let mut p = program(
        CoreExpr::Ctor {
            id: ctor,
            ty_args: vec![],
            span: span(),
        },
        int(),
    );
    p.types.push(CoreTypeDecl {
        id,
        name: "Wide".into(),
        params: vec![],
        span: span(),
        ctors: vec![CoreCtorDecl {
            id: ctor,
            name: "Wide".into(),
            fields: vec![int(); 32_000],
        }],
    });
    p.defs[0].deps.push(DepRef::Type { id });
    reject(p, "nesting depth limit exceeded");

    let mut ty = int();
    for _ in 1..MAX_CORE_DEPTH {
        ty = CoreType::vec(ty);
    }
    reject(
        program(
            CoreExpr::VecLit {
                elem_ty: ty.clone(),
                elems: vec![],
                span: span(),
            },
            int(),
        ),
        "nesting depth limit exceeded",
    );
    reject(
        program(identity(0, ty), int()),
        "nesting depth limit exceeded",
    );

    // Individually bounded generic scheme and argument can substitute to an
    // over-deep type. Reject before cloning that substituted recursive value.
    let var = TyVarId(0);
    let mut body = CoreType::Var(var);
    let mut arg = int();
    for _ in 0..MAX_CORE_DEPTH / 2 {
        body = CoreType::vec(body);
        arg = CoreType::vec(arg);
    }
    let mut target = program(lit(0), body).defs.remove(0);
    target.id = DefId("test.generic".into());
    target.scheme.vars.push(var);
    let mut p = program(
        CoreExpr::Global {
            id: target.id.clone(),
            ty_args: vec![arg],
            span: span(),
        },
        int(),
    );
    p.defs[0].deps.push(DepRef::Def {
        id: target.id.clone(),
        expected_scheme: target.scheme.clone(),
    });
    p.defs.push(target);
    reject(p, "nesting depth limit exceeded");
}

#[test]
fn rejects_polymorphic_expansive_let_and_def_and_accepts_non_expansive_values() {
    let var = TyVarId(0);
    let vec_a = CoreType::vec(CoreType::Var(var));
    let id_scheme = TypeScheme {
        vars: vec![var],
        body: CoreType::fun(CoreType::Var(var), CoreType::Var(var)),
    };
    let id_def = CoreDef {
        id: DefId("test.id".into()),
        scheme: id_scheme.clone(),
        body: identity(1, CoreType::Var(var)),
        deps: vec![],
        span: span(),
    };
    let expansive_rhs = CoreExpr::App {
        func: Box::new(CoreExpr::Global {
            id: id_def.id.clone(),
            ty_args: vec![vec_a.clone()],
            span: span(),
        }),
        arg: Box::new(CoreExpr::VecLit {
            elem_ty: CoreType::Var(var),
            elems: vec![],
            span: span(),
        }),
        span: span(),
    };

    // Hostile polymorphic Let with expansive RHS.
    let mut bad_let = program(
        CoreExpr::Let {
            id: LocalId(2),
            ty_params: vec![var],
            val_ty: vec_a.clone(),
            rhs: Box::new(expansive_rhs.clone()),
            body: Box::new(lit(0)),
            span: span(),
        },
        int(),
    );
    bad_let.defs[0].deps.push(DepRef::Def {
        id: id_def.id.clone(),
        expected_scheme: id_scheme.clone(),
    });
    bad_let.defs.push(id_def.clone());
    reject(
        bad_let,
        "polymorphic binding requires a non-expansive value",
    );

    // Hostile polymorphic top-level CoreDef with expansive RHS.
    let bad_def = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![
            id_def.clone(),
            CoreDef {
                id: DefId("test.bad".into()),
                scheme: TypeScheme {
                    vars: vec![var],
                    body: vec_a.clone(),
                },
                body: expansive_rhs,
                deps: vec![DepRef::Def {
                    id: id_def.id.clone(),
                    expected_scheme: id_scheme,
                }],
                span: span(),
            },
        ],
    };
    reject(
        bad_def,
        "polymorphic binding requires a non-expansive value",
    );

    // Positive: constructor application of non-expansive values stays polymorphic.
    let some_ctor = CtorId {
        ty: prims::OPTION,
        tag: 1,
    };
    let opt_vec = CoreType::Adt(prims::OPTION, vec![vec_a.clone()]);
    let good_let = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![CoreDef {
            id: DefId("test.good".into()),
            scheme: TypeScheme::mono(int()),
            body: CoreExpr::Let {
                id: LocalId(2),
                ty_params: vec![var],
                val_ty: opt_vec,
                rhs: Box::new(CoreExpr::App {
                    func: Box::new(CoreExpr::Ctor {
                        id: some_ctor,
                        ty_args: vec![vec_a],
                        span: span(),
                    }),
                    arg: Box::new(CoreExpr::VecLit {
                        elem_ty: CoreType::Var(var),
                        elems: vec![],
                        span: span(),
                    }),
                    span: span(),
                }),
                body: Box::new(lit(0)),
                span: span(),
            },
            deps: vec![DepRef::Type { id: prims::OPTION }],
            span: span(),
        }],
    };
    verify(&good_let).expect("constructor application of values is non-expansive");
}

#[test]
fn verify_def_enforces_same_trust_boundary_as_full_verify() {
    let base = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![CoreDef {
            id: DefId("base.x".into()),
            scheme: TypeScheme::mono(int()),
            body: lit(1),
            deps: vec![],
            span: span(),
        }],
    };
    verify(&base).unwrap();

    // Duplicate DefId rejected with exact span and reason.
    let dup_span = Span::new(1, 2, 6);
    let dup = CoreDef {
        id: DefId("base.x".into()),
        scheme: TypeScheme::mono(int()),
        body: lit(2),
        deps: vec![],
        span: dup_span,
    };
    let err = gneiss::core::verify::verify_def(&base, &dup).unwrap_err();
    assert!(
        err.message.contains("duplicate Core DefId"),
        "{}",
        err.message
    );
    assert_eq!(err.span, dup_span);

    // Self-referential non-Lam rejected.
    let cyc_span = Span::new(1, 10, 15);
    let cyc = CoreDef {
        id: DefId("base.loop".into()),
        scheme: TypeScheme::mono(int()),
        body: CoreExpr::Global {
            id: DefId("base.loop".into()),
            ty_args: vec![],
            span: cyc_span,
        },
        deps: vec![DepRef::Def {
            id: DefId("base.loop".into()),
            expected_scheme: TypeScheme::mono(int()),
        }],
        span: cyc_span,
    };
    let err = gneiss::core::verify::verify_def(&base, &cyc).unwrap_err();
    assert!(
        err.message
            .contains("cyclic Core top-level definition must be a Lam"),
        "{}",
        err.message
    );
    assert_eq!(err.span, cyc_span);

    // Valid def referencing base.x succeeds.
    let ok_def = CoreDef {
        id: DefId("base.y".into()),
        scheme: TypeScheme::mono(int()),
        body: CoreExpr::Global {
            id: DefId("base.x".into()),
            ty_args: vec![],
            span: span(),
        },
        deps: vec![DepRef::Def {
            id: DefId("base.x".into()),
            expected_scheme: TypeScheme::mono(int()),
        }],
        span: span(),
    };
    gneiss::core::verify::verify_def(&base, &ok_def).unwrap();
}

// --- verify_delta: FR-N3 trust-boundary coverage -----------------------------

fn mono_int() -> TypeScheme {
    TypeScheme::mono(int())
}
fn global(id: &str, span: Span) -> CoreExpr {
    CoreExpr::Global {
        id: DefId(id.into()),
        ty_args: vec![],
        span,
    }
}
fn empty_base() -> CoreProgram {
    CoreProgram {
        types: prims::prelude_types(),
        defs: vec![],
    }
}
fn merged(base: &CoreProgram, delta: &[CoreDef]) -> CoreProgram {
    let mut defs: Vec<CoreDef> = base
        .defs
        .iter()
        .filter(|base_def| !delta.iter().any(|edit| edit.id == base_def.id))
        .cloned()
        .collect();
    defs.extend_from_slice(delta);
    CoreProgram {
        types: base.types.clone(),
        defs,
    }
}

#[test]
fn verify_delta_empty_delta_is_ok() {
    verify_delta(&empty_base(), &[]).unwrap();
}

#[test]
fn verify_delta_accepts_alpha_renamed_single_function_replacement() {
    let base_var = TyVarId(7);
    let base = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![CoreDef {
            id: DefId("test.id".into()),
            scheme: TypeScheme {
                vars: vec![base_var],
                body: CoreType::fun(CoreType::Var(base_var), CoreType::Var(base_var)),
            },
            body: identity(1, CoreType::Var(base_var)),
            deps: vec![],
            span: span(),
        }],
    };
    verify(&base).unwrap();

    let delta_var = TyVarId(9);
    let delta = CoreDef {
        id: DefId("test.id".into()),
        scheme: TypeScheme {
            vars: vec![delta_var],
            body: CoreType::fun(CoreType::Var(delta_var), CoreType::Var(delta_var)),
        },
        body: identity(2, CoreType::Var(delta_var)),
        deps: vec![],
        span: Span::new(2, 30, 60),
    };
    verify_delta(&base, std::slice::from_ref(&delta)).unwrap();
    verify(&merged(&base, &[delta])).expect("full verifier must agree with the delta path");
}

#[test]
fn verify_delta_rejects_alpha_rename_referenced_by_unchanged_base_def() {
    // `f : forall [7]. 7 -> 7` is referenced by an unchanged base `g` whose
    // `expected_scheme` records the exact `TyVarId(7)`. A delta that
    // alpha-renames `f` to `forall [9]. 9 -> 9` must be rejected: full
    // `verify(base ∪ delta)` rejects the stale `expected_scheme` in `g`, so the
    // delta path must reject it too rather than accepting a positional rename.
    let f_var = TyVarId(7);
    let f_scheme = TypeScheme {
        vars: vec![f_var],
        body: CoreType::fun(CoreType::Var(f_var), CoreType::Var(f_var)),
    };
    let f = CoreDef {
        id: DefId("test.f".into()),
        scheme: f_scheme.clone(),
        body: identity(1, CoreType::Var(f_var)),
        deps: vec![],
        span: span(),
    };
    let g = CoreDef {
        id: DefId("test.g".into()),
        scheme: TypeScheme::mono(CoreType::fun(int(), int())),
        body: CoreExpr::Lam {
            param: LocalId(0),
            param_ty: int(),
            body: Box::new(CoreExpr::App {
                func: Box::new(CoreExpr::Global {
                    id: DefId("test.f".into()),
                    ty_args: vec![int()],
                    span: span(),
                }),
                arg: Box::new(CoreExpr::Local {
                    id: LocalId(0),
                    ty_args: vec![],
                    span: span(),
                }),
                span: span(),
            }),
            span: span(),
        },
        deps: vec![DepRef::Def {
            id: DefId("test.f".into()),
            expected_scheme: f_scheme.clone(),
        }],
        span: span(),
    };
    let base = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![f, g],
    };
    verify(&base).unwrap();

    let delta_var = TyVarId(9);
    let delta_span = Span::new(2, 30, 60);
    let delta = CoreDef {
        id: DefId("test.f".into()),
        scheme: TypeScheme {
            vars: vec![delta_var],
            body: CoreType::fun(CoreType::Var(delta_var), CoreType::Var(delta_var)),
        },
        body: identity(2, CoreType::Var(delta_var)),
        deps: vec![],
        span: delta_span,
    };
    let err = verify_delta(&base, std::slice::from_ref(&delta)).unwrap_err();
    assert_eq!(err.span, delta_span);
    assert!(
        err.message.contains("delta definition scheme mismatch"),
        "{}",
        err.message
    );
    // Full verification of base ∪ delta rejects for the same underlying reason.
    let full = verify(&merged(&base, &[delta])).unwrap_err();
    assert!(
        full.message
            .contains("mismatched or duplicate global dependency"),
        "{}",
        full.message
    );
}

#[test]
fn verify_delta_rejects_positional_quantifier_reordering() {
    // `Global.ty_args` zips positionally with `scheme.vars`, so swapping the
    // binder list changes the instantiated type: `forall [0, 1]. 0 -> 1 -> 0`
    // is not interchangeable with `forall [1, 0]. 0 -> 1 -> 0`.
    let scheme = |vars: [TyVarId; 2]| TypeScheme {
        vars: vars.to_vec(),
        body: CoreType::fun(
            CoreType::Var(TyVarId(0)),
            CoreType::fun(CoreType::Var(TyVarId(1)), CoreType::Var(TyVarId(0))),
        ),
    };
    let body = |span: Span| CoreExpr::Lam {
        param: LocalId(0),
        param_ty: CoreType::Var(TyVarId(0)),
        body: Box::new(CoreExpr::Lam {
            param: LocalId(1),
            param_ty: CoreType::Var(TyVarId(1)),
            body: Box::new(CoreExpr::Local {
                id: LocalId(0),
                ty_args: vec![],
                span,
            }),
            span,
        }),
        span,
    };
    let base = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![CoreDef {
            id: DefId("test.reorder".into()),
            scheme: scheme([TyVarId(0), TyVarId(1)]),
            body: body(span()),
            deps: vec![],
            span: span(),
        }],
    };
    verify(&base).unwrap();

    let def_span = Span::new(9, 5, 45);
    let delta = CoreDef {
        id: DefId("test.reorder".into()),
        scheme: scheme([TyVarId(1), TyVarId(0)]),
        body: body(def_span),
        deps: vec![],
        span: def_span,
    };
    let err = verify_delta(&base, std::slice::from_ref(&delta)).unwrap_err();
    assert_eq!(err.span, def_span);
    assert!(
        err.message.contains("delta definition scheme mismatch"),
        "{}",
        err.message
    );
}

#[test]
fn verify_delta_accepts_mutually_recursive_scc_replacement() {
    let fun_ty = CoreType::fun(int(), int());
    let f = DefId("test.f".into());
    let g = DefId("test.g".into());
    let mutual = |self_id: &DefId, target: &DefId, param: u32, span: Span| CoreDef {
        id: self_id.clone(),
        scheme: TypeScheme::mono(fun_ty.clone()),
        body: CoreExpr::Lam {
            param: LocalId(param),
            param_ty: int(),
            body: Box::new(CoreExpr::App {
                func: Box::new(global(&target.0, span)),
                arg: Box::new(CoreExpr::Local {
                    id: LocalId(param),
                    ty_args: vec![],
                    span,
                }),
                span,
            }),
            span,
        },
        deps: vec![DepRef::Def {
            id: target.clone(),
            expected_scheme: TypeScheme::mono(fun_ty.clone()),
        }],
        span,
    };
    let base = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![mutual(&f, &g, 0, span()), mutual(&g, &f, 1, span())],
    };
    verify(&base).unwrap();

    let delta = [
        mutual(&f, &g, 5, Span::new(3, 1, 20)),
        mutual(&g, &f, 6, Span::new(3, 30, 50)),
    ];
    verify_delta(&base, &delta).unwrap();
    verify(&merged(&base, &delta)).expect("full verifier must agree with the delta path");
}

#[test]
fn verify_delta_accepts_fresh_unit_to_bool_def() {
    let base = empty_base();
    verify(&base).unwrap();
    let test_def = CoreDef {
        id: DefId("test.$test.ready".into()),
        scheme: TypeScheme::mono(CoreType::fun(
            CoreType::Prim(PrimType::Unit),
            CoreType::Prim(PrimType::Bool),
        )),
        body: CoreExpr::Lam {
            param: LocalId(0),
            param_ty: CoreType::Prim(PrimType::Unit),
            body: Box::new(CoreExpr::Lit {
                val: Literal::Bool(true),
                span: Span::new(4, 5, 9),
            }),
            span: Span::new(4, 1, 40),
        },
        deps: vec![],
        span: Span::new(4, 1, 40),
    };
    verify_delta(&base, std::slice::from_ref(&test_def)).unwrap();
    verify(&merged(&base, &[test_def])).expect("full verifier must agree with the delta path");
}

#[test]
fn verify_delta_rejects_scheme_mismatch_against_base() {
    let base = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![CoreDef {
            id: DefId("test.x".into()),
            scheme: mono_int(),
            body: lit(1),
            deps: vec![],
            span: span(),
        }],
    };
    verify(&base).unwrap();
    let def_span = Span::new(5, 10, 20);
    let delta = CoreDef {
        id: DefId("test.x".into()),
        scheme: TypeScheme::mono(CoreType::Prim(PrimType::Bool)),
        body: CoreExpr::Lit {
            val: Literal::Bool(true),
            span: def_span,
        },
        deps: vec![],
        span: def_span,
    };
    let err = verify_delta(&base, std::slice::from_ref(&delta)).unwrap_err();
    assert!(
        err.message.contains("delta definition scheme mismatch"),
        "{}",
        err.message
    );
    assert_eq!(err.span, def_span);
}

#[test]
fn verify_delta_rejects_unused_global_and_type_deps() {
    let base = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![CoreDef {
            id: DefId("test.x".into()),
            scheme: mono_int(),
            body: lit(1),
            deps: vec![],
            span: span(),
        }],
    };
    let global_span = Span::new(6, 1, 10);
    let unused_global = CoreDef {
        id: DefId("test.y".into()),
        scheme: mono_int(),
        body: lit(2),
        deps: vec![DepRef::Def {
            id: DefId("test.x".into()),
            expected_scheme: mono_int(),
        }],
        span: global_span,
    };
    let err = verify_delta(&base, std::slice::from_ref(&unused_global)).unwrap_err();
    assert!(
        err.message.contains("unused Core global dependency"),
        "{}",
        err.message
    );
    assert_eq!(err.span, global_span);

    let type_span = Span::new(6, 20, 30);
    let unused_type = CoreDef {
        id: DefId("test.z".into()),
        scheme: mono_int(),
        body: lit(3),
        deps: vec![DepRef::Type { id: prims::OPTION }],
        span: type_span,
    };
    let err = verify_delta(&base, std::slice::from_ref(&unused_type)).unwrap_err();
    assert!(
        err.message.contains("unused Core type dependency"),
        "{}",
        err.message
    );
    assert_eq!(err.span, type_span);
}

#[test]
fn verify_delta_rejects_undeclared_global_and_type_deps() {
    let base = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![CoreDef {
            id: DefId("test.x".into()),
            scheme: mono_int(),
            body: lit(1),
            deps: vec![],
            span: span(),
        }],
    };
    let reference_span = Span::new(7, 10, 20);
    let undeclared_global = CoreDef {
        id: DefId("test.y".into()),
        scheme: mono_int(),
        body: global("test.x", reference_span),
        deps: vec![],
        span: Span::new(7, 1, 30),
    };
    let err = verify_delta(&base, std::slice::from_ref(&undeclared_global)).unwrap_err();
    assert!(
        err.message.contains("undeclared Core global dependency"),
        "{}",
        err.message
    );
    assert_eq!(err.span, reference_span);

    let def_span = Span::new(7, 40, 60);
    let undeclared_type = CoreDef {
        id: DefId("test.z".into()),
        scheme: TypeScheme::mono(CoreType::Adt(prims::OPTION, vec![int()])),
        body: lit(0),
        deps: vec![],
        span: def_span,
    };
    let err = verify_delta(&base, std::slice::from_ref(&undeclared_type)).unwrap_err();
    assert!(
        err.message.contains("undeclared Core type dependency"),
        "{}",
        err.message
    );
    assert_eq!(err.span, def_span);
}

#[test]
fn verify_delta_rejects_escaping_and_unbound_type_vars() {
    let base = empty_base();
    let var = TyVarId(21);
    let escape_span = Span::new(8, 50, 60);
    let escaping = CoreDef {
        id: DefId("test.escape".into()),
        scheme: mono_int(),
        body: CoreExpr::Let {
            id: LocalId(1),
            ty_params: vec![var],
            val_ty: CoreType::vec(CoreType::Var(var)),
            rhs: Box::new(CoreExpr::VecLit {
                elem_ty: CoreType::Var(var),
                elems: vec![],
                span: Span::new(8, 1, 5),
            }),
            body: Box::new(CoreExpr::Let {
                id: LocalId(2),
                ty_params: vec![],
                val_ty: int(),
                rhs: Box::new(CoreExpr::Local {
                    id: LocalId(1),
                    ty_args: vec![CoreType::Var(var)],
                    span: escape_span,
                }),
                body: Box::new(lit(0)),
                span: span(),
            }),
            span: span(),
        },
        deps: vec![],
        span: Span::new(8, 1, 80),
    };
    let err = verify_delta(&base, std::slice::from_ref(&escaping)).unwrap_err();
    assert!(
        err.message
            .contains("Core Let type parameter escapes its scope"),
        "{}",
        err.message
    );
    assert_eq!(err.span, escape_span);

    let unbound_span = Span::new(8, 90, 100);
    let unbound = CoreDef {
        id: DefId("test.unbound".into()),
        scheme: mono_int(),
        body: CoreExpr::VecLit {
            elem_ty: CoreType::Var(TyVarId(5)),
            elems: vec![],
            span: unbound_span,
        },
        deps: vec![],
        span: Span::new(8, 85, 110),
    };
    let err = verify_delta(&base, std::slice::from_ref(&unbound)).unwrap_err();
    assert!(
        err.message.contains("unbound Core type variable"),
        "{}",
        err.message
    );
    assert_eq!(err.span, unbound_span);
}

#[test]
fn verify_delta_rejects_non_lam_letrec() {
    let letrec_span = Span::new(9, 10, 40);
    let def = CoreDef {
        id: DefId("test.letrec".into()),
        scheme: mono_int(),
        body: CoreExpr::LetRec {
            ty_params: vec![],
            bindings: vec![CoreRecBinding {
                id: LocalId(0),
                ty: CoreType::fun(int(), int()),
                rhs: CoreExpr::App {
                    func: Box::new(CoreExpr::Prim {
                        op: PrimOp("+".into()),
                        ty_args: vec![],
                        span: span(),
                    }),
                    arg: Box::new(lit(1)),
                    span: span(),
                },
            }],
            body: Box::new(lit(0)),
            span: letrec_span,
        },
        deps: vec![],
        span: Span::new(9, 1, 50),
    };
    let err = verify_delta(&empty_base(), std::slice::from_ref(&def)).unwrap_err();
    assert!(
        err.message
            .contains("Core LetRec requires a function type and syntactic Lam RHS"),
        "{}",
        err.message
    );
    assert_eq!(err.span, letrec_span);
}

#[test]
fn verify_delta_rejects_non_function_cycles_inside_delta() {
    let a = DefId("test.a".into());
    let b = DefId("test.b".into());
    let a_span = Span::new(10, 1, 10);
    let b_span = Span::new(10, 20, 30);
    let cycle_def = |self_id: &DefId, target: &DefId, span: Span| CoreDef {
        id: self_id.clone(),
        scheme: mono_int(),
        body: global(&target.0, span),
        deps: vec![DepRef::Def {
            id: target.clone(),
            expected_scheme: mono_int(),
        }],
        span,
    };
    let pair = [cycle_def(&a, &b, a_span), cycle_def(&b, &a, b_span)];
    let err = verify_delta(&empty_base(), &pair).unwrap_err();
    assert!(
        err.message
            .contains("cyclic Core top-level definition must be a Lam"),
        "{}",
        err.message
    );
    assert_eq!(err.span, a_span);

    let c = DefId("test.c".into());
    let c_span = Span::new(10, 40, 50);
    let self_cycle = [cycle_def(&c, &c, c_span)];
    let err = verify_delta(&empty_base(), &self_cycle).unwrap_err();
    assert!(
        err.message
            .contains("cyclic Core top-level definition must be a Lam"),
        "{}",
        err.message
    );
    assert_eq!(err.span, c_span);
}

#[test]
fn verify_delta_rejects_cycle_reaching_through_base() {
    // base: f = \x. x, g = f 3. g (non-Lam) depends on f; f is a free constant
    // function. Replacing f with \x. g closes f -> g -> f: a non-function cycle
    // that the delta-local graph alone cannot see.
    let fun_ty = CoreType::fun(int(), int());
    let f = DefId("test.f".into());
    let g = DefId("test.g".into());
    let base = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![
            CoreDef {
                id: f.clone(),
                scheme: TypeScheme::mono(fun_ty.clone()),
                body: identity(0, int()),
                deps: vec![],
                span: span(),
            },
            CoreDef {
                id: g.clone(),
                scheme: mono_int(),
                body: CoreExpr::App {
                    func: Box::new(global("test.f", span())),
                    arg: Box::new(lit(3)),
                    span: span(),
                },
                deps: vec![DepRef::Def {
                    id: f.clone(),
                    expected_scheme: TypeScheme::mono(fun_ty.clone()),
                }],
                span: span(),
            },
        ],
    };
    verify(&base).unwrap();

    let edit_span = Span::new(11, 1, 40);
    let replacement = CoreDef {
        id: f.clone(),
        scheme: TypeScheme::mono(fun_ty.clone()),
        body: CoreExpr::Lam {
            param: LocalId(0),
            param_ty: int(),
            body: Box::new(global("test.g", Span::new(11, 10, 20))),
            span: edit_span,
        },
        deps: vec![DepRef::Def {
            id: g,
            expected_scheme: mono_int(),
        }],
        span: edit_span,
    };
    let err = verify_delta(&base, std::slice::from_ref(&replacement)).unwrap_err();
    assert!(
        err.message
            .contains("cyclic Core top-level definition must be a Lam"),
        "{}",
        err.message
    );
    assert_eq!(err.span, edit_span);
}

#[test]
fn verify_delta_rejects_duplicate_def_id() {
    let first_span = Span::new(12, 1, 10);
    let duplicate_span = Span::new(12, 20, 30);
    let first = CoreDef {
        id: DefId("test.dup".into()),
        scheme: mono_int(),
        body: lit(1),
        deps: vec![],
        span: first_span,
    };
    let duplicate = CoreDef {
        id: DefId("test.dup".into()),
        scheme: mono_int(),
        body: lit(2),
        deps: vec![],
        span: duplicate_span,
    };
    let err = verify_delta(&empty_base(), &[first, duplicate]).unwrap_err();
    assert!(
        err.message.contains("duplicate Core DefId"),
        "{}",
        err.message
    );
    assert_eq!(err.span, duplicate_span);
}

#[test]
fn verify_delta_rejects_wrong_expected_scheme() {
    let base = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![CoreDef {
            id: DefId("test.x".into()),
            scheme: mono_int(),
            body: lit(1),
            deps: vec![],
            span: span(),
        }],
    };
    let def_span = Span::new(13, 1, 20);
    let bad = CoreDef {
        id: DefId("test.y".into()),
        scheme: mono_int(),
        body: global("test.x", Span::new(13, 5, 15)),
        deps: vec![DepRef::Def {
            id: DefId("test.x".into()),
            expected_scheme: TypeScheme::mono(CoreType::Prim(PrimType::Bool)),
        }],
        span: def_span,
    };
    let err = verify_delta(&base, std::slice::from_ref(&bad)).unwrap_err();
    assert!(
        err.message
            .contains("mismatched or duplicate global dependency"),
        "{}",
        err.message
    );
    assert_eq!(err.span, def_span);
}

#[test]
fn verify_delta_rejects_excessive_nesting_depth() {
    let mut deep = int();
    for _ in 0..(MAX_CORE_DEPTH + 8) {
        deep = CoreType::vec(deep);
    }
    let def_span = Span::new(14, 1, 20);
    let mut def = CoreDef {
        id: DefId("test.deep".into()),
        scheme: TypeScheme::mono(deep),
        body: lit(0),
        deps: vec![],
        span: def_span,
    };
    let err = verify_delta(&empty_base(), std::slice::from_ref(&def)).unwrap_err();
    assert!(
        err.message.contains("Core nesting depth limit exceeded"),
        "{}",
        err.message
    );
    assert_eq!(err.span, def_span);
    // Tear the hostile type down iteratively so the test harness never recurses.
    let mut deep = std::mem::replace(&mut def.scheme.body, int());
    while let CoreType::Vec(inner) = deep {
        deep = *inner;
    }
}
