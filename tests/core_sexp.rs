use gneiss::{
    core::{
        ir::*,
        sexp::{format_core, parse_core, MAX_CORE_SYNTAX_DEPTH},
        verify::verify,
    },
    resolve,
    span::Span,
    syntax::lexer,
    types::infer,
    vm::prims::{self, PrimOp},
};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

fn round_trip(core: &CoreProgram) -> String {
    let text = format_core(core);
    assert!(text.ends_with('\n'));
    assert!(!text.ends_with("\n\n"));
    lexer::read(0, &text).expect("canonical Core is native Gneiss lexical syntax");
    let parsed = parse_core(0, &text).unwrap();
    assert_eq!(&parsed, core);
    assert_eq!(format_core(&parsed), text);
    text
}

#[test]
fn s2_p1_all_stage_zero_positive_fixtures_round_trip() {
    for source in [
        include_str!("fixtures/positive/p1.gneiss"),
        include_str!("fixtures/positive/p2.gneiss"),
        include_str!("fixtures/positive/p3.gneiss"),
        include_str!("fixtures/positive/p4.gneiss"),
        include_str!("fixtures/positive/p5.gneiss"),
        include_str!("fixtures/positive/p6.gneiss"),
    ] {
        let core = infer::infer(&resolve::resolve_source(source).unwrap()).unwrap();
        verify(&core).unwrap();
        let text = round_trip(&core);
        verify(&parse_core(0, &text).unwrap()).unwrap();
    }
}

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-core-sexp-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn s2_p1_multi_module_program_preserves_file_spans_and_definition_order() {
    let dir = Temp::new();
    fs::write(
        dir.0.join("dependency.gneiss"),
        "(module dependency) (export answer) (define answer 40)",
    )
    .unwrap();
    let entry = dir.0.join("entry.gneiss");
    fs::write(
        &entry,
        "(module entry) (import dependency [answer]) (define (main args) (+ answer 2))",
    )
    .unwrap();
    let core = infer::infer(&resolve::load(&entry).unwrap()).unwrap();
    verify(&core).unwrap();
    assert!(core.defs.iter().any(|def| def.span.file_id != 0));
    verify(&parse_core(0, &round_trip(&core)).unwrap()).unwrap();
}

fn span() -> Span {
    Span::new(7, 11, 29)
}
fn int() -> CoreType {
    CoreType::Prim(PrimType::Int)
}
fn lit(value: i64) -> CoreExpr {
    CoreExpr::Lit {
        val: Literal::Int(value),
        span: span(),
    }
}

#[test]
fn s2_p2_high_bit_type_id_round_trips_and_verifies() {
    let id = TypeId(0xfedc_ba98_7654_3210);
    let ctor = CtorId { ty: id, tag: 0 };
    let mut types = prims::prelude_types();
    types.push(CoreTypeDecl {
        id,
        name: "HighBit".into(),
        params: vec![],
        ctors: vec![CoreCtorDecl {
            id: ctor,
            name: "High".into(),
            fields: vec![],
        }],
        span: span(),
    });
    let core = CoreProgram {
        types,
        defs: vec![CoreDef {
            id: DefId("high.value".into()),
            scheme: TypeScheme::mono(CoreType::Adt(id, vec![])),
            body: CoreExpr::Ctor {
                id: ctor,
                ty_args: vec![],
                span: span(),
            },
            deps: vec![DepRef::Type { id }],
            span: span(),
        }],
    };
    verify(&core).unwrap();
    let text = round_trip(&core);
    assert!(text.contains("\"fedcba9876543210\""));
    verify(&parse_core(0, &text).unwrap()).unwrap();
}

#[test]
fn s2_p2_native_literals_and_string_names_round_trip_losslessly() {
    let mut values = vec![
        Literal::Int(i64::MIN),
        Literal::Int(i64::MAX),
        Literal::Bool(true),
        Literal::Bool(false),
        Literal::Unit,
    ];
    values.extend(
        [
            ' ', '\n', '\t', '\r', '\\', '\0', '\u{1}', '\u{7f}', '\u{85}', '\u{a0}', '\u{2003}',
            'u', '😀', '(', ')', '[', ']', '{', '}', ';', '"',
        ]
        .into_iter()
        .map(Literal::Char),
    );
    values.push(Literal::String(
        "quote\" backslash\\ newline\nreturn\rtab\tzero\0control\u{1}\u{7f}\u{85} 😀\u{a0}\u{2003}"
            .into(),
    ));
    let core = CoreProgram {
        types: vec![],
        defs: values
            .into_iter()
            .enumerate()
            .map(|(i, val)| CoreDef {
                id: DefId(format!("literals.quoted\"\\\n😀{i}")),
                scheme: TypeScheme::mono(val.ty()),
                body: CoreExpr::Lit { val, span: span() },
                deps: vec![],
                span: span(),
            })
            .collect(),
    };
    verify(&core).unwrap();
    let text = round_trip(&core);
    verify(&parse_core(0, &text).unwrap()).unwrap();
}

#[test]
fn s2_p2_every_structure_variant_and_order_round_trips() {
    // Interchange is structural: intentionally do not verify these arbitrary combinations.
    // This exercises every node and integer boundary independently of inference normalization.
    let id = TypeId(u64::MAX);
    let ctor = CtorId {
        ty: id,
        tag: u16::MAX,
    };
    let var = TyVarId(u32::MAX);
    let local = LocalId(u32::MAX);
    let all_types = vec![
        CoreType::Var(var),
        int(),
        CoreType::Prim(PrimType::Bool),
        CoreType::Prim(PrimType::Unit),
        CoreType::Prim(PrimType::Char),
        CoreType::Prim(PrimType::String),
        CoreType::Prim(PrimType::Bytes),
        CoreType::vec(int()),
        CoreType::IntMap(Box::new(int())),
        CoreType::StrMap(Box::new(int())),
        CoreType::Adt(id, vec![int()]),
        CoreType::fun(int(), int()),
    ];
    let lam = CoreExpr::Lam {
        param: local,
        param_ty: int(),
        body: Box::new(CoreExpr::Local {
            id: local,
            ty_args: all_types.clone(),
            span: span(),
        }),
        span: span(),
    };
    let mut exprs = vec![
        lit(1),
        lam.clone(),
        CoreExpr::Global {
            id: DefId("math./\"".into()),
            ty_args: all_types.clone(),
            span: span(),
        },
        CoreExpr::Ctor {
            id: ctor,
            ty_args: all_types.clone(),
            span: span(),
        },
        CoreExpr::Prim {
            op: PrimOp("int->str".into()),
            ty_args: all_types.clone(),
            span: span(),
        },
        CoreExpr::App {
            func: Box::new(lam.clone()),
            arg: Box::new(lit(2)),
            span: span(),
        },
        CoreExpr::Let {
            id: local,
            ty_params: vec![var, TyVarId(0)],
            val_ty: int(),
            rhs: Box::new(lit(3)),
            body: Box::new(lit(4)),
            span: span(),
        },
        CoreExpr::LetRec {
            ty_params: vec![var],
            bindings: vec![CoreRecBinding {
                id: local,
                ty: CoreType::fun(int(), int()),
                rhs: lam,
            }],
            body: Box::new(lit(5)),
            span: span(),
        },
        CoreExpr::If {
            cond: Box::new(CoreExpr::Lit {
                val: Literal::Bool(true),
                span: span(),
            }),
            then_br: Box::new(lit(6)),
            else_br: Box::new(lit(7)),
            span: span(),
        },
        CoreExpr::VecLit {
            elem_ty: int(),
            elems: vec![lit(8), lit(9)],
            span: span(),
        },
    ];
    for default in [None, Some(Box::new(lit(10)))] {
        exprs.push(CoreExpr::Case {
            scrutinee: Box::new(lit(0)),
            scrutinee_ty: CoreType::Adt(id, vec![int()]),
            result_ty: int(),
            arms: vec![
                CoreCaseArm::Ctor {
                    ctor,
                    binders: vec![(local, int()), (LocalId(0), CoreType::Var(var))],
                    body: lit(11),
                },
                CoreCaseArm::Lit {
                    lit: Literal::String("arm\n\"".into()),
                    body: lit(12),
                },
            ],
            default,
            span: span(),
        });
    }
    let scheme = TypeScheme {
        vars: vec![var, TyVarId(0)],
        body: CoreType::Var(var),
    };
    let deps = vec![
        DepRef::Type { id },
        DepRef::Def {
            id: DefId("z.last".into()),
            expected_scheme: scheme.clone(),
        },
        DepRef::Type { id: TypeId(0) },
        DepRef::Def {
            id: DefId("a.first".into()),
            expected_scheme: TypeScheme::mono(int()),
        },
    ];
    let core = CoreProgram {
        types: vec![
            CoreTypeDecl {
                id,
                name: "Type\"\n😀".into(),
                params: vec![var, TyVarId(0)],
                ctors: vec![CoreCtorDecl {
                    id: ctor,
                    name: "Ctor\\\t".into(),
                    fields: all_types,
                }],
                span: Span {
                    file_id: u32::MAX,
                    start: 0,
                    end: u32::MAX,
                },
            },
            CoreTypeDecl {
                id: TypeId(0),
                name: "First".into(),
                params: vec![],
                ctors: vec![CoreCtorDecl {
                    id: CtorId {
                        ty: TypeId(0),
                        tag: 0,
                    },
                    name: "First".into(),
                    fields: vec![],
                }],
                span: span(),
            },
        ],
        defs: exprs
            .into_iter()
            .enumerate()
            .map(|(i, body)| CoreDef {
                id: DefId(format!("test.{}", 100 - i)),
                scheme: scheme.clone(),
                body,
                deps: deps.clone(),
                span: span(),
            })
            .collect(),
    };
    round_trip(&core);
}

fn reject(source: &str, reason: &str, offending: &str) {
    let error = parse_core(42, source).expect_err("malformed interchange must fail");
    assert!(
        error.message.contains(reason),
        "expected {reason:?}, got {error}"
    );
    let start = source.find(offending).unwrap();
    assert_eq!(
        error.span,
        Span::new(42, start, start + offending.len()),
        "{error}"
    );
}
fn with_body(body: &str) -> String {
    format!("(core-program (version 1) (types) (defs (def \"x.main\" (scheme [] (prim \"Int\")) (deps) [0 0 0] {body})))")
}

#[test]
fn s2_n1_malformed_core_has_exact_reason_and_span() {
    reject("(core-program (version 2) (types) (defs))", "version", "2");
    for hex in ["\"123\"", "\"ABCDEF0123456789\"", "\"zzzzzzzzzzzzzzzz\""] {
        reject(
            &with_body(&format!("(ctor [0 0 0] {hex} 0 [])")),
            "TypeId",
            hex,
        );
    }
    for number in ["-1", "4294967296"] {
        reject(
            &with_body(&format!("(local [0 0 0] {number} [])")),
            "u32",
            number,
        );
        for encoded_span in [
            format!("[{number} 0 0]"),
            format!("[0 {number} 0]"),
            format!("[0 0 {number}]"),
        ] {
            reject(
                &with_body(&format!("(lit {encoded_span} 1)")),
                "u32",
                number,
            );
        }
        reject(
            &with_body(&format!("(local [0 0 0] 0 [(var {number})])")),
            "u32",
            number,
        );
    }
    reject(
        &with_body("(ctor [0 0 0] \"0000000000000001\" 65536 [])"),
        "u16",
        "65536",
    );
    reject(&with_body("(mystery [0 0 0])"), "expression tag", "mystery");
    reject(
        &with_body("(local [0 0 0] 0 [(mystery-type)])"),
        "type tag",
        "mystery-type",
    );
    reject(
        &with_body("(lit [0 0 0] 1)").replace("(deps)", "(deps (mystery-dep))"),
        "dependency tag",
        "mystery-dep",
    );
    reject(
        "(core-program (version 1) (types) (defs)) (extra)",
        "trailing",
        "(extra)",
    );
}

#[test]
fn malformed_delimiters_and_field_counts_have_exact_spans() {
    let bracketed = "[core-program (version 1) (types) (defs)]";
    reject(bracketed, "expected parenthesized list", bracketed);
    reject(
        "(core-program [version 1] (types) (defs))",
        "expected parenthesized list",
        "[version 1]",
    );
    for (body, reason, offending) in [
        (
            "[lit [0 0 0] 1]",
            "expected parenthesized list",
            "[lit [0 0 0] 1]",
        ),
        ("(lit (0 0 0) 1)", "expected bracketed list", "(0 0 0)"),
        ("(lit [0 0] 1)", "Span requires three", "[0 0]"),
        ("(lit [0 0 0 0] 1)", "Span requires three", "[0 0 0 0]"),
        ("(lit [0 0 0])", "missing field in lit", "(lit [0 0 0])"),
        ("(lit [0 0 0] 1 1234)", "unexpected field in lit", "1234"),
        ("(local [0 0 0] 0 ())", "expected bracketed list", "()"),
        ("(lit [0 0 0] [false])", "expected literal", "[false]"),
        (
            "(global [0 0 0] unquoted [])",
            "expected String literal",
            "unquoted",
        ),
        ("(prim [0 0 0] + [])", "expected String literal", "+"),
    ] {
        reject(&with_body(body), reason, offending);
    }
    reject(
        "(core-program (version 1 extra) (types) (defs))",
        "unexpected field in version",
        "extra",
    );
    reject(
        "(core-program (version 1) (types) (defs) extra)",
        "unexpected field in core-program",
        "extra",
    );
}

#[test]
fn rejects_hostile_core_nesting_before_native_reader_recursion() {
    for prefix in ["(vec ", "(app [0 0 0] "] {
        let source = format!(
            "{}(prim \"Int\"){}",
            prefix.repeat(32_000),
            ")".repeat(32_000)
        );
        let err = parse_core(42, &source).unwrap_err();
        assert!(err.message.contains("nesting depth limit exceeded"));
        let offset = if prefix.starts_with("(app") {
            prefix.len() * (MAX_CORE_SYNTAX_DEPTH - 1) + 5
        } else {
            prefix.len() * MAX_CORE_SYNTAX_DEPTH
        };
        assert_eq!(err.span, Span::new(42, offset, offset + 1));
    }
}

#[test]
fn depth_scan_ignores_literals_and_comments() {
    let contents = "(".repeat(MAX_CORE_DEPTH * 2);
    let source = with_body(&format!("(lit [0 0 0] \"{contents}\")"));
    parse_core(42, &source).unwrap();
    let source = with_body(&format!("; {contents}\n(lit [0 0 0] #\\()"));
    parse_core(42, &source).unwrap();
}

#[test]
fn accepts_deep_core_types_and_expressions_below_ingestion_limit() {
    let depth = MAX_CORE_DEPTH - 16;
    let ty = format!(
        "{}(prim \"Int\"){}",
        "(vec ".repeat(depth),
        ")".repeat(depth)
    );
    let source = format!("(core-program (version 1) (types (type \"0000000000000009\" \"Deep\" [] [0 0 0] (ctor 0 \"Deep\" [{ty}]))) (defs))");
    parse_core(0, &source).unwrap();
    let body = format!(
        "{}(lit [0 0 0] 0){}",
        "(if [0 0 0] (lit [0 0 0] true) ".repeat(depth),
        " (lit [0 0 0] 1))".repeat(depth)
    );
    parse_core(0, &with_body(&body)).unwrap();
}

#[test]
fn semantic_parser_depth_is_bounded_within_lexical_budget() {
    let nested_ty = format!(
        "{}(prim \"Int\"){}",
        "(vec ".repeat(MAX_CORE_DEPTH),
        ")".repeat(MAX_CORE_DEPTH)
    );
    let source = with_body("(lit [0 0 0] 0)").replacen("(prim \"Int\")", &nested_ty, 1);
    let err = parse_core(42, &source).unwrap_err();
    assert!(err.message.contains("nesting depth limit exceeded"));
    let offset = source.find("(prim \"Int\")").unwrap();
    assert_eq!(
        err.span,
        Span::new(42, offset, offset + "(prim \"Int\")".len())
    );

    let body = format!(
        "{}(lit [0 0 0] 0){}",
        "(if [0 0 0] (lit [0 0 0] true) ".repeat(MAX_CORE_DEPTH),
        " (lit [0 0 0] 1))".repeat(MAX_CORE_DEPTH)
    );
    let source = with_body(&body);
    let err = parse_core(42, &source).unwrap_err();
    assert!(err.message.contains("nesting depth limit exceeded"));
    // The final condition is the first child just beyond the expression limit.
    let offending = "(lit [0 0 0] true)";
    let offset = source.rfind(offending).unwrap();
    assert_eq!(err.span, Span::new(42, offset, offset + offending.len()));
}

#[test]
fn native_reader_is_safe_at_lexical_depth_boundary() {
    let source = format!(
        "{}x{}",
        "(".repeat(MAX_CORE_SYNTAX_DEPTH),
        ")".repeat(MAX_CORE_SYNTAX_DEPTH)
    );
    let err = parse_core(42, &source).unwrap_err();
    assert!(err.message.contains("expected form tag"));
    assert_eq!(err.span, Span::new(42, 1, source.len() - 1));
}
