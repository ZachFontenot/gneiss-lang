//! Independent Rust/Lean acceptance parity through the canonical Core interchange.
use gneiss::{
    core::{ir::*, sexp, verify::verify},
    resolve,
    span::Span,
    types::infer,
    vm::prims::{self, PrimOp},
};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

fn check_lean_sources(dir: &Path) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() && !path.file_name().unwrap().to_string_lossy().starts_with('.') {
            check_lean_sources(&path);
        } else if path.extension().is_some_and(|ext| ext == "lean") {
            let source = fs::read_to_string(&path).unwrap();
            for token in source.split(|c: char| !c.is_alphanumeric() && c != '_') {
                assert!(
                    !matches!(token, "sorry" | "admit" | "axiom" | "native_decide"),
                    "forbidden Lean token {token} in {}",
                    path.display()
                );
            }
        }
    }
}

#[test]
fn concurrency_theorems_and_lean_axioms_are_audited() {
    let formal = Path::new(env!("CARGO_MANIFEST_DIR")).join("formal");
    check_lean_sources(&formal);
    let modules = formal.join("GneissCore");
    let audit = fs::read_to_string(modules.join("Audit.lean")).unwrap();
    let audited: BTreeSet<_> = audit
        .lines()
        .filter_map(|line| line.strip_prefix("#print axioms "))
        .collect();
    for (file, namespace) in [
        ("Concurrency.lean", "GneissCore.Concurrency"),
        (
            "ConcurrencyExamples.lean",
            "GneissCore.Concurrency.Examples",
        ),
    ] {
        let source = fs::read_to_string(modules.join(file)).unwrap();
        for line in source.lines() {
            let mut words = line.split("--").next().unwrap().split_whitespace();
            if words.clone().any(|w| w == "private") {
                continue; // Checked transitively by the public theorem using it.
            }
            if words.any(|w| matches!(w, "theorem" | "lemma")) {
                let name = words.next().unwrap().trim_end_matches(':');
                let full = format!("{namespace}.{name}");
                assert!(audited.contains(full.as_str()), "missing audit for {full}");
            }
        }
    }
    if std::env::var("GNEISS_REQUIRE_FORMAL").as_deref() != Ok("1") {
        return;
    }
    // Lake replays cached #print messages, including multiline dependency lists.
    let lake = std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(".elan/bin/lake"))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| "lake".into());
    let output = Command::new(lake)
        .current_dir(formal)
        .args(["build", "GneissCore.Audit"])
        .output()
        .unwrap();
    let log = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.status.success(), "{log}");
    for message in log.split("depends on axioms: [").skip(1) {
        let (dependencies, _) = message.split_once(']').expect("incomplete axiom list");
        for dep in dependencies.split(',').map(str::trim) {
            assert!(
                matches!(dep, "propext" | "Classical.choice" | "Quot.sound"),
                "unexpected Lean dependency {dep}"
            );
        }
    }
    for name in audited {
        assert!(
            log.contains(&format!("'{name}' depends on axioms: ["))
                || log.contains(&format!("'{name}' does not depend on any axioms")),
            "missing kernel audit output for {name}"
        );
    }
}

fn verifier() -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("formal/.lake/build/bin/gneiss-verify");
    if path.is_file() {
        Some(path)
    } else {
        assert_ne!(
            std::env::var("GNEISS_REQUIRE_FORMAL").as_deref(),
            Ok("1"),
            "Lean verifier is required: run `cd formal && lake build` first"
        );
        eprintln!("skipping formal parity: build formal/ to enable it");
        None
    }
}

struct Input(PathBuf);
impl Input {
    fn new(text: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-formal-{}-{}.core",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let input = Self(path);
        fs::write(&input.0, text).unwrap();
        input
    }
}
impl Drop for Input {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn lean_accepts(binary: &Path, name: &str, text: &str, expected: bool) {
    let input = Input::new(text);
    let started = Instant::now();
    let output = Command::new(binary).arg(&input.0).output().unwrap();
    eprintln!("formal parity {name}: {:?}", started.elapsed());
    assert_eq!(
        output.status.code(),
        Some(if expected { 0 } else { 1 }),
        "{name}: Lean/Rust disagreement or abnormal exit; stderr={} stdout={}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    if !expected {
        assert!(
            !output.stderr.is_empty(),
            "{name}: rejection needs a diagnostic"
        );
    }
}

fn positive(path: &str) {
    let Some(binary) = verifier() else { return };
    let started = Instant::now();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let resolved = resolve::load_with_roots(&root.join(path), &[root.join("stdlib")]).unwrap();
    let program = infer::infer(&resolved).unwrap();
    let text = sexp::format_core(&program);
    let decoded = sexp::parse_core(0, &text).unwrap();
    assert_eq!(decoded, program, "{path}: canonical round trip");
    verify(&decoded).unwrap_or_else(|error| panic!("{path}: {error}"));
    lean_accepts(&binary, path, &text, true);
    eprintln!("formal corpus {path}: {:?}", started.elapsed());
}

macro_rules! corpus {
    ($($name:ident => $path:literal),* $(,)?) => {$ (
        #[test]
        fn $name() { positive($path); }
    )*};
}
corpus! {
    p1 => "tests/fixtures/positive/p1.gneiss",
    p2 => "tests/fixtures/positive/p2.gneiss",
    p3 => "tests/fixtures/positive/p3.gneiss",
    p4 => "tests/fixtures/positive/p4.gneiss",
    p5 => "tests/fixtures/positive/p5.gneiss",
    p6 => "tests/fixtures/positive/p6.gneiss",
    option => "stdlib/gneiss/option.gneiss",
    vector => "stdlib/gneiss/vec.gneiss",
    map => "stdlib/gneiss/map.gneiss",
    integer => "stdlib/gneiss/int.gneiss",
}

#[test]
fn every_primitive_signature() {
    let Some(binary) = verifier() else { return };
    let mut core = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![],
    };
    for name in prims::NAMES {
        let op = PrimOp((*name).into());
        let scheme = prims::signature(&op).expect("registered primitive signature");
        let mut ids = std::collections::BTreeSet::new();
        let mut pending = vec![&scheme.body];
        while let Some(ty) = pending.pop() {
            match ty {
                CoreType::Adt(id, args) => {
                    ids.insert(*id);
                    pending.extend(args);
                }
                CoreType::Fun(arg, result) => {
                    pending.push(arg);
                    pending.push(result);
                }
                CoreType::Vec(inner)
                | CoreType::IntMap(inner)
                | CoreType::Fiber(inner)
                | CoreType::Chan(inner)
                | CoreType::StrMap(inner) => pending.push(inner),
                CoreType::Var(_) | CoreType::Prim(_) => {}
            }
        }
        core.defs.push(CoreDef {
            id: DefId(format!("formal.{name}")),
            body: CoreExpr::Prim {
                op,
                ty_args: scheme.vars.iter().copied().map(CoreType::Var).collect(),
                span: span(),
            },
            scheme,
            deps: ids.into_iter().map(|id| DepRef::Type { id }).collect(),
            span: span(),
        });
    }
    let text = sexp::format_core(&core);
    let decoded = sexp::parse_core(0, &text).unwrap();
    assert_eq!(decoded, core, "primitive ABI canonical round trip");
    verify(&decoded).unwrap();
    lean_accepts(&binary, "every primitive signature", &text, true);
    assert_eq!(
        prims::NAMES
            .iter()
            .filter(|n| prims::is_concurrency(n))
            .count(),
        35
    );
    for (name, replacement) in [
        (
            "fiber-cancel",
            CoreType::Chan(Box::new(CoreType::Var(TyVarId(0)))),
        ),
        (
            "chan-close",
            CoreType::Chan(Box::new(CoreType::Prim(PrimType::Switch))),
        ),
    ] {
        let mut bad = core.clone();
        let def = bad
            .defs
            .iter_mut()
            .find(|d| d.id.0 == format!("formal.{name}"))
            .unwrap();
        def.scheme.body = CoreType::fun(replacement, CoreType::Prim(PrimType::Unit));
        reject(&binary, name, bad, "Core type mismatch");
    }
    for id in [
        prims::FIBER_ERROR,
        prims::CHAN_ERROR,
        prims::SELECT_CASE,
        prims::SELECT_RESULT,
        prims::ENV,
    ] {
        let mut bad = core.clone();
        let ty = bad.types.iter_mut().find(|ty| ty.id == id).unwrap();
        ty.span = span();
        ty.ctors
            .iter_mut()
            .find(|c| c.id.tag == 0)
            .unwrap()
            .name
            .push('!');
        reject(
            &binary,
            "forged prelude constructor",
            bad,
            "invalid canonical prelude type layout",
        );
    }
}

#[test]
fn filter_map_unwraps_one_option_layer_in_its_result_type() {
    let Some(binary) = verifier() else { return };
    let text_ty = CoreType::Prim(PrimType::String);
    let option_text = CoreType::Adt(prims::OPTION, vec![text_ty.clone()]);
    let op_ty = |elem| {
        CoreType::fun(
            CoreType::fun(int(), option_text.clone()),
            CoreType::fun(CoreType::vec(int()), CoreType::vec(elem)),
        )
    };
    let mut core = program(
        CoreExpr::Prim {
            op: PrimOp("vec-filter-map".into()),
            ty_args: vec![int(), text_ty.clone()],
            span: span(),
        },
        op_ty(text_ty),
        vec![DepRef::Type { id: prims::OPTION }],
    );
    verify(&core).unwrap();
    lean_accepts(
        &binary,
        "filter-map Int to String",
        &sexp::format_core(&core),
        true,
    );
    main_def(&mut core).scheme = TypeScheme::mono(op_ty(option_text.clone()));
    reject(
        &binary,
        "filter-map cannot retain the callback Option",
        core,
        "Core type mismatch",
    );
}

#[test]
fn bytes_is_a_distinct_core_type() {
    let Some(binary) = verifier() else { return };
    let body = CoreExpr::App {
        func: Box::new(CoreExpr::Prim {
            op: PrimOp("bytes-from-str".into()),
            ty_args: vec![],
            span: span(),
        }),
        arg: Box::new(CoreExpr::Lit {
            val: Literal::String("é".into()),
            span: span(),
        }),
        span: span(),
    };
    let bytes = CoreType::Prim(PrimType::Bytes);
    let mut core = program(body.clone(), bytes.clone(), vec![]);
    let text = sexp::format_core(&core);
    assert!(text.contains("(prim \"Bytes\")"));
    let decoded = sexp::parse_core(0, &text).unwrap();
    assert_eq!(core, decoded);
    verify(&decoded).unwrap();
    lean_accepts(&binary, "Bytes result", &text, true);

    main_def(&mut core).scheme = TypeScheme::mono(CoreType::Prim(PrimType::String));
    reject(
        &binary,
        "Bytes returned as String",
        core,
        "Core type mismatch",
    );

    let case = CoreExpr::Case {
        scrutinee: Box::new(body),
        scrutinee_ty: bytes,
        result_ty: int(),
        arms: vec![],
        default: Some(Box::new(lit(1))),
        span: span(),
    };
    reject(
        &binary,
        "default-only Case over Bytes",
        program(case, int(), vec![]),
        "Core Case requires an ADT or literal domain",
    );
}

#[test]
fn canonical_literal_escaping_and_integer_boundaries() {
    let Some(binary) = verifier() else { return };
    let literals = [
        Literal::Int(i64::MIN),
        Literal::Int(i64::MAX),
        Literal::Bool(true),
        Literal::Unit,
        Literal::String("quote: \" slash: \\ newline:\n tab:\t null:\0 unicode: λ😀".into()),
        Literal::Char(' '),
        Literal::Char('\n'),
        Literal::Char('\0'),
        Literal::Char('('),
        Literal::Char('λ'),
    ];
    let core = CoreProgram {
        types: vec![],
        defs: literals
            .into_iter()
            .enumerate()
            .map(|(index, value)| CoreDef {
                id: DefId(format!("formal.literal{index}")),
                scheme: TypeScheme::mono(value.ty()),
                body: CoreExpr::Lit {
                    val: value,
                    span: span(),
                },
                deps: vec![],
                span: span(),
            })
            .collect(),
    };
    let text = sexp::format_core(&core);
    let decoded = sexp::parse_core(0, &text).unwrap();
    assert_eq!(decoded, core);
    verify(&decoded).unwrap();
    lean_accepts(
        &binary,
        "literal escaping and integer boundaries",
        &text,
        true,
    );
}

fn span() -> Span {
    Span::new(7, 10, 20)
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
fn main_id() -> DefId {
    DefId("formal.value".into())
}
fn program(body: CoreExpr, ty: CoreType, deps: Vec<DepRef>) -> CoreProgram {
    CoreProgram {
        types: prims::prelude_types(),
        defs: vec![CoreDef {
            id: main_id(),
            scheme: TypeScheme::mono(ty),
            body,
            deps,
            span: span(),
        }],
    }
}
fn main_def(program: &mut CoreProgram) -> &mut CoreDef {
    program
        .defs
        .iter_mut()
        .find(|def| def.id == main_id())
        .unwrap()
}
fn reject(binary: &Path, name: &str, program: CoreProgram, reason: &str) {
    let text = sexp::format_core(&program);
    let decoded = sexp::parse_core(0, &text).unwrap();
    assert_eq!(decoded, program, "{name}: canonical round trip");
    let error = verify(&decoded).expect_err(name);
    assert_eq!(error.span, span(), "{name}: {error}");
    assert!(
        error.message.contains(reason),
        "{name}: expected {reason:?}, got {error}"
    );
    lean_accepts(binary, name, &text, false);
}

#[test]
fn hostile_typing_and_binding_rules() {
    let Some(binary) = verifier() else { return };
    reject(
        &binary,
        "type mismatch",
        program(lit(0), CoreType::Prim(PrimType::Bool), vec![]),
        "Core type mismatch",
    );
    reject(
        &binary,
        "type argument arity",
        program(
            CoreExpr::Prim {
                op: PrimOp("+".into()),
                ty_args: vec![int()],
                span: span(),
            },
            int(),
            vec![],
        ),
        "Core type application arity mismatch",
    );
    reject(
        &binary,
        "escaping Let variable",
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
                body: Box::new(CoreExpr::Let {
                    id: LocalId(2),
                    ty_params: vec![],
                    val_ty: CoreType::vec(CoreType::Var(TyVarId(9))),
                    rhs: Box::new(CoreExpr::Local {
                        id: LocalId(1),
                        ty_args: vec![CoreType::Var(TyVarId(9))],
                        span: span(),
                    }),
                    body: Box::new(lit(0)),
                    span: span(),
                }),
                span: span(),
            },
            int(),
            vec![],
        ),
        "Core Let type parameter escapes its scope",
    );
    reject(
        &binary,
        "non-lambda LetRec",
        program(
            CoreExpr::LetRec {
                ty_params: vec![],
                bindings: vec![CoreRecBinding {
                    id: LocalId(1),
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
            vec![],
        ),
        "Core LetRec requires a function type and syntactic Lam RHS",
    );
}

#[test]
fn hostile_case_rules() {
    let Some(binary) = verifier() else { return };
    for (name, binder_type, reason) in [
        ("missing Case arm", int(), "non-exhaustive Core Case"),
        (
            "wrong Case binder",
            CoreType::Prim(PrimType::Bool),
            "Core type mismatch",
        ),
    ] {
        reject(
            &binary,
            name,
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
                        binders: vec![(LocalId(2), binder_type)],
                        body: lit(0),
                    }],
                    default: None,
                    span: span(),
                },
                int(),
                vec![DepRef::Type { id: prims::OPTION }],
            ),
            reason,
        );
    }
}

#[test]
fn hostile_dependencies_cycles_and_layouts() {
    let Some(binary) = verifier() else { return };
    reject(
        &binary,
        "missing type dependency",
        program(
            CoreExpr::Ctor {
                id: CtorId {
                    ty: prims::OPTION,
                    tag: 0,
                },
                ty_args: vec![int()],
                span: span(),
            },
            CoreType::Adt(prims::OPTION, vec![int()]),
            vec![],
        ),
        "undeclared Core type dependency",
    );
    reject(
        &binary,
        "unused type dependency",
        program(lit(0), int(), vec![DepRef::Type { id: prims::OPTION }]),
        "unused Core type dependency",
    );
    reject(
        &binary,
        "duplicate type dependency",
        program(lit(0), int(), vec![DepRef::Type { id: prims::OPTION }; 2]),
        "duplicate type dependency",
    );
    let mut missing_global = program(
        CoreExpr::Global {
            id: DefId("formal.target".into()),
            ty_args: vec![],
            span: span(),
        },
        int(),
        vec![],
    );
    missing_global.defs.push(CoreDef {
        id: DefId("formal.target".into()),
        scheme: TypeScheme::mono(int()),
        body: lit(0),
        deps: vec![],
        span: span(),
    });
    reject(
        &binary,
        "missing global dependency",
        missing_global.clone(),
        "undeclared Core global dependency",
    );
    main_def(&mut missing_global).body = lit(0);
    main_def(&mut missing_global).deps.push(DepRef::Def {
        id: DefId("formal.target".into()),
        expected_scheme: TypeScheme::mono(int()),
    });
    reject(
        &binary,
        "unused global dependency",
        missing_global,
        "unused Core global dependency",
    );
    reject(
        &binary,
        "non-function cycle",
        program(
            CoreExpr::Global {
                id: main_id(),
                ty_args: vec![],
                span: span(),
            },
            int(),
            vec![DepRef::Def {
                id: main_id(),
                expected_scheme: TypeScheme::mono(int()),
            }],
        ),
        "recursive cycle requires a syntactic Lam body",
    );
    for id in [prims::OPTION, prims::RESULT, prims::PAIR] {
        let mut tampered = program(lit(0), int(), vec![]);
        let decl = tampered
            .types
            .iter_mut()
            .find(|decl| decl.id == id)
            .unwrap();
        decl.span = span();
        let ctor = decl
            .ctors
            .iter_mut()
            .find(|ctor| !ctor.fields.is_empty())
            .unwrap();
        *ctor.fields.first_mut().unwrap() = CoreType::Prim(PrimType::Bool);
        reject(
            &binary,
            "tampered prelude layout",
            tampered,
            "invalid canonical prelude type layout",
        );
    }
}

#[test]
fn hostile_nesting_depth() {
    let Some(binary) = verifier() else { return };
    // A type at depth 1025 is rejected before recursive verification. Formatting
    // and parsing use a larger stack only in this adversarial transport fixture.
    std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            let mut ty = int();
            for _ in 0..MAX_CORE_DEPTH {
                ty = CoreType::vec(ty);
            }
            let core = program(lit(0), ty, vec![]);
            let error = verify(&core).expect_err("excessive type depth");
            assert!(
                error.message.contains("Core nesting depth limit exceeded"),
                "{error}"
            );
            assert_eq!(error.span, span());
            let text = sexp::format_core(&core);
            let error = sexp::parse_core(0, &text).expect_err("parser also guards Core depth");
            assert!(
                error.message.contains("Core nesting depth limit exceeded"),
                "{error}"
            );
            assert_eq!(
                &text[error.span.start as usize..error.span.end as usize],
                "(prim \"Int\")"
            );
            lean_accepts(&binary, "excessive nesting depth", &text, false);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn value_restriction_parity() {
    let Some(binary) = verifier() else { return };
    let var = TyVarId(0);
    let vec_a = CoreType::vec(CoreType::Var(var));
    let id_scheme = TypeScheme {
        vars: vec![var],
        body: CoreType::fun(CoreType::Var(var), CoreType::Var(var)),
    };
    let id_def = CoreDef {
        id: DefId("formal.id".into()),
        scheme: id_scheme.clone(),
        body: CoreExpr::Lam {
            param: LocalId(1),
            param_ty: CoreType::Var(var),
            body: Box::new(CoreExpr::Local {
                id: LocalId(1),
                ty_args: vec![],
                span: span(),
            }),
            span: span(),
        },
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
        vec![DepRef::Def {
            id: id_def.id.clone(),
            expected_scheme: id_scheme.clone(),
        }],
    );
    bad_let.defs.insert(0, id_def.clone());
    reject(
        &binary,
        "expansive polymorphic let",
        bad_let,
        "polymorphic binding requires a non-expansive value",
    );

    let bad_def = CoreProgram {
        types: prims::prelude_types(),
        defs: vec![
            id_def.clone(),
            CoreDef {
                id: main_id(),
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
        &binary,
        "expansive polymorphic def",
        bad_def,
        "polymorphic binding requires a non-expansive value",
    );

    let good = program(
        CoreExpr::Let {
            id: LocalId(2),
            ty_params: vec![var],
            val_ty: CoreType::Adt(prims::OPTION, vec![vec_a.clone()]),
            rhs: Box::new(CoreExpr::App {
                func: Box::new(CoreExpr::Ctor {
                    id: CtorId {
                        ty: prims::OPTION,
                        tag: 1,
                    },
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
        int(),
        vec![DepRef::Type { id: prims::OPTION }],
    );
    let text = sexp::format_core(&good);
    verify(&sexp::parse_core(0, &text).unwrap()).unwrap();
    lean_accepts(&binary, "non-expansive polymorphic ctor app", &text, true);
}
