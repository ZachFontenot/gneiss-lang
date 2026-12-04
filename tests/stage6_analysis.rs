//! Distinct partial-analysis cases: resolution failure, independent effects,
//! and mutually recursive target inference. Kernel transactions live in stage6_repair.
use gneiss::{
    core::ir::{CoreType, DefId, PrimType, TypeScheme},
    live::{Condition, GenId, LiveSession, ObstacleTarget, PublishOutcome},
    span::Span,
    vm::heap::Value,
};
use std::collections::BTreeMap;

fn conditions(outcome: PublishOutcome) -> Vec<Condition> {
    match outcome {
        PublishOutcome::NeedsRepair {
            base_gen,
            conditions,
            ..
        } => {
            assert_eq!(base_gen, GenId(1));
            conditions
        }
        other => panic!("expected repair: {other:?}"),
    }
}

#[test]
fn removed_selective_import_still_reports_caller_and_global_obstacle() {
    let app = "(module app)\n(import helper [f])\n(define (g x) (+ (f x) 1))";
    let mut live = LiveSession::from_sources(BTreeMap::from([
        ("app".into(), app.into()),
        (
            "helper".into(),
            "(module helper)\n(define (f x) (+ x 1))".into(),
        ),
    ]))
    .unwrap();
    live.eval(Some("helper"), "f", Some("callback")).unwrap();
    let found = conditions(live.undefine("helper", "f"));
    let import_start = app.find("(import").unwrap();
    let import_span = Span::new(0, import_start, import_start + "(import helper [f])".len());
    assert!(found.iter().any(|condition| matches!(condition,
        Condition::CompileError { diagnostic } if diagnostic.message.contains("item f is not exported") && diagnostic.span == import_span)));
    assert!(found.iter().any(|condition| matches!(condition,
        Condition::IncompatibleCaller { def_id, changed_target, actual_scheme: None, span, .. }
        if def_id.0 == "app.g" && changed_target.0 == "helper.f" && *span == import_span)));
    assert!(found.iter().any(|condition| matches!(condition,
        Condition::LiveClosureObstacle { root, changed_target: ObstacleTarget::Def(id), gc_id: None, .. }
        if root == "callback" && id.0 == "helper.f")));
    assert_eq!(live.active_gen.id, GenId(1));
    assert_eq!(
        live.eval(Some("app"), "(g 1)", None).unwrap().value,
        Value::Int(3)
    );
}

#[test]
fn independent_purity_failure_is_not_hidden_by_broken_caller() {
    let original = "(module app)\n(define (f x) (+ x 1))\n(define (g x) (+ (f x) 1))";
    let candidate = "(module app)\n(define (f x) (if (int= x 0) \"a\" \"b\"))\n(define (g x) (+ (f x) 1))\n(define side (io-println \"oops\"))";
    let mut live =
        LiveSession::from_sources(BTreeMap::from([("app".into(), original.into())])).unwrap();
    let found = conditions(live.load_module(None, candidate));
    assert!(found.iter().any(|condition| matches!(condition,
        Condition::IncompatibleCaller { def_id, changed_target, .. } if def_id.0 == "app.g" && changed_target.0 == "app.f")));
    let start = candidate.find("io-println").unwrap();
    assert!(found.iter().any(|condition| matches!(condition,
        Condition::CompileError { diagnostic } if diagnostic.message.contains("live purity: app.side contains io-println") && diagnostic.span == Span::new(0, start, start + "io-println".len()))), "{found:?}");
    assert_eq!(live.active_gen.id, GenId(1));
    assert!(live.vm.stdout.is_empty());
}

#[test]
fn mutually_recursive_target_schemes_are_recovered_before_broken_callers() {
    let original = "(module app)\n(define (f x) (if (int= x 0) 1 (h (- x 1))))\n(define (h x) (f x))\n(define (g x) (+ (f x) 1))";
    let candidate = original.replace("x 0) 1", "x 0) \"done\"");
    let mut live =
        LiveSession::from_sources(BTreeMap::from([("app".into(), original.into())])).unwrap();
    let found = conditions(live.load_module(None, &candidate));
    let expected = TypeScheme::mono(CoreType::fun(
        CoreType::Prim(PrimType::Int),
        CoreType::Prim(PrimType::String),
    ));
    assert!(found.iter().any(|condition| matches!(condition,
        Condition::IncompatibleCaller { def_id, changed_target, actual_scheme: Some(actual), .. }
        if def_id == &DefId("app.g".into()) && changed_target == &DefId("app.f".into()) && actual == &expected)), "{found:?}");
    assert_eq!(live.active_gen.id, GenId(1));
    assert_eq!(live.eval(None, "(g 2)", None).unwrap().value, Value::Int(2));
}

#[test]
fn partial_recovery_does_not_collide_tyvar_ids_across_polymorphic_sccs() {
    // Reproduces the cascade where independent SCC inference via `infer_with_globals`
    // reused TyVarId(100+) and leaked bound variables through `env_free`.
    let poly_lib = "\
(module poly)
(export Box wrap unwrap carry fold-two use-fold)
(define-type (Box a) (Box a))
(define-type (Chain a) Empty (Link a (Chain a)))
(define (wrap x) (Box x))
(define (unwrap b) (match b [(Box x) x]))
(define (carry n chunk items)
  (match items
    [Empty (Link (Pair n chunk) Empty)]
    [(Link (Pair old-n old) rest)
      (if (int= n old-n)
        (carry (+ n n) (vec-concat old chunk) rest)
        (Link (Pair n chunk) items))]))
(define (fold-two f g init x) (g x (f x init)))
(define (use-fold x)
  (let [built (carry 1 [x] Empty)]
    (fold-two (fn [_ b] b) (fn [a _] (Box a)) built x)))
";
    let app = "\
(module app)
(import poly as p)
(define (ok x) (p.unwrap (p.use-fold x)))
(decl bad : [p.Box Int] -> Int)
(define (bad xs) (p.unwrap xs))
";
    let mut live =
        LiveSession::from_sources(BTreeMap::from([("user".into(), "(module user)\n".into())]))
            .unwrap();
    let found = conditions(live.load_project(BTreeMap::from([
        ("poly".into(), poly_lib.into()),
        ("app".into(), app.into()),
    ])));
    let bad_def = "(define (bad xs) (p.unwrap xs))";
    let bad_start = app.find(bad_def).unwrap();
    let expected_span = Span::new(0, bad_start, bad_start + bad_def.len());
    assert_eq!(found.len(), 1, "unexpected cascade errors: {found:?}");
    assert!(
        matches!(
            &found[0],
            Condition::CompileError { diagnostic }
                if diagnostic.message.contains("Definition `bad` does not match its `decl`")
                    && diagnostic.span == expected_span
        ),
        "expected only the single type mismatch in app.bad, got: {found:?}"
    );
    // Also verify `eval` works cleanly against polymorphic globals using high TyVarIds.
    let mut good_live =
        LiveSession::from_sources(BTreeMap::from([("poly".into(), poly_lib.into())])).unwrap();
    assert_eq!(
        good_live
            .eval(Some("poly"), "(unwrap (use-fold 42))", None)
            .unwrap()
            .value,
        Value::Int(42)
    );
}

#[test]
fn p2_7_hostile_frontend_metadata_is_rejected_before_publication() {
    use gneiss::{
        core::ir::{CoreProgram, CtorId, TypeId},
        diag::Result,
        live::{
            validate_compiled_project, CompiledProject, EvalRequest, Frontend, PartialAnalysis,
            PatternEntry, SeedFrontend, TypeMetadata,
        },
        resolve::ValueRef,
    };
    #[derive(Clone, Copy)]
    enum Corruption {
        Global,
        Type,
        Constructor,
        SparseConstructor,
        ModuleFile,
        FormFile,
        ParameterFile,
        PatternFile,
        TypeMetadata,
    }
    struct Hostile(Corruption);
    impl Frontend for Hostile {
        fn compile_project(&self, sources: &BTreeMap<String, String>) -> Result<CompiledProject> {
            let mut project = SeedFrontend.compile_project(sources)?;
            let module = project.modules.get_mut("app").unwrap();
            match self.0 {
                Corruption::Global => {
                    module
                        .values
                        .insert("ghost".into(), ValueRef::Global(DefId("app.ghost".into())));
                }
                Corruption::Type => {
                    module.types.insert("Ghost".into(), (TypeId(u64::MAX), 0));
                }
                Corruption::Constructor => {
                    module.values.insert(
                        "Ghost".into(),
                        ValueRef::Ctor(CtorId {
                            ty: module.types["Option"].0,
                            tag: u16::MAX,
                        }),
                    );
                }
                Corruption::SparseConstructor => {
                    let id = module.types["Choice"].0;
                    let decl = project
                        .core
                        .types
                        .iter_mut()
                        .find(|decl| decl.id == id)
                        .unwrap();
                    let ctor = decl.ctors.iter_mut().find(|ctor| ctor.id.tag == 0).unwrap();
                    ctor.id.tag = 7;
                }
                Corruption::ModuleFile => module.file_id = 1,
                Corruption::FormFile => module.forms[0].span = Span::new(1, 0, 0),
                Corruption::ParameterFile => {
                    module
                        .param_spans
                        .insert(Span::new(0, 0, 0), vec![Span::new(1, 0, 0)]);
                }
                Corruption::PatternFile => module.pattern_binders.push(PatternEntry::Binder {
                    name: "ghost".into(),
                    span: Span::new(1, 0, 0),
                    source_span: Span::new(0, 0, 0),
                    arg_index: None,
                    steps: vec![],
                }),
                Corruption::TypeMetadata => {
                    project
                        .type_metadata
                        .insert(TypeId(u64::MAX), TypeMetadata::default());
                }
            }
            Ok(project)
        }
        fn compile_eval(&self, request: &EvalRequest<'_>) -> Result<CoreProgram> {
            SeedFrontend.compile_eval(request)
        }
        fn recover_project(
            &self,
            sources: &BTreeMap<String, String>,
            fallback: &BTreeMap<DefId, TypeScheme>,
        ) -> PartialAnalysis {
            SeedFrontend.recover_project(sources, fallback)
        }
    }
    let sources = BTreeMap::from([(
        "app".into(),
        "(module app) (define-type Choice Yes No) (define answer 42)".into(),
    )]);
    for (corruption, reason, span) in [
        (
            Corruption::SparseConstructor,
            "nonexistent CtorId",
            Span::default(),
        ),
        (Corruption::Global, "nonexistent DefId", Span::default()),
        (Corruption::Type, "nonexistent TypeId", Span::default()),
        (
            Corruption::Constructor,
            "nonexistent CtorId",
            Span::default(),
        ),
        (
            Corruption::ModuleFile,
            "out-of-bounds FileId",
            Span::new(1, 0, 0),
        ),
        (
            Corruption::FormFile,
            "out-of-bounds FileId",
            Span::new(1, 0, 0),
        ),
        (
            Corruption::ParameterFile,
            "out-of-bounds FileId",
            Span::new(1, 0, 0),
        ),
        (
            Corruption::PatternFile,
            "out-of-bounds FileId",
            Span::new(1, 0, 0),
        ),
        (
            Corruption::TypeMetadata,
            "nonexistent TypeId",
            Span::default(),
        ),
    ] {
        let frontend = Hostile(corruption);
        let project = frontend.compile_project(&sources).unwrap();
        gneiss::core::verify::verify(&project.core).unwrap();
        let error = validate_compiled_project(&project).unwrap_err();
        assert!(error.message.contains(reason), "{error:?}");
        assert_eq!(error.span, span);
        let error = match LiveSession::from_sources_with_frontend(
            sources.clone(),
            std::rc::Rc::new(frontend),
        ) {
            Ok(_) => panic!("hostile metadata was published"),
            Err(error) => error,
        };
        assert!(error.message.contains(reason), "{error:?}");
        assert_eq!(error.span, span);
    }
}
