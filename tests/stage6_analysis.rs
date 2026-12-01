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
    let mut live = LiveSession::from_sources(BTreeMap::from([(
        "user".into(),
        "(module user)\n".into(),
    )]))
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
