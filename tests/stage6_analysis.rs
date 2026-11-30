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
