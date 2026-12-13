//! Phase 1a Pillar 2: single-SCC incremental `define-form`.
//!
//! Every case drives the real self-hosted compiler and `LiveSession`. The fast
//! path is asserted structurally (`last_publish_used_delta`) and compared with a
//! parallel full-publication session for revision identity, canonical Core,
//! runtime behavior, and refreshed metadata.

use gneiss::{
    core::{ir::*, sexp},
    live::{
        canonical_scheme, frontend::SelfHostedFrontend, GenId, LiveSession, PublishOutcome,
    },
    project::Sysroot,
    vm::heap::Value,
};
use std::{collections::BTreeMap, path::PathBuf, rc::Rc, time::Instant};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn frontend() -> SelfHostedFrontend {
    SelfHostedFrontend::new(
        &Sysroot {
            stdlib: root().join("stdlib"),
            tools: Some(root().join("tools")),
            compiler: Some(root().join("compiler")),
        },
        true,
    )
    .unwrap()
}

fn session(sources: &[(&str, &str)]) -> LiveSession {
    let files: BTreeMap<String, String> = sources
        .iter()
        .map(|(path, text)| ((*path).to_owned(), (*text).to_owned()))
        .collect();
    LiveSession::from_sources_with_frontend(files, Rc::new(frontend())).unwrap()
}

fn sources(sources: &[(&str, &str)]) -> BTreeMap<String, String> {
    sources
        .iter()
        .map(|(path, text)| ((*path).to_owned(), (*text).to_owned()))
        .collect()
}

fn published(outcome: PublishOutcome) -> GenId {
    match outcome {
        PublishOutcome::Published { new_gen, .. } => new_gen,
        other => panic!("expected a publication, got {other:?}"),
    }
}

fn canonical_deps(def: &CoreDef) -> Vec<String> {
    let mut deps: Vec<String> = def
        .deps
        .iter()
        .map(|dep| match dep {
            DepRef::Def {
                id,
                expected_scheme,
            } => format!(
                "def:{}:{}",
                id.0,
                sexp::format_scheme(&canonical_scheme(expected_scheme))
            ),
            DepRef::Type { id } => format!("type:{}", id.0),
        })
        .collect();
    deps.sort();
    deps
}

fn assert_core_parity(delta: &LiveSession, full: &LiveSession) {
    assert_eq!(delta.core().types, full.core().types, "nominal types must match");
    assert_eq!(
        delta.core().defs.len(),
        full.core().defs.len(),
        "definition count must match"
    );
    for (left, right) in delta.core().defs.iter().zip(&full.core().defs) {
        assert_eq!(left.id, right.id);
        assert_eq!(
            canonical_scheme(&left.scheme),
            canonical_scheme(&right.scheme),
            "scheme differs for {}",
            left.id.0
        );
        assert_eq!(
            canonical_deps(left),
            canonical_deps(right),
            "deps differ for {}",
            left.id.0
        );
        assert_eq!(
            delta.active_gen.revisions[&left.id],
            full.active_gen.revisions[&right.id],
            "revision differs for {}",
            left.id.0
        );
    }
    assert_eq!(delta.active_gen.revisions, full.active_gen.revisions);
    assert_eq!(
        delta.active_gen.table.definitions, full.active_gen.table.definitions,
        "global slots must match"
    );
}

const MATH: &str = "(module app.math)\n\
    (export double quad even? odd? step)\n\
    (decl double : Int -> Int)\n\
    (define (double x) (+ x x))\n\
    (decl quad : Int -> Int)\n\
    (define (quad x) (double (double x)))\n\
    (decl even? : Int -> Bool)\n\
    (define (even? n) (if (int= n 0) true (odd? (- n 1))))\n\
    (decl odd? : Int -> Bool)\n\
    (define (odd? n) (if (int= n 0) false (even? (- n 1))))\n\
    (decl step : Int -> Int)\n\
    (define (step x) (+ (double x) 1))";
const MAIN: &str = "(module app.main)\n\
    (import app.math)\n\
    (export compute)\n\
    (decl compute : Int -> Int)\n\
    (define (compute x) (app.math.quad (app.math.step x)))";

#[test]
fn fr_p4_single_scc_delta_matches_full_publication() {
    let mut delta = session(&[("app/math.gneiss", MATH), ("app/main.gneiss", MAIN)]);
    let mut full = session(&[("app/math.gneiss", MATH), ("app/main.gneiss", MAIN)]);
    // A retained closure must keep dispatching through the edited definition.
    delta
        .eval(Some("app.math"), "(fn [x] (double x))", Some("retained"))
        .unwrap();
    assert_eq!(
        delta.eval(Some("app.math"), "(retained 5)", None).unwrap().value,
        Value::Int(10)
    );
    let before_gen = delta.active_gen.id;

    let form = "; doubled plus one\n(define (double x) (+ x (+ x 1)))";
    let math = gneiss::live::splice::define_form(0, MATH, form).unwrap();
    let edited = sources(&[("app/math.gneiss", &math), ("app/main.gneiss", MAIN)]);
    let gen = published(delta.define_form("app.math", form));
    assert!(
        delta.last_publish_used_delta(),
        "single-SCC body edit must take the delta fast path"
    );
    assert_eq!(gen, GenId(before_gen.0 + 1));
    assert_eq!(delta.test_count(), 0);
    assert_eq!(delta.affected_test_count(), 0);
    assert_eq!(delta.run_tests(None, true, false).unwrap().tests.len(), 0);
    assert_eq!(
        delta.eval(Some("app.math"), "(retained 5)", None).unwrap().value,
        Value::Int(11)
    );

    published(full.load_project(edited));
    assert!(!full.last_publish_used_delta());
    assert_eq!(delta.active_gen.id, full.active_gen.id);
    assert_core_parity(&delta, &full);
    assert_eq!(
        delta.eval(Some("app.main"), "(compute 3)", None).unwrap().value,
        full.eval(Some("app.main"), "(compute 3)", None).unwrap().value
    );
    assert_eq!(
        delta.eval(Some("app.math"), "(even? 10)", None).unwrap().value,
        full.eval(Some("app.math"), "(even? 10)", None).unwrap().value
    );

    // Refreshed spans and docs must match the full compile exactly.
    let dm = &delta.active_gen.modules["app.math"];
    let fm = &full.active_gen.modules["app.math"];
    assert_eq!(dm.forms, fm.forms, "form spans must be refreshed");
    assert_eq!(dm.docs, fm.docs, "docs must be refreshed");
    assert_eq!(dm.values, fm.values);
    assert_eq!(dm.types, fm.types);
    assert_eq!(
        dm.forms
            .iter()
            .find(|form| form.kind == "define" && form.name.as_deref() == Some("double"))
            .map(|form| &dm.source[form.span.start as usize..form.span.end as usize]),
        Some("(define (double x) (+ x (+ x 1)))")
    );
    assert_eq!(dm.docs.get("double").map(String::as_str), Some("doubled plus one"));
    assert_eq!(delta.active_gen.type_metadata, full.active_gen.type_metadata);

    // A mutual-recursion SCC edit also stays on the fast path and chains.
    assert_eq!(
        delta.eval(Some("app.math"), "(odd? 9)", None).unwrap().value,
        Value::Bool(true)
    );
    let scc_forms = "(define (even? n) (if (int= n 0) false (odd? (- n 1))))\n\
        (define (odd? n) (if (int= n 0) false (even? (- n 1))))";
    let gen = published(delta.define_form("app.math", scc_forms));
    assert!(
        delta.last_publish_used_delta(),
        "a body edit within a mutual-recursion SCC must stay on the fast path"
    );
    assert_eq!(gen, GenId(before_gen.0 + 2));
    let math = gneiss::live::splice::define_form(0, &math, scc_forms).unwrap();
    let edited = sources(&[("app/math.gneiss", &math), ("app/main.gneiss", MAIN)]);
    published(full.load_project(edited));
    assert_eq!(delta.active_gen.id, full.active_gen.id);
    assert_core_parity(&delta, &full);
    assert_eq!(
        delta.eval(Some("app.math"), "(odd? 9)", None).unwrap().value,
        Value::Bool(false)
    );
}

const EDIT_BASE: &str = "(module app.edit) (export id) \
    (decl id : Int -> Int) (define (id x) x) \
    (define (unused x) (+ x 1)) \
    (define-type Color Red Green) \
    (define-syntax twice (syntax-rules [] [(twice x) (+ x x)]))";

#[test]
fn fr_p5_ineligible_edits_fall_back_seamlessly() {
    let mut live = session(&[("app/edit.gneiss", EDIT_BASE)]);
    for (form, why) in [
        (
            "(define (unused x) (int= x x))",
            "a changed TypeScheme must fall back",
        ),
        (
            "(define (brand-new x) (+ x 5))",
            "a new definition must fall back",
        ),
        (
            "(define-type Color Red Green Blue)",
            "a type edit must fall back",
        ),
        (
            "(define-syntax twice (syntax-rules [] [(twice x) (+ x (+ x x))]))",
            "a macro edit must fall back",
        ),
        (
            "(decl id : Int -> Int)",
            "a decl-only edit must fall back",
        ),
    ] {
        let outcome = live.define_form("app.edit", form);
        assert!(
            matches!(outcome, PublishOutcome::Published { .. }),
            "{why}: {outcome:?}"
        );
        assert!(!live.last_publish_used_delta(), "{why}");
    }
}

fn generated_project(modules: usize, functions: usize) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for module in 0..modules {
        let mut text = format!("(module bench.m{module})\n(export");
        for function in 0..functions {
            text.push_str(&format!(" f{function}"));
        }
        text.push_str(")\n");
        for function in 0..functions {
            text.push_str(&format!(
                "(decl f{function} : Int -> Int)\n(define (f{function} x) (+ x {function}))\n"
            ));
        }
        out.push((format!("bench/m{module}.gneiss"), text));
    }
    let mut top = String::from("(module bench.top)\n");
    for module in 0..modules {
        top.push_str(&format!("(import bench.m{module})\n"));
    }
    top.push_str("(export run)\n");
    top.push_str("(decl run : Int -> Int)\n(define (run x) (+ x 1))");
    out.push(("bench/top.gneiss".into(), top));
    out
}

#[test]
fn fr_p6_measured_speedup_and_subsequent_edit_chain() {
    let base = generated_project(6, 16);
    let files: BTreeMap<String, String> = base.iter().cloned().collect();
    let mut delta = LiveSession::from_sources_with_frontend(files.clone(), Rc::new(frontend()))
        .unwrap();
    let mut full = LiveSession::from_sources_with_frontend(files.clone(), Rc::new(frontend()))
        .unwrap();
    let mut edited: BTreeMap<String, String> = files;
    let module = edited["bench/m2.gneiss"].replace(
        "(define (f5 x) (+ x 5))",
        "(define (f5 x) (+ x (+ 5 1)))",
    );
    edited.insert("bench/m2.gneiss".into(), module);

    let delta_start = Instant::now();
    published(delta.define_form("bench.m2", "(define (f5 x) (+ x (+ 5 1)))"));
    let delta_elapsed = delta_start.elapsed();
    assert!(
        delta.last_publish_used_delta(),
        "body-only edit should use the delta path"
    );

    let full_start = Instant::now();
    published(full.load_project(edited));
    let full_elapsed = full_start.elapsed();
    assert!(!full.last_publish_used_delta());
    assert_eq!(delta.active_gen.id, full.active_gen.id);
    assert_core_parity(&delta, &full);
    for session in [&mut delta, &mut full] {
        assert_eq!(
            session.eval(Some("bench.m2"), "(f5 10)", None).unwrap().value,
            Value::Int(16)
        );
    }
    eprintln!(
        "FR-P6 warm define-form delta: {delta_elapsed:?}; full load_project: {full_elapsed:?}"
    );
    assert!(
        delta_elapsed < full_elapsed,
        "delta ({delta_elapsed:?}) must beat full publication ({full_elapsed:?})"
    );

    // Another body edit (a different SCC) must chain from the delta cache.
    published(delta.define_form("bench.m2", "(define (f7 x) (+ x (+ 7 1)))"));
    assert!(delta.last_publish_used_delta());
    assert_eq!(
        delta.eval(Some("bench.m2"), "(f7 10)", None).unwrap().value,
        Value::Int(18)
    );
}
