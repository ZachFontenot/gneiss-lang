//! Wave 2 adversarial battle tests for Phase 1a Pillars 1 & 2.
//!
//! These tests deliberately attack `InterfaceHash` early cutoff, the single-SCC
//! `define-form` delta fast path, and the `verify_delta` trust boundary with
//! realistic and hostile edits. Every negative case asserts both the diagnostic
//! text and the exact offending source slice (or exact span when it is stable).
//! Positive delta cases are compared with a fresh cold publication for Core,
//! revision identity, global slots, constants, and runtime behavior.

use gneiss::{
    core::{ir::*, sexp, verify},
    diag::Diagnostic,
    live::{
        canonical_scheme, frontend::SelfHostedFrontend, splice, CandidateId, Condition, GenId,
        LiveSession, PublishOutcome, RepairAction, RepairOutcome,
    },
    project::Sysroot,
    resolve,
    span::Span,
    types::infer,
    vm::{bytecode::Program, compile, heap::Value, vm::Vm},
};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    rc::Rc,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn sysroot() -> Sysroot {
    Sysroot {
        stdlib: root().join("stdlib"),
        tools: Some(root().join("tools")),
        compiler: Some(root().join("compiler")),
    }
}

fn frontend() -> Rc<SelfHostedFrontend> {
    // `true` disables the on-disk seed cache, matching the other Phase 1a tests.
    Rc::new(SelfHostedFrontend::new(&sysroot(), true).unwrap())
}

fn sources(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(path, text)| ((*path).to_owned(), (*text).to_owned()))
        .collect()
}

fn session(pairs: &[(&str, &str)]) -> LiveSession {
    LiveSession::from_sources_with_frontend(sources(pairs), frontend()).unwrap()
}

fn cold_session(pairs: &[(&str, &str)]) -> LiveSession {
    LiveSession::from_sources_with_frontend(sources(pairs), frontend()).unwrap()
}

fn published(outcome: PublishOutcome) -> GenId {
    match outcome {
        PublishOutcome::Published { new_gen, .. } => new_gen,
        other => panic!("expected a publication, got {other:?}"),
    }
}

fn rejection(outcome: PublishOutcome) -> Diagnostic {
    match outcome {
        PublishOutcome::Rejected { diagnostic } => diagnostic,
        PublishOutcome::NeedsRepair { conditions, .. } => conditions
            .into_iter()
            .find_map(|condition| match condition {
                Condition::CompileError { diagnostic } => Some(diagnostic),
                _ => None,
            })
            .expect("NeedsRepair must carry a compile diagnostic"),
        other => panic!("expected a rejection, got {other:?}"),
    }
}

fn needs_repair(outcome: PublishOutcome) -> (CandidateId, Vec<Condition>) {
    match outcome {
        PublishOutcome::NeedsRepair {
            candidate,
            conditions,
            ..
        } => (candidate, conditions),
        other => panic!("expected NeedsRepair, got {other:?}"),
    }
}

fn compile_condition(conditions: &[Condition]) -> Diagnostic {
    conditions
        .iter()
        .find_map(|condition| match condition {
            Condition::CompileError { diagnostic } => Some(diagnostic.clone()),
            _ => None,
        })
        .expect("expected a compile condition")
}

fn discard(live: &mut LiveSession, candidate: CandidateId) {
    let outcome = live
        .repair(RepairAction::Discard {
            candidate,
            expected_gen: live.active_gen.id,
        })
        .unwrap();
    assert!(
        matches!(outcome, RepairOutcome::Discarded(id) if id == candidate),
        "{outcome:?}"
    );
}

fn span_of(source: &str, needle: &str) -> Span {
    let start = source
        .find(needle)
        .unwrap_or_else(|| panic!("missing {needle:?} in {source:?}"));
    Span::new(0, start, start + needle.len())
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

/// Assert that a delta publication is bit-for-bit the same publication a fresh
/// cold compile of the edited sources would produce.
fn assert_core_parity(delta: &LiveSession, full: &LiveSession) {
    assert_eq!(
        delta.core().types,
        full.core().types,
        "nominal types must match"
    );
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
            delta.active_gen.revisions[&left.id], full.active_gen.revisions[&right.id],
            "revision differs for {}",
            left.id.0
        );
    }
    assert_eq!(delta.active_gen.revisions, full.active_gen.revisions);
    assert_eq!(
        delta.active_gen.table.definitions, full.active_gen.table.definitions,
        "global slots must match"
    );
    assert_eq!(
        delta.active_gen.constants, full.active_gen.constants,
        "constant values and slots must match"
    );
}

// ---------------------------------------------------------------------------
// Scenario 1: deltas with constant initializers, and live purity
// ---------------------------------------------------------------------------

const CONST_MODULE: &str = "(module app.math)\n\
    (export answer doubled)\n\
    (decl answer : Int)\n\
    (define answer 41)\n\
    (decl doubled : Unit -> Int)\n\
    (define (doubled _) (* answer 2))\n";

#[test]
fn delta_constant_initializer_matches_a_fresh_cold_publication() {
    let mut live = session(&[("app/math.gneiss", CONST_MODULE)]);
    assert_eq!(
        live.eval(Some("app.math"), "(doubled ())", None)
            .unwrap()
            .value,
        Value::Int(82)
    );

    let form = "(define answer 42)";
    let edited = splice::define_form(
        live.active_gen.modules["app.math"].file_id,
        &live.active_gen.modules["app.math"].source,
        form,
    )
    .unwrap();
    let before_gen = live.active_gen.id;
    let gen = published(live.define_form("app.math", form));
    assert_eq!(gen, GenId(before_gen.0 + 1));
    assert_eq!(
        live.eval(Some("app.math"), "(doubled ())", None)
            .unwrap()
            .value,
        Value::Int(84),
        "the edited constant must be recomputed and observed by the caller"
    );
    eprintln!(
        "constant edit used delta fast path: {}",
        live.last_publish_used_delta()
    );

    let mut full = cold_session(&[("app/math.gneiss", CONST_MODULE)]);
    published(full.load_project(sources(&[("app/math.gneiss", &edited)])));
    assert!(!full.last_publish_used_delta());
    assert_eq!(live.active_gen.id, full.active_gen.id);
    assert_core_parity(&live, &full);
    assert_eq!(
        live.eval(Some("app.math"), "(doubled ())", None)
            .unwrap()
            .value,
        Value::Int(84)
    );
}

#[test]
fn effectful_constant_delta_is_rejected_by_live_purity_without_side_effects() {
    let mut live = session(&[("app/math.gneiss", CONST_MODULE)]);
    let before = live.active_gen.clone();
    let codes = live.vm.code_store.live();
    let module = &live.active_gen.modules["app.math"];
    let form = "(define answer (let [_ (io-println \"sneaky\")] 42))";
    let candidate_source = splice::define_form(module.file_id, &module.source, form).unwrap();

    let outcome = live.define_form("app.math", form);
    let diagnostic = rejection(outcome);
    assert!(
        diagnostic
            .message
            .contains("live purity: app.math.answer contains io-println"),
        "{diagnostic:?}"
    );
    assert_eq!(
        diagnostic.span,
        span_of(&candidate_source, "io-println"),
        "{diagnostic:?}"
    );
    assert!(
        !live.last_publish_used_delta(),
        "a rejected effectful constant must not claim the delta path"
    );
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.vm.code_store.live(), codes);
    assert!(live.vm.stdout.is_empty(), "sneaky was printed");
    assert!(live.vm.stderr.is_empty());
    assert_eq!(
        live.eval(Some("app.math"), "(doubled ())", None)
            .unwrap()
            .value,
        Value::Int(82),
        "the active generation must keep the old pure constant"
    );
}

// ---------------------------------------------------------------------------
// Scenario 2: polymorphic alpha-renamed `decl`, and mutual-recursion SCCs
// ---------------------------------------------------------------------------

const POLY_MODULE: &str = "(module app.poly)\n\
    (export id use)\n\
    (decl id : a -> a)\n\
    (define (id x) x)\n\
    (decl use : Int -> Int)\n\
    (define (use n) (id n))\n";

#[test]
fn alpha_renamed_polymorphic_decl_keeps_retained_callers_and_cold_parity() {
    let mut live = session(&[("app/poly.gneiss", POLY_MODULE)]);
    live.eval(Some("app.poly"), "(fn [z] (id z))", Some("retained"))
        .unwrap();

    let batch = "(decl id : b -> b)\n(define (id y) y)";
    let edited = splice::define_form(
        live.active_gen.modules["app.poly"].file_id,
        &live.active_gen.modules["app.poly"].source,
        batch,
    )
    .unwrap();
    published(live.define_form("app.poly", batch));
    assert!(
        !live.last_publish_used_delta(),
        "a decl edit must be ineligible for the single-SCC value delta"
    );

    // The retained closure keeps the polymorphic binding alive across the edit.
    assert_eq!(
        live.eval(Some("app.poly"), "(retained 7)", None)
            .unwrap()
            .value,
        Value::Int(7)
    );
    assert_eq!(
        live.eval(Some("app.poly"), "(retained true)", None)
            .unwrap()
            .value,
        Value::Bool(true)
    );
    assert_eq!(
        live.eval(Some("app.poly"), "(use 5)", None).unwrap().value,
        Value::Int(5)
    );

    let mut full = cold_session(&[("app/poly.gneiss", POLY_MODULE)]);
    published(full.load_project(sources(&[("app/poly.gneiss", &edited)])));
    assert_eq!(live.active_gen.id, full.active_gen.id);
    assert_core_parity(&live, &full);
    // The edited declaration is alpha-equivalent to the original interface.
    let delta_scheme = live
        .core()
        .defs
        .iter()
        .find(|def| def.id.0 == "app.poly.id")
        .unwrap()
        .scheme
        .clone();
    let full_scheme = full
        .core()
        .defs
        .iter()
        .find(|def| def.id.0 == "app.poly.id")
        .unwrap()
        .scheme
        .clone();
    assert_eq!(
        canonical_scheme(&delta_scheme),
        canonical_scheme(&full_scheme)
    );
}

const SCC_MODULE: &str = "(module app.math)\n\
    (export double quad even? odd?)\n\
    (decl double : Int -> Int)\n\
    (define (double x) (+ x x))\n\
    (decl quad : Int -> Int)\n\
    (define (quad x) (double (double x)))\n\
    (decl even? : Int -> Bool)\n\
    (define (even? n) (if (int= n 0) true (odd? (- n 1))))\n\
    (decl odd? : Int -> Bool)\n\
    (define (odd? n) (if (int= n 0) false (even? (- n 1))))\n";

#[test]
fn mutual_recursion_scc_batch_edit_matches_cold_publication() {
    let mut live = session(&[("app/math.gneiss", SCC_MODULE)]);
    let scc = "(define (even? n) (if (int= n 0) (int= n n) (odd? (- n 1))))\n\
               (define (odd? n) (if (int= n 0) false (even? (- n 1))))";
    let edited = splice::define_form(
        live.active_gen.modules["app.math"].file_id,
        &live.active_gen.modules["app.math"].source,
        scc,
    )
    .unwrap();
    published(live.define_form("app.math", scc));
    assert!(
        live.last_publish_used_delta(),
        "a mutual-recursion SCC body edit must take the delta fast path"
    );
    assert_eq!(
        live.eval(Some("app.math"), "(even? 10)", None)
            .unwrap()
            .value,
        Value::Bool(true)
    );
    assert_eq!(
        live.eval(Some("app.math"), "(odd? 9)", None).unwrap().value,
        Value::Bool(true)
    );
    assert_eq!(
        live.eval(Some("app.math"), "(quad 3)", None).unwrap().value,
        Value::Int(12)
    );

    let mut full = cold_session(&[("app/math.gneiss", SCC_MODULE)]);
    published(full.load_project(sources(&[("app/math.gneiss", &edited)])));
    assert_eq!(live.active_gen.id, full.active_gen.id);
    assert_core_parity(&live, &full);
    assert_eq!(
        live.eval(Some("app.math"), "(even? 10)", None)
            .unwrap()
            .value,
        full.eval(Some("app.math"), "(even? 10)", None)
            .unwrap()
            .value
    );
}

// ---------------------------------------------------------------------------
// Scenario 3: an indirect non-function cycle through an unchanged sibling
// ---------------------------------------------------------------------------

const SIBLING_MODULE: &str = "(module app)\n\
    (decl f : Int)\n\
    (define f 1)\n\
    (decl g : Int -> Int)\n\
    (define (g x) (+ f x))\n";

#[test]
fn delta_rejects_non_function_cycle_through_unchanged_sibling() {
    let mut live = session(&[("app", SIBLING_MODULE)]);
    let before = live.active_gen.clone();
    let module = &live.active_gen.modules["app"];
    let form = "(define f g)";
    let candidate_source = splice::define_form(module.file_id, &module.source, form).unwrap();

    let outcome = live.define_form("app", form);
    let (candidate, conditions) = needs_repair(outcome);
    let diagnostic = compile_condition(&conditions);
    assert!(
        diagnostic
            .message
            .contains("recursive cycle contains non-function definition f"),
        "{diagnostic:?}"
    );
    assert_eq!(
        diagnostic.span,
        span_of(&candidate_source, "(define f g)"),
        "{diagnostic:?}"
    );
    assert!(!live.last_publish_used_delta());
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(
        live.eval(Some("app"), "(g 1)", None).unwrap().value,
        Value::Int(2)
    );
    discard(&mut live, candidate);
}

// ---------------------------------------------------------------------------
// Scenario 4: Pillar 2 + Pillar 3 (delta and cached `define-test`)
// ---------------------------------------------------------------------------

const TEST_MODULE: &str = "(module app)\n\
    (decl parse : String -> Bool)\n\
    (define (parse s) (str= s \"ok\"))\n\
    (decl query : String -> Bool)\n\
    (define (query s) (parse s))\n\
    (decl auth : String -> Bool)\n\
    (define (auth s) (str= s \"auth\"))\n\
    (define-test parse-ok (parse \"ok\"))\n\
    (define-test query-ok (query \"ok\"))\n\
    (define-test auth-ok (auth \"auth\"))\n";

#[test]
fn delta_and_define_test_compose_to_rerun_only_affected_tests() {
    let mut live = session(&[("app", TEST_MODULE)]);
    let first = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (first.passed, first.failed, first.cached, first.executed),
        (3, 0, 0, 3),
        "{first:?}"
    );

    let form = "(define (parse s) (if (str= s \"ok\") true false))";
    published(live.define_form("app", form));
    assert!(
        live.last_publish_used_delta(),
        "a body-only `parse` edit must take the delta fast path"
    );
    assert_eq!(
        live.affected_test_count(),
        2,
        "parse and query are affected"
    );

    let second = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (second.passed, second.failed, second.cached, second.executed),
        (3, 0, 1, 2),
        "{second:?}"
    );
    let executed: Vec<(&str, &str)> = second
        .tests
        .iter()
        .filter(|test| !test.cached)
        .map(|test| (test.module.as_str(), test.name.as_str()))
        .collect();
    assert_eq!(executed, [("app", "parse-ok"), ("app", "query-ok")]);
    let auth = second
        .tests
        .iter()
        .find(|test| test.name == "auth-ok")
        .unwrap();
    assert!(auth.cached, "auth must be a 0 ms cache hit: {auth:?}");
}

// ---------------------------------------------------------------------------
// Scenario 5: delta → incompatible scheme (NeedsRepair) → discard → delta
// ---------------------------------------------------------------------------

#[test]
fn chained_delta_repair_discard_then_delta_again() {
    let mut live = session(&[("app", "(module app)\n(define (f x) (+ x 1))\n")]);
    live.eval(Some("app"), "f", Some("retained")).unwrap();
    assert_eq!(
        live.eval(Some("app"), "(retained 1)", None).unwrap().value,
        Value::Int(2)
    );

    // 1. Compatible body edit: delta fast path.
    published(live.define_form("app", "(define (f x) (+ x (+ 1 0)))"));
    assert!(
        live.last_publish_used_delta(),
        "the first compatible edit must use the delta fast path"
    );
    assert_eq!(
        live.eval(Some("app"), "(retained 1)", None).unwrap().value,
        Value::Int(2)
    );

    // 2. Incompatible scheme edit: NeedsRepair and no delta claim.
    let (candidate, conditions) = needs_repair(live.define_form("app", "(define (f x) (not x))"));
    assert!(
        conditions.iter().any(|condition| matches!(
            condition,
            Condition::IncompatibleCaller { .. } | Condition::LiveClosureObstacle { .. }
        )),
        "the scheme edit must report an incompatible retained caller: {conditions:?}"
    );
    assert!(
        !live.last_publish_used_delta(),
        "an incompatible edit must fall back to the full repair path"
    );
    assert_eq!(
        live.eval(Some("app"), "(retained 1)", None).unwrap().value,
        Value::Int(2),
        "the live root keeps the last-good scheme"
    );

    // 3. Discard the candidate.
    discard(&mut live, candidate);
    assert_eq!(
        live.eval(Some("app"), "(retained 1)", None).unwrap().value,
        Value::Int(2)
    );

    // 4. Another compatible edit must cleanly hit the delta fast path again and
    //    preserve the live root. A terminal discarded candidate must not pin the
    //    session to the full publication path forever.
    published(live.define_form("app", "(define (f x) (+ x 3))"));
    assert!(
        live.last_publish_used_delta(),
        "a discarded repair candidate must not disable future delta publications"
    );
    assert_eq!(
        live.eval(Some("app"), "(retained 1)", None).unwrap().value,
        Value::Int(4)
    );
}

// ---------------------------------------------------------------------------
// Scenario 6: hostile InterfaceHash early-cutoff attacks
//
// These drive the real cached compiler service. A fresh base project is
// compiled first; the hostile edit is then run twice from that base cache: once
// with the stale consumer (expected to fail) and once with a corrected consumer
// plus an unchanged third module `app.c`. `app.c` imports `app.a` directly and
// is byte-identical across requests, so `app.c` being recompiled proves the
// edited module's InterfaceHash was busted rather than silently reused.
// ---------------------------------------------------------------------------

const CACHE_HARNESS: &str = r#"
(module cache_delta_harness)
(import gneiss.compiler.service as service)
(import gneiss.vec as vec)

(define (emit text)
  (io-println "@@@BEGIN@@@")
  (io-println text)
  (io-println "@@@END@@@"))

(define (run base broken fixed fresh)
  (let [(Pair r1 c1) (service.handle-project-cached None base)
        (Pair r2 _) (service.handle-project-cached c1 broken)
        (Pair r3 _) (service.handle-project-cached c1 fixed)
        (Pair r4 _) (service.handle-project-cached None fresh)]
    (emit r1)
    (emit r2)
    (emit r3)
    (emit r4)
    0))

(define (main args)
  (run
    (vec-get 0 args)
    (vec-get 1 args)
    (vec-get 2 args)
    (vec-get 3 args)))
"#;

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-battle-cache-delta-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, source: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, source).unwrap();
        path
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn harness() -> &'static Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let temp = Temp::new();
        let path = temp.write("harness.gneiss", CACHE_HARNESS);
        let resolved = resolve::load_with_roots(
            &path,
            &[
                root().join("compiler"),
                root().join("tools"),
                root().join("stdlib"),
            ],
        )
        .unwrap();
        let core = infer::infer(&resolved).unwrap();
        verify::verify(&core).unwrap();
        compile::compile(&core).unwrap()
    })
}

fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn request(entry: &str, pairs: &[(&str, &str)]) -> String {
    let mut out = format!("(compile-project (entry {}) (sources (", quote(entry));
    for (index, (path, text)) in pairs.iter().enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(&format!("({} {})", quote(path), quote(text)));
    }
    out.push_str(")))");
    out
}

/// Compile `base` cold, then run `broken` and `fixed` from the base cache, and
/// finally run `fixed` cold. Returns the four response texts in that order.
fn run_sequence(base: &str, broken: &str, fixed: &str) -> Vec<String> {
    let mut vm = Vm::new(harness().clone());
    let exit = vm
        .run(
            &DefId("cache_delta_harness.main".into()),
            &[
                base.to_owned(),
                broken.to_owned(),
                fixed.to_owned(),
                fixed.to_owned(),
            ],
        )
        .unwrap();
    assert_eq!(exit, 0, "{}", vm.stderr);
    let mut results = Vec::new();
    let mut current: Option<String> = None;
    for line in vm.stdout.lines() {
        match line {
            "@@@BEGIN@@@" => current = Some(String::new()),
            "@@@END@@@" => results.push(current.take().unwrap()),
            _ => {
                if let Some(text) = current.as_mut() {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(line);
                }
            }
        }
    }
    assert_eq!(results.len(), 4, "{}", vm.stdout);
    results
}

type Node = gneiss::syntax::lexer::Sexp;

fn list(node: &Node) -> &[Node] {
    match &node.kind {
        gneiss::syntax::lexer::SexpKind::List(_, children) => children,
        _ => panic!("expected list: {node:?}"),
    }
}
fn head(node: &Node) -> Option<&str> {
    match &node.kind {
        gneiss::syntax::lexer::SexpKind::List(_, children) => {
            children.first().and_then(|node| node.atom())
        }
        gneiss::syntax::lexer::SexpKind::Atom(text) => Some(text),
        _ => None,
    }
}
fn tag<'a>(node: &'a Node, name: &str) -> &'a Node {
    list(node)
        .iter()
        .find(|item| head(item) == Some(name))
        .unwrap_or_else(|| panic!("missing tag {name}: {node:?}"))
}
fn field<'a>(node: &'a Node, name: &str) -> &'a Node {
    list(node)
        .iter()
        .skip(1)
        .find_map(|item| {
            let children = list(item);
            if children.is_empty() {
                None
            } else {
                (children[0].atom() == Some(name)).then(|| &children[1])
            }
        })
        .unwrap_or_else(|| panic!("missing {name}: {node:?}"))
}
fn parse_response(text: &str) -> Node {
    let forms = gneiss::syntax::lexer::read(0, text).unwrap();
    assert_eq!(forms.len(), 1, "{text}");
    forms.into_iter().next().unwrap()
}
fn ok(text: &str) -> Node {
    let node = parse_response(text);
    assert_eq!(head(&node), Some("ok"), "{text}");
    node
}
fn text(node: &Node) -> String {
    match &node.kind {
        gneiss::syntax::lexer::SexpKind::Atom(text) => text.clone(),
        gneiss::syntax::lexer::SexpKind::Lit(Literal::String(text)) => text.clone(),
        gneiss::syntax::lexer::SexpKind::Lit(Literal::Int(n)) => n.to_string(),
        _ => panic!("expected text: {node:?}"),
    }
}
fn integer(node: &Node) -> usize {
    match &node.kind {
        gneiss::syntax::lexer::SexpKind::Lit(Literal::Int(n)) => *n as usize,
        gneiss::syntax::lexer::SexpKind::Atom(text) => text.parse().unwrap(),
        _ => panic!("expected integer: {node:?}"),
    }
}
fn strings(node: &Node) -> Vec<String> {
    list(node).iter().map(text).collect()
}
fn names(node: &Node, which: &str) -> Vec<String> {
    strings(field(tag(node, "recheck"), which))
}
fn interfaces(node: &Node) -> BTreeMap<String, String> {
    list(field(tag(node, "recheck"), "interfaces"))
        .iter()
        .map(|entry| {
            let pair = list(entry);
            (text(&pair[0]), text(&pair[1]))
        })
        .collect()
}
fn core(text: &str) -> CoreProgram {
    let node = ok(text);
    let core_node = field(&node, "core");
    let raw = &text[core_node.span.start as usize..core_node.span.end as usize];
    let program = sexp::parse_core(0, raw).unwrap();
    verify::verify(&program).unwrap();
    program
}
fn run_main(program: CoreProgram, entry: &str) -> i64 {
    let mut vm = Vm::new(compile::compile(&program).unwrap());
    vm.run(&DefId(entry.into()), &[])
        .unwrap_or_else(|trap| panic!("{entry} trapped: {trap:?}"))
}

struct ErrorDiagnostic {
    start: usize,
    end: usize,
    message: String,
}

fn error_diagnostic(response: &str) -> ErrorDiagnostic {
    let node = parse_response(response);
    assert_eq!(head(&node), Some("err"), "{response}");
    let diagnostic = list(&node)[1].clone();
    let span = list(tag(&diagnostic, "span"));
    ErrorDiagnostic {
        start: integer(&span[2]),
        end: integer(&span[3]),
        message: text(field(&diagnostic, "message")),
    }
}

fn assert_error(response: &str, reason: &str, source: &str, offending: &str) -> ErrorDiagnostic {
    let diagnostic = error_diagnostic(response);
    assert!(
        diagnostic.message.contains(reason),
        "expected {reason:?} in {:?}",
        diagnostic.message
    );
    assert_eq!(
        &source[diagnostic.start..diagnostic.end],
        offending,
        "offending span must be exactly {offending:?}: {}",
        diagnostic.message
    );
    let expected_start = source
        .find(offending)
        .unwrap_or_else(|| panic!("missing {offending:?} in {source:?}"));
    assert_eq!(diagnostic.start, expected_start);
    diagnostic
}

#[test]
fn interface_hash_private_helper_captured_by_exported_functor_busts_consumer() {
    let a_base = "(module app.a)\n\
        (export UnitSig U Make)\n\
        (define-sig UnitSig)\n\
        (define-struct U)\n\
        (define (helper x) (+ x 1))\n\
        (define-functor (Make [K : UnitSig])\n\
          (decl run : Int -> Int)\n\
          (define (run x) (helper x)))\n";
    let a_edited = a_base.replace("(+ x 1)", "(* x 2)");
    let b = "(module app.b)\n\
        (import app.a)\n\
        (export main)\n\
        (define-struct M (app.a.Make app.a.U))\n\
        (decl main : [String] -> Int)\n\
        (define (main _) (M.run 10))\n";

    let base = request("app.b", &[("app/a.gneiss", a_base), ("app/b.gneiss", b)]);
    let edited = request("app.b", &[("app/a.gneiss", &a_edited), ("app/b.gneiss", b)]);
    let responses = run_sequence(&base, &edited, &edited);
    let cold = ok(&responses[0]);
    let warm = ok(&responses[1]);
    assert_ne!(
        interfaces(&warm).get("app.a"),
        interfaces(&cold).get("app.a"),
        "a private helper captured by an exported functor must bust the interface"
    );
    assert!(
        names(&warm, "compiled").iter().any(|name| name == "app.b"),
        "the downstream functor consumer must recompile: {}",
        responses[1]
    );
    assert_eq!(
        run_main(core(&responses[1]), "app.b.main"),
        20,
        "the consumer must run the updated private helper"
    );
    assert_eq!(core(&responses[1]), core(&responses[3]));
}

#[test]
fn interface_hash_record_field_rename_busts_and_stale_consumer_fails() {
    let a_base = "(module app.a)\n\
        (export Color Box)\n\
        (define-type Color Red Blue)\n\
        (define-record Box [x : Int])\n";
    let a_edited = a_base.replace("[x : Int]", "[x2 : Int]");
    let b_stale = "(module app.b)\n\
        (import app.a)\n\
        (export main)\n\
        (decl main : [String] -> Int)\n\
        (define (main _) (app.a.box-x (app.a.Box 1)))\n";
    let b_fixed = b_stale.replace("box-x", "box-x2");
    let c = "(module app.c)\n\
        (import app.a)\n\
        (export main)\n\
        (decl main : [String] -> Int)\n\
        (define (main _) (match app.a.Red [app.a.Red 1] [app.a.Blue 2]))\n";

    let base = request(
        "app.b",
        &[
            ("app/a.gneiss", a_base),
            ("app/b.gneiss", b_stale),
            ("app/c.gneiss", c),
        ],
    );
    let broken = request(
        "app.b",
        &[
            ("app/a.gneiss", &a_edited),
            ("app/b.gneiss", b_stale),
            ("app/c.gneiss", c),
        ],
    );
    let fixed = request(
        "app.b",
        &[
            ("app/a.gneiss", &a_edited),
            ("app/b.gneiss", &b_fixed),
            ("app/c.gneiss", c),
        ],
    );

    let responses = run_sequence(&base, &broken, &fixed);
    assert_error(&responses[1], "unknown value", b_stale, "app.a.box-x");
    assert!(
        responses[1].contains("box-x"),
        "the failure must name the removed accessor: {}",
        responses[1]
    );

    let cold = ok(&responses[0]);
    let warm = ok(&responses[2]);
    assert_ne!(
        interfaces(&warm).get("app.a"),
        interfaces(&cold).get("app.a"),
        "renaming a record field must bust the interface hash"
    );
    assert!(
        names(&warm, "compiled").iter().any(|name| name == "app.c"),
        "an unchanged direct importer must recompile after the hash bust: {}",
        responses[2]
    );
    assert_eq!(run_main(core(&responses[2]), "app.b.main"), 1);
    assert_eq!(core(&responses[2]), core(&responses[3]));
}

#[test]
fn interface_hash_transparent_to_sealed_view_busts_and_blocks_constructor_access() {
    let a_base = "(module app.a)\n\
        (export BoxSig Color Box)\n\
        (define-type Color Red Blue)\n\
        (define-sig BoxSig (type Item))\n\
        (define-struct Source (type Item = Color))\n\
        (define-struct Box : BoxSig Source)\n";
    let a_edited = a_base.replace(": BoxSig Source", ":seal BoxSig Source");
    let b_stale = "(module app.b)\n\
        (import app.a)\n\
        (export main)\n\
        (decl main : [String] -> Int)\n\
        (decl color : app.a.Box.Item)\n\
        (define color app.a.Red)\n\
        (define (main _) (match color [app.a.Red 1] [app.a.Blue 2]))\n";
    let b_fixed = "(module app.b)\n\
        (import app.a)\n\
        (export main)\n\
        (decl main : [String] -> Int)\n\
        (define (main _) (match app.a.Red [app.a.Red 1] [app.a.Blue 2]))\n";
    let c = "(module app.c)\n\
        (import app.a)\n\
        (export main)\n\
        (decl main : [String] -> Int)\n\
        (define (main _) (match app.a.Blue [app.a.Red 1] [app.a.Blue 2]))\n";

    let base = request(
        "app.b",
        &[
            ("app/a.gneiss", a_base),
            ("app/b.gneiss", b_stale),
            ("app/c.gneiss", c),
        ],
    );
    let broken = request(
        "app.b",
        &[
            ("app/a.gneiss", &a_edited),
            ("app/b.gneiss", b_stale),
            ("app/c.gneiss", c),
        ],
    );
    let fixed = request(
        "app.b",
        &[
            ("app/a.gneiss", &a_edited),
            ("app/b.gneiss", b_fixed),
            ("app/c.gneiss", c),
        ],
    );

    let responses = run_sequence(&base, &broken, &fixed);
    let diagnostic = error_diagnostic(&responses[1]);
    assert!(
        diagnostic
            .message
            .contains("abstract type equation is not exposed"),
        "sealing must reject the stale constructor use: {:?}",
        diagnostic.message
    );
    let offending = "(define color app.a.Red)";
    assert_eq!(
        &b_stale[diagnostic.start..diagnostic.end],
        offending,
        "the sealed constructor access must fail at the offending definition: {:?}",
        diagnostic.message
    );
    assert_eq!(
        diagnostic.start,
        b_stale.find(offending).unwrap(),
        "{:?}",
        diagnostic.message
    );

    let cold = ok(&responses[0]);
    let warm = ok(&responses[2]);
    assert_ne!(
        interfaces(&warm).get("app.a"),
        interfaces(&cold).get("app.a"),
        "changing a transparent view to a sealed view must bust the interface hash"
    );
    assert!(
        names(&warm, "compiled").iter().any(|name| name == "app.c"),
        "an unchanged direct importer must recompile after the hash bust: {}",
        responses[2]
    );
    assert_eq!(run_main(core(&responses[2]), "app.b.main"), 1);
    assert_eq!(core(&responses[2]), core(&responses[3]));
}

#[test]
fn interface_hash_removed_export_busts_and_stale_consumer_fails() {
    let a_base = "(module app.a)\n\
        (export f g)\n\
        (decl f : Int)\n\
        (define f 7)\n\
        (decl g : Int)\n\
        (define g 9)\n";
    let a_edited = a_base.replace("(export f g)", "(export f)");
    let b_stale = "(module app.b)\n\
        (import app.a)\n\
        (export main)\n\
        (decl main : [String] -> Int)\n\
        (define (main _) app.a.g)\n";
    let b_fixed = b_stale.replace("app.a.g", "app.a.f");
    let c = "(module app.c)\n\
        (import app.a)\n\
        (export main)\n\
        (decl main : [String] -> Int)\n\
        (define (main _) app.a.f)\n";

    let base = request(
        "app.b",
        &[
            ("app/a.gneiss", a_base),
            ("app/b.gneiss", b_stale),
            ("app/c.gneiss", c),
        ],
    );
    let broken = request(
        "app.b",
        &[
            ("app/a.gneiss", &a_edited),
            ("app/b.gneiss", b_stale),
            ("app/c.gneiss", c),
        ],
    );
    let fixed = request(
        "app.b",
        &[
            ("app/a.gneiss", &a_edited),
            ("app/b.gneiss", &b_fixed),
            ("app/c.gneiss", c),
        ],
    );

    let responses = run_sequence(&base, &broken, &fixed);
    let diagnostic = error_diagnostic(&responses[1]);
    assert!(
        diagnostic.message.contains("unknown value `app.a.g`"),
        "removing an export must fail the stale consumer: {:?}",
        diagnostic.message
    );
    assert_eq!(
        &b_stale[diagnostic.start..diagnostic.end],
        "app.a.g",
        "{:?}",
        diagnostic.message
    );
    assert_eq!(
        diagnostic.start,
        b_stale.find("app.a.g").unwrap(),
        "{:?}",
        diagnostic.message
    );

    let cold = ok(&responses[0]);
    let warm = ok(&responses[2]);
    assert_ne!(
        interfaces(&warm).get("app.a"),
        interfaces(&cold).get("app.a"),
        "removing an export must bust the interface hash"
    );
    assert!(
        names(&warm, "compiled").iter().any(|name| name == "app.c"),
        "an unchanged direct importer must recompile after the hash bust: {}",
        responses[2]
    );
    assert_eq!(run_main(core(&responses[2]), "app.b.main"), 7);
    assert_eq!(core(&responses[2]), core(&responses[3]));
}

// ---------------------------------------------------------------------------
// Scenario 7: repeated delta stability under GC
// ---------------------------------------------------------------------------

#[test]
fn thirty_consecutive_delta_edits_stay_on_the_fast_path_and_collect_cleanly() {
    let mut live = session(&[(
        "app",
        "(module app)\n(decl step : Int -> Int)\n(define (step x) (+ x 0))\n",
    )]);
    for n in 1..=30 {
        let form = format!("(define (step x) (+ x {n}))");
        published(live.define_form("app", &form));
        assert!(
            live.last_publish_used_delta(),
            "edit {n} must use the delta fast path"
        );
        assert_eq!(
            live.eval(Some("app"), "(step 10)", None).unwrap().value,
            Value::Int(10 + n),
            "edit {n} must evaluate the new body"
        );
    }

    let revisions_before = live.revisions.len();
    let report = live.gc_revisions();
    assert!(
        report.revisions_freed > 0,
        "consecutive delta edits must leave reclaimable revisions: {report:?} (had {revisions_before})"
    );
    assert_eq!(report.live_revisions, live.active_gen.revisions.len());
    assert!(
        report.live_code_chunks >= 1,
        "the active body must remain live: {report:?}"
    );
    let second = live.gc_revisions();
    assert_eq!(
        second.revisions_freed, 0,
        "a second GC immediately after must find nothing stale: {second:?}"
    );
    assert_eq!(
        live.eval(Some("app"), "(step 10)", None).unwrap().value,
        Value::Int(40),
        "GC must not disturb the live generation"
    );
}

// ---------------------------------------------------------------------------
// Scenario 8: regression tests for Wave 2 blockers and important fixes
// ---------------------------------------------------------------------------

#[test]
fn dependent_constant_is_reinitialized_after_delta_publication() {
    // B1: editing `base` must recompute the dependent constant `d`, not leave it
    // uninitialized. The delta clears every transitive dependent (including the
    // non-function constant `d`) but must also re-initialize them all.
    const MODULE: &str = "(module app)\n\
        (export base d)\n\
        (decl base : Int)\n\
        (define base 1)\n\
        (decl d : Int)\n\
        (define d (+ base 1))\n";
    let mut live = session(&[("app", MODULE)]);
    assert_eq!(
        live.eval(Some("app"), "d", None).unwrap().value,
        Value::Int(2)
    );

    let form = "(define base 2)";
    let edited = splice::define_form(
        live.active_gen.modules["app"].file_id,
        &live.active_gen.modules["app"].source,
        form,
    )
    .unwrap();
    published(live.define_form("app", form));
    assert!(
        live.last_publish_used_delta(),
        "editing the constant base must take the delta fast path"
    );
    assert_eq!(
        live.eval(Some("app"), "d", None).unwrap().value,
        Value::Int(3),
        "the dependent constant must be re-initialized, not trap as uninitialized"
    );

    let mut full = cold_session(&[("app", MODULE)]);
    published(full.load_project(sources(&[("app", &edited)])));
    assert_eq!(live.active_gen.id, full.active_gen.id);
    assert_core_parity(&live, &full);
    assert_eq!(
        live.eval(Some("app"), "d", None).unwrap().value,
        Value::Int(3)
    );
}

#[test]
fn paired_decl_and_define_edit_uses_the_delta_fast_path() {
    // I2: a `C-c C-c` on a standard `(decl f : ...) (define (f x) ...)` pair
    // must not fall back to full compilation.
    const MODULE: &str = "(module app)\n\
        (export f)\n\
        (decl f : Int -> Int)\n\
        (define (f x) (+ x 1))\n";
    let mut live = session(&[("app", MODULE)]);
    let batch = "(decl f : Int -> Int)\n(define (f x) (+ x 2))";
    let edited = splice::define_form(
        live.active_gen.modules["app"].file_id,
        &live.active_gen.modules["app"].source,
        batch,
    )
    .unwrap();
    published(live.define_form("app", batch));
    assert!(
        live.last_publish_used_delta(),
        "a paired decl + define edit must take the delta fast path"
    );
    assert_eq!(
        live.eval(Some("app"), "(f 10)", None).unwrap().value,
        Value::Int(12)
    );

    let mut full = cold_session(&[("app", MODULE)]);
    published(full.load_project(sources(&[("app", &edited)])));
    assert_eq!(live.active_gen.id, full.active_gen.id);
    assert_core_parity(&live, &full);
    assert_eq!(
        live.eval(Some("app"), "(f 10)", None).unwrap().value,
        Value::Int(12)
    );
}
