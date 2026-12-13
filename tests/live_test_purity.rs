//! Wave 2 Hunter 2: adversarial battle tests for Phase 1a Pillar 3.
//!
//! These tests try to break `define-test`, static + runtime purity, transitive
//! `RevisionId` [`TestKey`] caching, the `run-tests` wire op, and the interaction
//! of cached pure tests with static ML modules/functors.
//!
//! Every negative test asserts both the exact diagnostic/trap substring and the
//! exact half-open source span. A real failure here is a product bug: do not
//! weaken these assertions.

use gneiss::{
    core::ir::{CoreExpr, CoreProgram, CoreType, DefId, PrimType, TypeScheme},
    diag::Diagnostic,
    live::{
        protocol, splice, CompiledProject, EvalRequest, Frontend, LiveSession, PartialAnalysis,
        PublishOutcome, SeedFrontend, SelfHostedFrontend, TestResult, TestRunReport, TestStatus,
    },
    project::Sysroot,
    span::Span,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
};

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

fn self_hosted() -> Rc<SelfHostedFrontend> {
    Rc::new(SelfHostedFrontend::new(&sysroot(), true).unwrap())
}

fn session(sources: &[(&str, &str)]) -> LiveSession {
    LiveSession::from_sources_with_frontend(
        sources
            .iter()
            .map(|(name, source)| ((*name).to_owned(), (*source).to_owned()))
            .collect(),
        self_hosted(),
    )
    .unwrap()
}

fn reject(source: &str) -> Diagnostic {
    match LiveSession::from_sources_with_frontend(
        BTreeMap::from([("app".to_owned(), source.to_owned())]),
        self_hosted(),
    ) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("expected rejection for {source:?}"),
    }
}

fn published(outcome: PublishOutcome) {
    assert!(
        matches!(outcome, PublishOutcome::Published { .. }),
        "expected publication: {outcome:?}"
    );
}

fn find_test<'a>(report: &'a TestRunReport, module: &str, name: &str) -> &'a TestResult {
    report
        .tests
        .iter()
        .find(|test| test.module == module && test.name == name)
        .unwrap_or_else(|| panic!("missing test {module}.{name}: {report:?}"))
}

fn names<'a>(tests: impl IntoIterator<Item = &'a TestResult>) -> BTreeSet<String> {
    tests
        .into_iter()
        .map(|test| format!("{}.{}", test.module, test.name))
        .collect()
}

fn executed(report: &TestRunReport) -> BTreeSet<String> {
    names(report.tests.iter().filter(|test| !test.cached))
}

fn cached(report: &TestRunReport) -> BTreeSet<String> {
    names(report.tests.iter().filter(|test| test.cached))
}

fn expect(report: &TestRunReport, want_executed: &[&str], want_cached: &[&str]) {
    let expected: BTreeSet<String> = want_executed.iter().map(|name| (*name).to_owned()).collect();
    let hit: BTreeSet<String> = want_cached.iter().map(|name| (*name).to_owned()).collect();
    assert_eq!(executed(report), expected, "{report:?}");
    assert_eq!(cached(report), hit, "{report:?}");
}

fn span_of(source: &str, needle: &str) -> Span {
    let start = source
        .find(needle)
        .unwrap_or_else(|| panic!("missing {needle:?} in {source:?}"));
    Span::new(0, start, start + needle.len())
}

fn wire_string(text: &str) -> String {
    let mut out = String::from("\"");
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

// ---------------------------------------------------------------------------
// Scenario 1: four-hop transitive graph.
// ---------------------------------------------------------------------------

const GRAPH: &str = "(module app)\n\
(define (leaf u) 1)\n\
(define (mid1 u) (+ (leaf ()) 1))\n\
(define (mid2 u) (+ (mid1 ()) 1))\n\
(define (top u) (+ (mid2 ()) 1))\n\
(define (side u) 7)\n\
(define-test leaf (int= 1 (leaf ())))\n\
(define-test mid1 (int= 2 (mid1 ())))\n\
(define-test mid2 (int= 3 (mid2 ())))\n\
(define-test top (int= 4 (top ())))\n\
(define-test side (int= 7 (side ())))\n";

#[test]
fn four_hop_transitive_graph_invalidates_exactly_the_downstream_tests() {
    let mut live = session(&[("app", GRAPH)]);
    let first = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (first.passed, first.failed, first.cached, first.executed),
        (5, 0, 0, 5),
        "{first:?}"
    );
    expect(
        &first,
        &[
            "app.leaf",
            "app.mid1",
            "app.mid2",
            "app.top",
            "app.side",
        ],
        &[],
    );

    // Edit `mid2` only (a behavior-preserving Core change). Exactly `mid2` and
    // its sole consumer `top` must re-execute.
    published(live.define_form("app", "(define (mid2 u) (let [n (mid1 ())] (+ n 1)))"));
    assert_eq!(live.affected_test_count(), 2);
    let edited_mid = live.run_tests(None, true, false).unwrap();
    expect(&edited_mid, &["app.mid2", "app.top"], &["app.leaf", "app.mid1", "app.side"]);
    for test in &edited_mid.tests {
        assert_eq!(test.status, TestStatus::Pass, "{test:?}");
    }

    // Edit the graph root `leaf` only. Every test on the `leaf -> … -> top`
    // chain must re-execute; the disjoint `side` test stays cached.
    published(live.define_form("app", "(define (leaf u) (let [n 1] n))"));
    assert_eq!(live.affected_test_count(), 4);
    let edited_leaf = live.run_tests(None, true, false).unwrap();
    expect(
        &edited_leaf,
        &["app.leaf", "app.mid1", "app.mid2", "app.top"],
        &["app.side"],
    );
    for test in &edited_leaf.tests {
        assert_eq!(test.status, TestStatus::Pass, "{test:?}");
    }

    // An unrelated `side` edit must leave the whole `leaf -> top` chain cached.
    published(live.define_form("app", "(define (side u) (let [n 7] n))"));
    assert_eq!(live.affected_test_count(), 1);
    let edited_side = live.run_tests(None, true, false).unwrap();
    expect(
        &edited_side,
        &["app.side"],
        &["app.leaf", "app.mid1", "app.mid2", "app.top"],
    );
}

// ---------------------------------------------------------------------------
// Scenario 2: static ML modules, functor instantiation, and define-test.
// ---------------------------------------------------------------------------

const MODULES: &str = "(module app)\n\
(define-sig Ord (type T) (decl compare : T -> T -> Bool))\n\
(define-struct IntOrd (type T = Int)\n\
  (decl compare : T -> T -> Bool) (define compare int<=))\n\
(define-struct RevIntOrd (type T = Int)\n\
  (decl compare : T -> T -> Bool) (define (compare x y) (int<= y x)))\n\
(define-functor (MakeMap [K : Ord])\n\
  (type Key = K.T)\n\
  (define-type (Map v) Empty (Entry Key v))\n\
  (decl empty : Map v) (define empty Empty)\n\
  (decl singleton : Key -> v -> Map v)\n\
  (define (singleton key value) (Entry key value))\n\
  (decl compare-key : Key -> Key -> Bool)\n\
  (define (compare-key x y) (K.compare x y)))\n\
(define-struct IntMap (MakeMap IntOrd))\n\
(define-struct ReverseMap (MakeMap RevIntOrd))\n\
(define-test int-map-ok (IntMap.compare-key 1 2))\n\
(define-test rev-map-ok (ReverseMap.compare-key 2 1))\n";

fn map_type_ids(live: &LiveSession) -> BTreeMap<String, u64> {
    live.active_gen
        .types
        .values()
        .filter(|decl| decl.name.contains("Map"))
        .map(|decl| (decl.name.clone(), decl.id.0))
        .collect()
}

#[test]
fn functor_instance_test_keys_follow_the_argument_body_but_not_its_nominal_key() {
    let mut live = session(&[("app", MODULES)]);
    let baseline_types = map_type_ids(&live);
    assert!(!baseline_types.is_empty(), "expected instantiated Map types");
    let first = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (first.passed, first.failed, first.cached, first.executed),
        (2, 0, 0, 2),
        "{first:?}"
    );

    // Editing `IntOrd.compare`'s body changes the instance's Core revision (so
    // the `int-map-ok` TestKey) while leaving the functor instance identity and
    // `IntMap.Map` TypeId untouched.
    published(live.define_form(
        "app",
        "(define-struct IntOrd (type T = Int)\n\
           (decl compare : T -> T -> Bool) (define (compare x y) (int<= y x)))",
    ));
    assert_eq!(live.affected_test_count(), 1);
    assert_eq!(
        map_type_ids(&live),
        baseline_types,
        "functor Map TypeIds must be stable across a comparator-body edit"
    );

    let edited = live.run_tests(None, true, false).unwrap();
    expect(&edited, &["app.int-map-ok"], &["app.rev-map-ok"]);
    let int_map = find_test(&edited, "app", "int-map-ok");
    assert_eq!(int_map.status, TestStatus::Fail, "{int_map:?}");
    assert_eq!(int_map.reason.as_deref(), Some("test returned false"));
    let rev_map = find_test(&edited, "app", "rev-map-ok");
    assert_eq!(rev_map.status, TestStatus::Pass, "{rev_map:?}");
    assert!(rev_map.cached, "{rev_map:?}");
}

// ---------------------------------------------------------------------------
// Scenario 3a: three-hop host I/O is rejected statically at the test span.
// ---------------------------------------------------------------------------

const THREE_HOP_IO: &str = "(module app)\n\
(define (h2 u) (io-read-file \"x\"))\n\
(define (h1 u) (h2 ()))\n\
(define (t u) (h1 ()))\n\
(define-test deep (let [_ (t ())] true))\n";

#[test]
fn three_hop_transitive_host_io_is_rejected_at_the_test_span() {
    let diagnostic = reject(THREE_HOP_IO);
    assert!(
        diagnostic
            .message
            .contains("pure test cannot perform host I/O"),
        "{diagnostic:?}"
    );
    let form = "(define-test deep (let [_ (t ())] true))";
    assert_eq!(
        diagnostic.span,
        span_of(THREE_HOP_IO, form),
        "{diagnostic:?}"
    );
}

// ---------------------------------------------------------------------------
// Scenario 3b: higher-order / record-stored callbacks cannot smuggle host I/O.
// ---------------------------------------------------------------------------

const RECORD_SMUGGLE: &str = "(module app)\n\
(define-record (Cell a) [value : a])\n\
(define (run-it f) (let [_ (f ())] ()))\n\
(define (cell-call c) (run-it (cell-value c)))\n\
(define-test sneak\n\
  (let [_ (cell-call (Cell (fn [_] (io-println \"leak\"))))] true))\n";

#[test]
fn record_stored_callback_host_io_is_rejected_statically_at_the_primitive() {
    let diagnostic = reject(RECORD_SMUGGLE);
    assert!(
        diagnostic
            .message
            .contains("pure test cannot perform host I/O"),
        "{diagnostic:?}"
    );
    assert_eq!(
        diagnostic.span,
        span_of(RECORD_SMUGGLE, "io-println"),
        "{diagnostic:?}"
    );
}

/// A seed-backed frontend that appends hand-built `$test` definitions after the
/// self-hosted front end has already validated the real sources. The static
/// purity pass never sees the injected Core, so only `SandboxHostIo` can stop
/// the smuggled host capability.
struct InjectedTestFrontend {
    inner: SeedFrontend,
    body: &'static str,
}

impl Frontend for InjectedTestFrontend {
    fn compile_project(
        &self,
        sources: &BTreeMap<String, String>,
    ) -> gneiss::diag::Result<CompiledProject> {
        let mut project = self.inner.compile_project(sources)?;
        let scope = project.modules.get("app").cloned().unwrap();
        let globals = project
            .core
            .defs
            .iter()
            .map(|def| (def.id.clone(), def.scheme.clone()))
            .collect();
        let roots = BTreeMap::new();
        let request = EvalRequest {
            sources,
            module: "app",
            expr_source: &format!("(fn [u] {})", self.body),
            file_id: scope.file_id,
            module_scope: &scope,
            type_decls: &project.core.types,
            globals: &globals,
            roots: &roots,
        };
        let mut compiled = self.inner.compile_eval(&request)?;
        let mut def = compiled.defs.remove(0);
        def.id = DefId("app.$test.sneak".into());
        def.scheme = TypeScheme::mono(CoreType::fun(
            CoreType::Prim(PrimType::Unit),
            CoreType::Prim(PrimType::Bool),
        ));
        if let CoreExpr::Lam { param_ty, .. } = &mut def.body {
            *param_ty = CoreType::Prim(PrimType::Unit);
        }
        project.core.defs.push(def);
        Ok(project)
    }

    fn compile_eval(&self, req: &EvalRequest<'_>) -> gneiss::diag::Result<CoreProgram> {
        self.inner.compile_eval(req)
    }

    fn recover_project(
        &self,
        sources: &BTreeMap<String, String>,
        fallback_schemes: &BTreeMap<DefId, TypeScheme>,
    ) -> PartialAnalysis {
        self.inner.recover_project(sources, fallback_schemes)
    }
}

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-battle-test-purity-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sandbox_session(body: &'static str) -> LiveSession {
    LiveSession::from_sources_with_frontend(
        BTreeMap::from([(
            "app".to_owned(),
            "(module app)\n(define-record (Cell a) [value : a])\n\
             (define (run-it f) (let [_ (f ())] ()))\n\
             (define (cell-call c) (run-it (cell-value c)))\n"
                .to_owned(),
        )]),
        Rc::new(InjectedTestFrontend {
            inner: SeedFrontend,
            body,
        }),
    )
    .unwrap()
}

fn call_span(expr_source: &str, call: &str) -> Span {
    let start = expr_source
        .find(call)
        .unwrap_or_else(|| panic!("missing {call:?} in {expr_source:?}"));
    Span::new(0, start, start + call.len())
}

#[test]
fn record_stored_callback_is_mechanically_stopped_by_the_runtime_sandbox() {
    let temp = Temp::new();
    let leak = temp.path("leak.txt");
    let call = format!("(io-write-file {:?} \"leaked\")", leak.to_str().unwrap());
    let body = Box::leak(
        format!(
            "(let [cell (Cell (fn [_] {call}))] \
             (let [_ ((cell-value cell) ())] true))"
        )
        .into_boxed_str(),
    );
    let expr_source = format!("(fn [u] {body})");
    let expected = call_span(&expr_source, &call);
    let mut live = sandbox_session(body);
    let report = live.run_tests(None, true, false).unwrap();
    assert_eq!(report.failed, 1, "{report:?}");
    let test = find_test(&report, "app", "sneak");
    assert_eq!(
        test.reason.as_deref(),
        Some("host I/O is disabled in sandboxed evaluation"),
        "{test:?}"
    );
    assert_eq!(test.span, Some(expected), "{test:?}");
    assert!(!leak.exists(), "sandboxed test wrote {}", leak.display());
}

#[test]
fn closure_smuggled_write_is_mechanically_stopped_by_the_runtime_sandbox() {
    let temp = Temp::new();
    let leak = temp.path("closure-leak.txt");
    let call = format!("(io-write-file {:?} \"leaked\")", leak.to_str().unwrap());
    let body = Box::leak(
        format!("(let [f (fn [_] {call})] (let [_ (run-it f)] true))").into_boxed_str(),
    );
    let expr_source = format!("(fn [u] {body})");
    let expected = call_span(&expr_source, &call);
    let mut live = sandbox_session(body);
    let report = live.run_tests(None, true, false).unwrap();
    assert_eq!(report.failed, 1, "{report:?}");
    let test = find_test(&report, "app", "sneak");
    assert_eq!(
        test.reason.as_deref(),
        Some("host I/O is disabled in sandboxed evaluation"),
        "{test:?}"
    );
    assert_eq!(test.span, Some(expected), "{test:?}");
    assert!(!leak.exists(), "sandboxed test wrote {}", leak.display());
}

// ---------------------------------------------------------------------------
// Scenario 3c: a `define-test` and an ordinary `define` may share a name.
// ---------------------------------------------------------------------------

#[test]
fn define_test_and_define_may_share_a_name_without_collision() {
    let source = "(module app)\n\
                  (define same-name 42)\n\
                  (define-test same-name (int= 42 same-name))\n";
    let mut live = session(&[("app", source)]);
    let report = live.run_tests(None, true, false).unwrap();
    assert_eq!((report.passed, report.failed, report.executed), (1, 0, 1));
    assert_eq!(
        find_test(&report, "app", "same-name").status,
        TestStatus::Pass
    );
    let value = live.eval(Some("app"), "same-name", None).unwrap();
    assert_eq!(value.ty, CoreType::Prim(PrimType::Int));

    // Editing the value invalidates the same-named test; the test form itself
    // is untouched and the two splice kinds stay independent.
    published(live.define_form("app", "(define same-name 41)"));
    let edited = live.run_tests(None, true, false).unwrap();
    expect(&edited, &["app.same-name"], &[]);
    assert_eq!(
        find_test(&edited, "app", "same-name").status,
        TestStatus::Fail
    );
}

// ---------------------------------------------------------------------------
// Scenario 4: verdict flips and reverts are content-addressed cache hits.
// ---------------------------------------------------------------------------

const FLIP: &str = "(module app)\n\
(define (base u) 1)\n\
(define-test flip (int= 1 (base ())))\n";
const FLIP_V2: &str = "(define-test flip (int= 1 2))";
const FLIP_V3: &str = "(define-test flip (panic \"kaboom\"))";

#[test]
fn verdict_flips_and_reverts_reuse_the_content_addressed_verdict() {
    let mut live = session(&[("app", FLIP)]);
    let v1 = live.run_tests(None, true, false).unwrap();
    assert_eq!((v1.passed, v1.failed, v1.executed), (1, 0, 1));
    assert_eq!(find_test(&v1, "app", "flip").status, TestStatus::Pass);

    published(live.define_form("app", FLIP_V2));
    assert_eq!(live.affected_test_count(), 1);
    let v2 = live.run_tests(None, true, false).unwrap();
    expect(&v2, &["app.flip"], &[]);
    let fail = find_test(&v2, "app", "flip");
    assert_eq!(fail.status, TestStatus::Fail, "{fail:?}");
    assert_eq!(fail.reason.as_deref(), Some("test returned false"));

    published(live.define_form("app", FLIP_V3));
    assert_eq!(live.affected_test_count(), 1);
    let panic_form = "(panic \"kaboom\")";
    let span_source = live.active_gen.modules["app"].source.clone();
    let panic_span = span_of(&span_source, panic_form);
    let v3 = live.run_tests(None, true, false).unwrap();
    expect(&v3, &["app.flip"], &[]);
    let panic = find_test(&v3, "app", "flip");
    assert_eq!(panic.status, TestStatus::Fail, "{panic:?}");
    assert_eq!(panic.reason.as_deref(), Some("kaboom"));
    assert_eq!(panic.span, Some(panic_span), "{panic:?}");

    // Revert to v2: exact cache hit on the previous failing verdict.
    published(live.define_form("app", FLIP_V2));
    let back_to_v2 = live.run_tests(None, true, false).unwrap();
    expect(&back_to_v2, &[], &["app.flip"]);
    let fail = find_test(&back_to_v2, "app", "flip");
    assert!(fail.cached, "{fail:?}");
    assert_eq!(fail.status, TestStatus::Fail);
    assert_eq!(fail.reason.as_deref(), Some("test returned false"));

    // Revert to v1: exact cache hit on the original passing verdict.
    published(live.define_form("app", "(define-test flip (int= 1 (base ())))"));
    let back_to_v1 = live.run_tests(None, true, false).unwrap();
    expect(&back_to_v1, &[], &["app.flip"]);
    let pass = find_test(&back_to_v1, "app", "flip");
    assert!(pass.cached, "{pass:?}");
    assert_eq!(pass.status, TestStatus::Pass);

    // `fresh` bypasses the cache even when the key is present.
    let fresh = live.run_tests(None, true, true).unwrap();
    assert_eq!(
        (fresh.passed, fresh.failed, fresh.cached, fresh.executed),
        (1, 0, 0, 1),
        "{fresh:?}"
    );
    assert!(!find_test(&fresh, "app", "flip").cached);
}

// ---------------------------------------------------------------------------
// Scenario 5: `run-tests` wire protocol filtering, splicing, and recovery.
// ---------------------------------------------------------------------------

const MODULE_A: &str = "(module a)\n\
(define base 10)\n\
; alpha docs\n\
(define-test alpha (int= 10 base))\n";
const MODULE_B: &str = "(module b)\n\
(define (bee u) 20)\n\
(define-test beta (int= 20 (bee ())))\n";

fn assert_pass(response: &str, module: &str, name: &str) {
    assert!(
        response.contains(&format!(
            "(test \"{name}\" (module \"{module}\") (status pass)"
        )),
        "{response}"
    );
}

fn assert_fail(response: &str, module: &str, name: &str) {
    assert!(
        response.contains(&format!(
            "(test \"{name}\" (module \"{module}\") (status fail)"
        )),
        "{response}"
    );
}

#[test]
fn wire_run_tests_filters_splices_and_survives_unknown_modules() {
    let mut live = session(&[("a", MODULE_A), ("b", MODULE_B)]);

    // req 1: module filter, cold cache -> only a.alpha executes.
    let (first, _) = protocol::handle(&mut live, "(req 1 run-tests (module \"a\"))");
    assert!(first.contains("(passed 1)"), "{first}");
    assert!(first.contains("(failed 0)"), "{first}");
    assert!(first.contains("(cached 0)"), "{first}");
    assert!(first.contains("(executed 1)"), "{first}");
    assert_pass(&first, "a", "alpha");
    assert!(!first.contains("(module \"b\")"), "{first}");

    // req 2: only-affected over every module reuses a.alpha and runs b.beta.
    let (affected, _) = protocol::handle(&mut live, "(req 2 run-tests (only-affected true))");
    assert!(affected.contains("(passed 2)"), "{affected}");
    assert!(affected.contains("(cached 1)"), "{affected}");
    assert!(affected.contains("(executed 1)"), "{affected}");
    assert_pass(&affected, "a", "alpha");
    assert_pass(&affected, "b", "beta");

    // req 3: the full suite still uses the cache.
    let (full, _) = protocol::handle(&mut live, "(req 3 run-tests (only-affected false))");
    assert!(full.contains("(passed 2)"), "{full}");
    assert!(full.contains("(cached 2)"), "{full}");
    assert!(full.contains("(executed 0)"), "{full}");

    // Splice an updated `define-test` next to the sibling `define` and its
    // attached leading documentation.
    let update = "(define-test alpha (int= 11 base))";
    let (spliced, _) = protocol::handle(
        &mut live,
        &format!(
            "(req 10 define-form (module \"a\") (source {}))",
            wire_string(update)
        ),
    );
    assert!(spliced.contains("(affected-tests 1)"), "{spliced}");
    let source = live.active_gen.modules["a"].source.clone();
    assert!(source.contains("(define base 10)"), "{source}");
    assert!(source.contains(update), "{source}");
    assert_eq!(splice::docs(0, &source).unwrap()["alpha"], "alpha docs");

    // The new body is visible immediately: a.alpha re-executes and now fails.
    let (updated, _) = protocol::handle(&mut live, "(req 6 run-tests (module \"a\"))");
    assert!(updated.contains("(failed 1)"), "{updated}");
    assert!(updated.contains("(executed 1)"), "{updated}");
    assert_fail(&updated, "a", "alpha");

    // req 4: `fresh` re-executes the whole suite, bypassing the cache.
    let (fresh, _) = protocol::handle(&mut live, "(req 4 run-tests (fresh true))");
    assert!(fresh.contains("(cached 0)"), "{fresh}");
    assert!(fresh.contains("(executed 2)"), "{fresh}");
    assert_fail(&fresh, "a", "alpha");
    assert_pass(&fresh, "b", "beta");

    // req 5: an unknown module is a clean error, not a crash.
    let (missing, _) = protocol::handle(&mut live, "(req 5 run-tests (module \"nonexistent\"))");
    assert!(missing.contains("(err unknown-module"), "{missing}");
    assert!(missing.contains("unknown module nonexistent"), "{missing}");

    // The server survived and keeps answering structured requests.
    let (status, _) = protocol::handle(&mut live, "(req 7 status)");
    assert!(status.starts_with("(res 7 (ok"), "{status}");
    assert!(status.contains("(modules 2)"), "{status}");
}

// ---------------------------------------------------------------------------
// Scenario 6: a per-test fuel budget (B2)
// ---------------------------------------------------------------------------

#[test]
fn spinning_test_does_not_starve_the_next_test_of_fuel() {
    // B2: the fuel budget is per-test. `aaa-spin` (alphabetically first) drains
    // its own budget, but `zzz-ok` must still run with a fresh budget rather
    // than inheriting the exhausted fuel.
    const SOURCE: &str = "(module app)\n\
        (define (spin n) (spin n))\n\
        (define-test aaa-spin (spin 0))\n\
        (define-test zzz-ok (int= 1 1))\n";
    let mut live = session(&[("app", SOURCE)]);
    let report = live.run_tests(None, true, false).unwrap();
    assert_eq!((report.passed, report.failed, report.executed), (1, 1, 2), "{report:?}");

    let spin = find_test(&report, "app", "aaa-spin");
    assert_eq!(spin.status, TestStatus::Fail, "{spin:?}");
    assert_eq!(spin.reason.as_deref(), Some("execution fuel exhausted"));

    let ok = find_test(&report, "app", "zzz-ok");
    assert_eq!(ok.status, TestStatus::Pass, "{ok:?}");
    assert_eq!(ok.reason, None);
    assert!(!ok.cached, "zzz-ok must execute, not be a cache hit: {ok:?}");
}
