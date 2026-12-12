//! Phase 1a Wave 1.5: self-hosted `define-test` frontend and cached pure tests.
//!
//! Positive cases drive real `(define-test …)` source through
//! [`SelfHostedFrontend`] + [`LiveSession`] + the `run-tests` wire op. Negative
//! cases assert the exact diagnostic substring and the exact half-open source
//! span. The runtime-sandbox case injects a Core test through a seed-backed
//! frontend so host I/O can only be stopped by `SandboxHostIo`, and the
//! interface-hash case drives the real cached compiler service directly.

use gneiss::{
    core::ir::{CoreExpr, CoreProgram, CoreType, DefId, PrimType, TypeScheme},
    diag::Diagnostic,
    live::{
        protocol, CompiledProject, EvalRequest, Frontend, LiveSession, PartialAnalysis,
        PublishOutcome, SeedFrontend, SelfHostedFrontend, TestResult, TestRunReport, TestStatus,
    },
    project::Sysroot,
    span::Span,
    vm::{bytecode::Program, compile, vm::Vm},
};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    rc::Rc,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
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

fn span_of(source: &str, needle: &str) -> Span {
    let start = source
        .find(needle)
        .unwrap_or_else(|| panic!("missing {needle:?} in {source:?}"));
    Span::new(0, start, start + needle.len())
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

const TEXT: &str = r#"(module text)
(define (parse s) (str= s "ok"))
(define (query s) (parse s))
(define (render s) (not (parse s)))
(define-test parse-ok
  (cond [(parse "ok") true] [:else false]))
(define-test query-ok (query "ok"))
(define-test export-ok (render "nope"))
"#;

const AUTH: &str = r#"(module auth)
(define (valid s) (str= s "token"))
(define-test auth-ok (valid "token"))
"#;

#[test]
fn fr_p7_p8_p9_transitive_test_keys_are_content_addressed() {
    let mut live = session(&[("text", TEXT), ("auth", AUTH)]);

    let first = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (first.passed, first.failed, first.cached, first.executed),
        (4, 0, 0, 4),
        "{first:?}"
    );

    // FR-P7: a body edit to `parse` invalidates exactly the tests whose
    // transitive RevisionId closure contains it. `auth` is a 0 ms cache hit.
    published(live.define_form("text", "(define (parse s) (if (str= s \"ok\") true false))"));
    assert_eq!(live.affected_test_count(), 3);
    let edited = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (edited.passed, edited.failed, edited.cached, edited.executed),
        (4, 0, 1, 3),
        "{edited:?}"
    );
    for name in ["parse-ok", "query-ok", "export-ok"] {
        let test = find_test(&edited, "text", name);
        assert!(!test.cached, "{name} should rerun: {test:?}");
        assert_eq!(test.status, TestStatus::Pass);
    }
    let auth = find_test(&edited, "auth", "auth-ok");
    assert!(auth.cached, "auth should be a cache hit: {auth:?}");
    assert_eq!(auth.elapsed_us, 0);

    // FR-P8: whitespace-only reformatting leaves every TestKey unchanged.
    published(live.define_form(
        "text",
        "(define (parse s)\n  (if (str= s \"ok\")\n    true\n    false))",
    ));
    assert_eq!(live.affected_test_count(), 0);
    let formatted = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (formatted.passed, formatted.cached, formatted.executed),
        (4, 4, 0),
        "{formatted:?}"
    );

    // A comment-only module reload is also cache neutral.
    let current = live.active_gen.modules["text"].source.clone();
    published(live.load_module(None, &format!("{current}\n; comment-only edit\n")));
    assert_eq!(live.affected_test_count(), 0);
    let commented = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (commented.cached, commented.executed),
        (4, 0),
        "{commented:?}"
    );

    // FR-P9: reverting to the original body is an old-TestKey cache hit.
    published(live.define_form("text", "(define (parse s) (str= s \"ok\"))"));
    let reverted = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (
            reverted.passed,
            reverted.failed,
            reverted.cached,
            reverted.executed
        ),
        (4, 0, 4, 0),
        "{reverted:?}"
    );
    for test in &reverted.tests {
        assert!(test.cached, "reverted test should be cached: {test:?}");
    }
}

const SPLICE: &str = r#"(module app)
(define (ok x) (int= x x))
(define-test initial (ok 1))
"#;

#[test]
fn fr_p10_define_test_splices_over_the_wire_and_formats_canonically() {
    let mut live = session(&[("app", SPLICE)]);
    let baseline = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (baseline.passed, baseline.cached, baseline.executed),
        (1, 0, 1),
        "{baseline:?}"
    );

    // A fresh test can be spliced next to ordinary functions.
    published(live.define_form("app", "(define-test fresh (int= 1 1))"));
    assert_eq!(live.affected_test_count(), 1);
    let added = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (added.passed, added.cached, added.executed),
        (2, 1, 1),
        "{added:?}"
    );

    // Editing it re-runs exactly that test and reports a real failure.
    published(live.define_form("app", "(define-test fresh (int= 1 2))"));
    assert_eq!(live.affected_test_count(), 1);
    let failing = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (
            failing.passed,
            failing.failed,
            failing.cached,
            failing.executed
        ),
        (1, 1, 1, 1),
        "{failing:?}"
    );
    let fresh = find_test(&failing, "app", "fresh");
    assert_eq!(fresh.status, TestStatus::Fail);
    assert_eq!(fresh.reason.as_deref(), Some("test returned false"));

    // The wire op reports structured counts; `fresh true` re-executes all.
    let (wire, _) = protocol::handle(
        &mut live,
        "(req 1 run-tests (module \"app\") (only-affected false))",
    );
    assert!(wire.contains("(passed 1)"), "{wire}");
    assert!(wire.contains("(failed 1)"), "{wire}");
    assert!(wire.contains("(cached 2)"), "{wire}");
    assert!(wire.contains("(executed 0)"), "{wire}");
    let (wire, _) = protocol::handle(&mut live, "(req 2 run-tests (module \"app\") (fresh true))");
    assert!(wire.contains("(cached 0)"), "{wire}");
    assert!(wire.contains("(executed 2)"), "{wire}");
    assert!(
        wire.contains("(test \"fresh\" (module \"app\") (status fail) (cached false)"),
        "{wire}"
    );

    // `define-test` formats exactly like `define`, idempotently.
    live.set_sysroot(sysroot());
    let canonical = live
        .format_source("( define-test fresh (int= 1 2) )")
        .unwrap();
    assert_eq!(canonical, "(define-test fresh (int= 1 2))\n");
    assert_eq!(live.format_source(&canonical).unwrap(), canonical);
    let block = live
        .format_source("(define-test check (if true (int= 0 0) false))")
        .unwrap();
    assert_eq!(block, "(define-test check\n  (if true (int= 0 0) false))\n");
    assert_eq!(live.format_source(&block).unwrap(), block);
}

#[test]
fn fr_n4_define_test_rejects_non_bool_bodies_at_the_body_span() {
    let source = "(module app)\n(define-test bad 42)\n";
    let diagnostic = reject(source);
    assert!(
        diagnostic
            .message
            .contains("define-test body must have type Bool"),
        "{diagnostic:?}"
    );
    assert_eq!(diagnostic.span, span_of(source, "42"), "{diagnostic:?}");
}

#[test]
fn duplicate_define_test_names_fail_at_the_name_span() {
    let source = "(module app)\n(define-test t true)\n(define-test t false)\n";
    let diagnostic = reject(source);
    assert!(
        diagnostic.message.contains("duplicate definition"),
        "{diagnostic:?}"
    );
    let start = source.rfind("t false").unwrap();
    assert_eq!(
        diagnostic.span,
        Span::new(0, start, start + 1),
        "{diagnostic:?}"
    );
}

#[test]
fn define_test_names_must_be_lowercase_identifiers() {
    let source = "(module app)\n(define-test Bad true)\n";
    let diagnostic = reject(source);
    assert!(
        diagnostic
            .message
            .contains("expected lowercase binding name"),
        "{diagnostic:?}"
    );
    assert_eq!(diagnostic.span, span_of(source, "Bad"), "{diagnostic:?}");
}

#[test]
fn define_test_is_file_top_level_only() {
    let form = "(define-test t true)";
    let source = format!("(module app)\n(define (f u) {form} true)\n");
    let diagnostic = reject(&source);
    assert!(
        diagnostic.message.contains("malformed special form"),
        "{diagnostic:?}"
    );
    assert_eq!(diagnostic.span, span_of(&source, form), "{diagnostic:?}");

    let source = format!("(module app)\n(define x (let [] {form} true))\n");
    let diagnostic = reject(&source);
    assert!(
        diagnostic.message.contains("malformed special form"),
        "{diagnostic:?}"
    );
    assert_eq!(diagnostic.span, span_of(&source, form), "{diagnostic:?}");
}

#[test]
fn sandbox_capability_calls_reach_the_concurrency_stub() {
    let call = "(mock-clock 0)";
    let source = format!("(module app)\n(define-test clock-test (int= 0 (clock-now-ms {call})))\n");
    let mut live = session(&[("app", &source)]);
    let results = live.run_tests(None, true, false).unwrap();
    let test = find_test(&results, "app", "clock-test");
    assert_eq!(test.status, TestStatus::Fail);
    assert_eq!(
        test.reason.as_deref(),
        Some("concurrency runtime not implemented yet")
    );
    assert_eq!(test.span, Some(span_of(&source, call)));
}

#[test]
fn fr_n5_define_test_rejects_direct_and_transitive_host_io_statically() {
    let direct = "(module app)\n(define-test t (let [_ (io-println \"hi\")] true))\n";
    let diagnostic = reject(direct);
    assert!(
        diagnostic
            .message
            .contains("pure test cannot perform host I/O"),
        "{diagnostic:?}"
    );
    assert_eq!(
        diagnostic.span,
        span_of(direct, "io-println"),
        "{diagnostic:?}"
    );

    let form = "(define-test t (let [_ (helper ())] true))";
    let indirect = format!("(module app)\n(define (helper u) (io-read-file \"x\"))\n{form}\n");
    let diagnostic = reject(&indirect);
    assert!(
        diagnostic
            .message
            .contains("pure test cannot perform host I/O"),
        "{diagnostic:?}"
    );
    assert_eq!(diagnostic.span, span_of(&indirect, form), "{diagnostic:?}");
}

/// A seed-backed frontend that injects one hand-built `$test` definition whose
/// body smuggles `io-read-file` through a higher-order closure. The self-hosted
/// static purity pass never sees this Core, so only `SandboxHostIo` can stop it.
struct SandboxSmuggleFrontend {
    inner: SeedFrontend,
}

impl Frontend for SandboxSmuggleFrontend {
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
            expr_source: "(fn [u] (let [_ (run-it (fn [_] (io-read-file \"sneak\")))] true))",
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

#[test]
fn fr_n5_indirect_host_io_smuggled_through_a_closure_traps_in_the_sandbox() {
    let frontend = SandboxSmuggleFrontend {
        inner: SeedFrontend,
    };
    let mut live = LiveSession::from_sources_with_frontend(
        BTreeMap::from([(
            "app".to_owned(),
            "(module app)\n(define (run-it f) (f ()))\n".to_owned(),
        )]),
        Rc::new(frontend),
    )
    .unwrap();
    let report = live.run_tests(None, true, false).unwrap();
    assert_eq!(report.failed, 1, "{report:?}");
    let test = find_test(&report, "app", "sneak");
    assert_eq!(test.status, TestStatus::Fail);
    assert_eq!(
        test.reason.as_deref(),
        Some("host I/O is disabled in sandboxed evaluation"),
        "{test:?}"
    );
}

#[test]
fn fr_n6_non_terminating_tests_are_fuel_bounded_and_leave_the_server_responsive() {
    let source = "(module app)\n\
                  (define (spin n) (spin (+ n 1)))\n\
                  (define-test forever (spin 0))\n";
    let mut live = session(&[("app", source)]);
    let report = live.run_tests(None, true, false).unwrap();
    assert_eq!(report.failed, 1, "{report:?}");
    let test = find_test(&report, "app", "forever");
    assert_eq!(test.status, TestStatus::Fail);
    assert_eq!(
        test.reason.as_deref(),
        Some("execution fuel exhausted"),
        "{test:?}"
    );

    // The trap is a verdict, not a stuck session.
    let value = live.eval(Some("app"), "(+ 1 2)", None).unwrap();
    assert_eq!(value.static_type.as_deref(), Some("Int"));
    assert_eq!(value.ty, CoreType::Prim(PrimType::Int));
    let second = live.run_tests(None, true, false).unwrap();
    assert_eq!(second.cached, 1, "{second:?}");
    assert_eq!(second.executed, 0, "{second:?}");
}

#[test]
fn fr_n7_panic_failures_are_cached_and_invalidate_with_a_transitive_dependency() {
    let source = "(module app)\n\
                  (define (boom-helper u) (panic \"boom\"))\n\
                  (define-test boom (boom-helper ()))\n";
    let mut live = session(&[("app", source)]);
    let panic_message = "(module app)\n\
                         (define (boom-helper u) (panic \"boom\"))\n\
                         (define-test boom (boom-helper ()))\n";
    let panic_span = span_of(panic_message, "(panic \"boom\")");

    let first = live.run_tests(None, true, false).unwrap();
    let test = find_test(&first, "app", "boom");
    assert_eq!(test.status, TestStatus::Fail);
    assert_eq!(test.reason.as_deref(), Some("boom"));
    assert_eq!(test.span, Some(panic_span), "{test:?}");
    assert!(!test.cached);

    let unchanged = live.run_tests(None, true, false).unwrap();
    let cached = find_test(&unchanged, "app", "boom");
    assert!(cached.cached, "{cached:?}");
    assert_eq!(cached.reason.as_deref(), Some("boom"));
    assert_eq!(cached.span, Some(panic_span));

    published(live.define_form("app", "(define (boom-helper u) (panic \"boom2\"))"));
    assert_eq!(live.affected_test_count(), 1);
    let changed = live.run_tests(None, true, false).unwrap();
    let changed_test = find_test(&changed, "app", "boom");
    assert!(!changed_test.cached, "{changed_test:?}");
    assert_eq!(changed_test.reason.as_deref(), Some("boom2"));

    published(live.define_form("app", "(define (boom-helper u) (panic \"boom\"))"));
    let reverted = live.run_tests(None, true, false).unwrap();
    let reverted_test = find_test(&reverted, "app", "boom");
    assert!(reverted_test.cached, "{reverted_test:?}");
    assert_eq!(reverted_test.reason.as_deref(), Some("boom"));
}

// ---------------------------------------------------------------------------
// InterfaceHash interaction: a private define-test in `a` is not public
// surface, so adding/editing/removing it leaves `a` and downstream `b`
// interface-stable. This drives the real cached compiler service directly so
// the additive `recheck` fingerprint field is observable.
// ---------------------------------------------------------------------------

const HARNESS: &str = r#"
(module define_test_harness)
(import gneiss.compiler.service as service)
(import gneiss.vec as vec)

(define (emit text)
  (io-println "@@@BEGIN@@@")
  (io-println text)
  (io-println "@@@END@@@"))

(define (run base added edited removed)
  (let [(Pair r1 c1) (service.handle-project-cached None base)
        (Pair r2 c2) (service.handle-project-cached c1 added)
        (Pair r3 c3) (service.handle-project-cached c2 edited)
        (Pair r4 _) (service.handle-project-cached c3 removed)]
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

fn harness() -> &'static Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let temp = Temp::new();
        let path = temp.write("harness.gneiss", HARNESS);
        let resolved = gneiss::resolve::load_with_roots(
            &path,
            &[
                root().join("compiler"),
                root().join("tools"),
                root().join("stdlib"),
            ],
        )
        .unwrap();
        let core = gneiss::types::infer::infer(&resolved).unwrap();
        gneiss::core::verify::verify(&core).unwrap();
        compile::compile(&core).unwrap()
    })
}

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-define-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, source: &str) -> PathBuf {
        let path = self.0.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, source).unwrap();
        path
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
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

fn request(entry: &str, sources: &[(&str, &str)]) -> String {
    let mut out = format!("(compile-project (entry {}) (sources (", quote(entry));
    for (index, (path, text)) in sources.iter().enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(&format!("({} {})", quote(path), quote(text)));
    }
    out.push_str(")))");
    out
}

fn run_sequence(base: &str, added: &str, edited: &str, removed: &str) -> Vec<String> {
    let mut vm = Vm::new(harness().clone());
    let exit = vm
        .run(
            &DefId("define_test_harness.main".into()),
            &[
                base.to_owned(),
                added.to_owned(),
                edited.to_owned(),
                removed.to_owned(),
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
fn payload(node: &Node) -> &Node {
    let children = list(node);
    assert!(children.len() >= 2, "expected tagged payload: {node:?}");
    &children[1]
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
        gneiss::syntax::lexer::SexpKind::Lit(gneiss::core::ir::Literal::String(text)) => {
            text.clone()
        }
        gneiss::syntax::lexer::SexpKind::Lit(gneiss::core::ir::Literal::Int(n)) => n.to_string(),
        _ => panic!("expected text: {node:?}"),
    }
}
fn strings(node: &Node) -> Vec<String> {
    list(node).iter().map(text).collect()
}
fn interfaces(node: &Node) -> BTreeMap<String, String> {
    list(node)
        .iter()
        .map(|entry| {
            let parts = list(entry);
            (text(&parts[0]), text(&parts[1]))
        })
        .collect()
}

#[test]
fn define_test_changes_do_not_bust_module_interfaces_for_downstream_consumers() {
    let a_base = "(module a)\n(export f)\n(define (f x) (+ x 1))\n";
    let b = "(module b)\n(import a)\n(export g)\n(define (g x) (a.f x))\n";
    let a_added = "(module a)\n(export f)\n(define (f x) (+ x 1))\n\
                   (define-test a-test (int= 2 (f 1)))\n";
    let a_edited = "(module a)\n(export f)\n(define (f x) (+ x 1))\n\
                    (define-test a-test (int= 3 (f 2)))\n";
    let a_removed = a_base;

    let responses = run_sequence(
        &request("b", &[("a.gneiss", a_base), ("b.gneiss", b)]),
        &request("b", &[("a.gneiss", a_added), ("b.gneiss", b)]),
        &request("b", &[("a.gneiss", a_edited), ("b.gneiss", b)]),
        &request("b", &[("a.gneiss", a_removed), ("b.gneiss", b)]),
    );

    let first = ok(&responses[0]);
    let baseline = interfaces(payload(tag(tag(&first, "recheck"), "interfaces")));
    assert_eq!(baseline.len(), 2, "{baseline:?}");

    for (index, response) in responses.iter().enumerate().skip(1) {
        let node = ok(response);
        let recheck = tag(&node, "recheck");
        let current = interfaces(payload(tag(recheck, "interfaces")));
        assert_eq!(
            current.get("a"),
            baseline.get("a"),
            "stage {index} changed a's InterfaceHash: {baseline:?} vs {current:?}"
        );
        assert_eq!(
            current.get("b"),
            baseline.get("b"),
            "stage {index} changed b's InterfaceHash: {baseline:?} vs {current:?}"
        );
        let reused = strings(payload(tag(recheck, "reused")));
        assert!(
            reused.iter().any(|name| name == "b"),
            "stage {index} should reuse downstream b: {reused:?}"
        );
    }
}
