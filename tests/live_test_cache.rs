//! Phase 1a Pillar 3: content-addressed pure live test verdicts.
use gneiss::{
    core::ir::*,
    live::{
        compute_test_key, protocol, splice, test_name_parts, CompiledProject, EvalRequest,
        Frontend, LiveSession, PartialAnalysis, PublishOutcome, SeedFrontend, TestKey, TestStatus,
        TestVerdict, TestVerdictCache,
    },
    span::Span,
    vm::bytecode::RevisionId,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    rc::Rc,
    sync::{
        atomic::AtomicBool,
        Arc,
    },
};

const ORIGINAL: &str = "(module app)\n\
(define (parse s) (str= s \"ok\"))\n\
(define (query s) (parse s))\n\
(define (emit s) (not (parse s)))\n\
(define (auth s) (str= s \"auth\"))\n";

/// Compile ordinary seed modules, then elaborate `$test` definitions the way
/// the Wave 1.5 self-hosted parser will: `<module>.$test.<name> : Unit -> Bool`.
struct TestFrontend {
    inner: SeedFrontend,
    tests: Vec<(String, String, String)>,
}
impl TestFrontend {
    fn new(tests: &[(&str, &str, &str)]) -> Self {
        Self {
            inner: SeedFrontend,
            tests: tests
                .iter()
                .map(|(module, name, expr)| {
                    ((*module).into(), (*name).into(), (*expr).into())
                })
                .collect(),
        }
    }
}
impl Frontend for TestFrontend {
    fn compile_project(&self, sources: &BTreeMap<String, String>) -> gneiss::diag::Result<CompiledProject> {
        let mut project = self.inner.compile_project(sources)?;
        for (module, name, expr) in &self.tests {
            let scope = project.modules.get(module).cloned().ok_or_else(|| {
                gneiss::diag::Diagnostic::new(
                    Span::default(),
                    format!("unknown test module {module}"),
                )
            })?;
            let globals = project
                .core
                .defs
                .iter()
                .map(|def| (def.id.clone(), def.scheme.clone()))
                .collect();
            let types = project.core.types.clone();
            let roots = BTreeMap::new();
            let wrapped = format!("(fn [u] (if true {expr} false))");
            let request = EvalRequest {
                sources,
                module,
                expr_source: &wrapped,
                file_id: scope.file_id,
                module_scope: &scope,
                type_decls: &types,
                globals: &globals,
                roots: &roots,
            };
            let mut compiled = self.inner.compile_eval(&request)?;
            let mut def = compiled.defs.remove(0);
            def.id = DefId(format!("{module}.$test.{name}"));
            def.scheme = TypeScheme::mono(CoreType::fun(
                CoreType::Prim(PrimType::Unit),
                CoreType::Prim(PrimType::Bool),
            ));
            if let CoreExpr::Lam { param_ty, .. } = &mut def.body {
                *param_ty = CoreType::Prim(PrimType::Unit);
            }
            project.core.defs.push(def);
        }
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

fn session(source: &str, tests: &[(&str, &str, &str)]) -> LiveSession {
    let sources = BTreeMap::from([("app".to_string(), source.to_string())]);
    LiveSession::from_sources_with_frontend(sources, Rc::new(TestFrontend::new(tests))).unwrap()
}

fn published(outcome: PublishOutcome) {
    assert!(
        matches!(outcome, PublishOutcome::Published { .. }),
        "expected publication: {outcome:?}"
    );
}

fn executed_names(report: &gneiss::live::TestRunReport) -> BTreeSet<String> {
    report
        .tests
        .iter()
        .filter(|test| !test.cached)
        .map(|test| format!("{}.{}", test.module, test.name))
        .collect()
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

#[test]
fn test_name_parts_and_test_keys_are_deterministic() {
    assert_eq!(
        test_name_parts(&DefId("app.$test.parse-empty".into())),
        Some(("app", "parse-empty"))
    );
    assert_eq!(test_name_parts(&DefId("app.parse".into())), None);
    assert_eq!(test_name_parts(&DefId(".$test.name".into())), None);
    assert_eq!(test_name_parts(&DefId("app.$test.".into())), None);

    let def = CoreDef {
        id: DefId("app.$test.sample".into()),
        scheme: TypeScheme::mono(CoreType::fun(
            CoreType::Prim(PrimType::Unit),
            CoreType::Prim(PrimType::Bool),
        )),
        body: CoreExpr::Lam {
            param: LocalId(0),
            param_ty: CoreType::Prim(PrimType::Unit),
            body: Box::new(CoreExpr::Lit {
                val: Literal::Bool(true),
                span: Span::default(),
            }),
            span: Span::default(),
        },
        deps: vec![],
        span: Span::default(),
    };
    let program = CoreProgram {
        types: vec![],
        defs: vec![def.clone()],
    };
    let revisions = BTreeMap::from([(def.id.clone(), RevisionId(7))]);
    assert_eq!(
        compute_test_key(&def, &program, &revisions),
        compute_test_key(&def, &program, &revisions)
    );
    let mut changed = revisions.clone();
    changed.insert(def.id.clone(), RevisionId(8));
    assert_ne!(
        compute_test_key(&def, &program, &revisions),
        compute_test_key(&def, &program, &changed)
    );
}

#[test]
fn verdict_cache_lru_is_deterministic_and_bounded() {
    let pass = |elapsed_us| TestVerdict::Pass { elapsed_us };
    let mut first = TestVerdictCache::with_capacity(3);
    let mut second = TestVerdictCache::with_capacity(3);
    for cache in [&mut first, &mut second] {
        cache.insert(TestKey(1), pass(1));
        cache.insert(TestKey(2), pass(2));
        cache.insert(TestKey(3), pass(3));
        assert!(cache.lookup(TestKey(1)).is_some());
        assert!(cache.lookup(TestKey(3)).is_some());
        cache.insert(TestKey(4), pass(4));
    }
    assert_eq!(first.len(), 3);
    assert_eq!(second.len(), 3);
    for key in [1, 2, 3, 4] {
        assert_eq!(
            first.contains(TestKey(key)),
            second.contains(TestKey(key)),
            "key {key}"
        );
    }
    assert!(!first.contains(TestKey(2)), "least-recently-used evicted");
    assert!(first.contains(TestKey(1)));
    assert!(first.contains(TestKey(3)));
    assert!(first.contains(TestKey(4)));

    let mut insertion_order = TestVerdictCache::with_capacity(2);
    insertion_order.insert(TestKey(10), pass(1));
    insertion_order.insert(TestKey(11), pass(2));
    insertion_order.insert(TestKey(12), pass(3));
    assert!(!insertion_order.contains(TestKey(10)));
    assert!(insertion_order.contains(TestKey(11)));
    assert!(insertion_order.contains(TestKey(12)));

    let mut default = TestVerdictCache::new();
    assert_eq!(default.capacity(), 4096);
    for key in 0..5000 {
        default.insert(TestKey(key), pass(key));
    }
    assert_eq!(default.len(), 4096);
    assert!(!default.contains(TestKey(0)));
    assert!(default.contains(TestKey(4999)));
}

#[test]
fn editing_parse_reruns_only_affected_tests() {
    let tests = [
        ("app", "parse", "(parse \"ok\")"),
        ("app", "query", "(query \"ok\")"),
        ("app", "emit", "(emit \"nope\")"),
        ("app", "auth", "(auth \"auth\")"),
    ];
    let mut live = session(ORIGINAL, &tests);

    let first = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        (first.passed, first.failed, first.cached, first.executed),
        (4, 0, 0, 4)
    );
    assert_eq!(
        executed_names(&first),
        ["app.auth", "app.emit", "app.parse", "app.query"]
            .map(String::from)
            .into_iter()
            .collect()
    );

    published(live.define_form(
        "app",
        "(define (parse s) (if (str= s \"ok\") true false))",
    ));
    assert_eq!(live.affected_test_count(), 3);
    let second = live.run_tests(None, true, false).unwrap();
    assert_eq!(
        executed_names(&second),
        ["app.emit", "app.parse", "app.query"]
            .map(String::from)
            .into_iter()
            .collect()
    );
    assert_eq!((second.cached, second.executed), (1, 3));
    let auth = second.tests.iter().find(|test| test.name == "auth").unwrap();
    assert!(auth.cached);
    assert_eq!(auth.status, TestStatus::Pass);

    // A comment-only edit changes no revision and therefore runs nothing.
    let source = live.active_gen.modules["app"].source.clone();
    let commented = source.replace(
        "(define (query s) (parse s))",
        "; commentary\n(define (query s) (parse s))",
    );
    published(live.load_module(None, &commented));
    assert_eq!(live.affected_test_count(), 0);
    let cached = live.run_tests(None, true, false).unwrap();
    assert_eq!((cached.cached, cached.executed), (4, 0));
    assert!(cached.tests.iter().all(|test| test.cached));

    // Reverting to the original body is still a cache hit.
    published(live.define_form("app", "(define (parse s) (str= s \"ok\"))"));
    let reverted = live.run_tests(None, true, false).unwrap();
    assert_eq!((reverted.cached, reverted.executed), (4, 0));
    assert!(reverted.tests.iter().all(|test| test.cached));
}

#[test]
fn failures_are_cached_until_a_transitive_dependency_changes() {
    let source = "(module app)\n\
(define (boom u) (panic \"boom\"))\n\
(define (apply-thunk f) (f ()))\n\
(define (smuggle u) (io-read-file \"x\"))\n\
(define (spin u) (spin u))\n";
    let tests = [
        ("app", "boom", "(boom ())"),
        ("app", "direct", "(panic \"boom\")"),
        ("app", "smuggle", "(match (apply-thunk smuggle) [(Ok _) true] [(Err _) false])"),
        ("app", "spin", "(spin ())"),
    ];
    let mut live = session(source, &tests);
    let report = live.run_tests(None, true, false).unwrap();
    assert_eq!((report.passed, report.failed), (0, 4));
    let boom = report.tests.iter().find(|test| test.name == "boom").unwrap();
    assert_eq!(boom.status, TestStatus::Fail);
    assert_eq!(boom.reason.as_deref(), Some("boom"));
    let panic_form = "(panic \"boom\")";
    let start = source.find(panic_form).unwrap();
    assert_eq!(boom.span, Some(Span::new(0, start, start + panic_form.len())));
    let direct = report
        .tests
        .iter()
        .find(|test| test.name == "direct")
        .unwrap();
    assert_eq!(direct.reason.as_deref(), Some("boom"));
    assert!(direct.span.is_some());
    let smuggle = report
        .tests
        .iter()
        .find(|test| test.name == "smuggle")
        .unwrap();
    assert_eq!(
        smuggle.reason.as_deref(),
        Some("host I/O is disabled in sandboxed evaluation")
    );
    let spin = report.tests.iter().find(|test| test.name == "spin").unwrap();
    assert_eq!(spin.reason.as_deref(), Some("execution fuel exhausted"));

    let cached = live.run_tests(None, true, false).unwrap();
    assert_eq!((cached.cached, cached.executed), (4, 0));
    assert!(cached.tests.iter().all(|test| test.cached));

    // Changing `boom` invalidates only the boom test.
    published(live.define_form("app", "(define (boom u) false)"));
    let changed = live.run_tests(None, true, false).unwrap();
    assert_eq!(executed_names(&changed), ["app.boom"].map(String::from).into_iter().collect());
    let boom = changed.tests.iter().find(|test| test.name == "boom").unwrap();
    assert!(!boom.cached);
    assert_eq!(boom.reason.as_deref(), Some("test returned false"));

    // Reverting restores the content-addressed panic verdict from cache.
    published(live.define_form("app", "(define (boom u) (panic \"boom\"))"));
    let reverted = live.run_tests(None, true, false).unwrap();
    let boom = reverted.tests.iter().find(|test| test.name == "boom").unwrap();
    assert!(boom.cached);
    assert_eq!(boom.reason.as_deref(), Some("boom"));
    assert_eq!(boom.span, Some(Span::new(0, start, start + panic_form.len())));
}

#[test]
fn interrupted_verdicts_are_not_cached() {
    let mut live = session(
        "(module app)\n(define (count n) (if (int= n 0) true (count (- n 1))))\n",
        &[("app", "count", "(count 2000)")],
    );
    live.vm.cancel = Some(Arc::new(AtomicBool::new(true)));
    let interrupted = live.run_tests(None, true, false).unwrap();
    assert_eq!(interrupted.failed, 1);
    assert_eq!(
        interrupted.tests[0].reason.as_deref(),
        Some("execution interrupted")
    );
    assert!(!interrupted.tests[0].cached);

    live.vm.cancel = Some(Arc::new(AtomicBool::new(false)));
    let rerun = live.run_tests(None, true, false).unwrap();
    assert_eq!((rerun.passed, rerun.executed, rerun.cached), (1, 1, 0));
    assert_eq!(rerun.tests[0].status, TestStatus::Pass);
}

#[test]
fn wire_run_tests_reports_counts_cache_and_affected_tests() {
    let tests = [
        ("app", "parse", "(parse \"ok\")"),
        ("app", "query", "(query \"ok\")"),
        ("app", "emit", "(emit \"nope\")"),
        ("app", "auth", "(auth \"auth\")"),
    ];
    let mut live = session(ORIGINAL, &tests);
    let (response, _) = protocol::handle(&mut live, "(req 1 run-tests)");
    assert!(response.starts_with("(res 1 (ok (tests "), "{response}");
    assert!(response.contains("(passed 4)"), "{response}");
    assert!(response.contains("(failed 0)"), "{response}");
    assert!(response.contains("(cached 0)"), "{response}");
    assert!(response.contains("(executed 4)"), "{response}");
    assert!(response.contains("(test \"auth\" (module \"app\") (status pass) (cached false)"), "{response}");

    let (fresh, _) = protocol::handle(&mut live, "(req 2 run-tests (fresh true))");
    assert!(fresh.contains("(executed 4)"), "{fresh}");

    let edit = "(define (parse s) (if (str= s \"ok\") true false))";
    let (published, _) = protocol::handle(
        &mut live,
        &format!(
            "(req 3 define-form (module \"app\") (source {}))",
            wire_string(edit)
        ),
    );
    assert!(published.contains("(affected-tests 3)"), "{published}");

    let (affected, _) =
        protocol::handle(&mut live, "(req 4 run-tests (module \"app\") (only-affected false))");
    assert!(affected.contains("(cached 1)"), "{affected}");
    assert!(affected.contains("(executed 3)"), "{affected}");

    let (missing, _) = protocol::handle(&mut live, "(req 5 run-tests (module \"missing\"))");
    assert!(missing.contains("(err unknown-module"), "{missing}");
}

#[test]
fn splice_treats_define_test_as_a_distinct_kind_and_formats_it() {
    let source = "(module app)\n\
(define (f x) x)\n\
; test docs\n\
(define-test t (f 1))\n\
(define sibling 2)\n";
    let edited = splice::define_form(0, source, "(define-test t (f 2))").unwrap();
    assert_eq!(
        edited,
        source.replace("(define-test t (f 1))", "(define-test t (f 2))")
    );
    assert_eq!(splice::docs(0, &edited).unwrap()["t"], "test docs");
    assert!(edited.contains("(define sibling 2)"));

    // A value and a test may share a name; they are distinct splice kinds.
    let both = splice::define_form(0, &edited, "(define t 5)").unwrap();
    assert!(both.contains("(define-test t (f 2))"));
    assert!(both.ends_with("(define t 5)\n"));

    let duplicate = "(define-test t true) (define-test t false)";
    let error = splice::define_form(7, source, duplicate).unwrap_err();
    assert!(error.message.contains("duplicate named top-level form"));
    assert_eq!(
        error.span,
        Span::new(7, "(define-test t true)".len() + 1, duplicate.len())
    );

    let mut live = LiveSession::from_sources(BTreeMap::new()).unwrap();
    live.set_cache_disabled(true);
    live.set_sysroot(gneiss::project::Sysroot {
        stdlib: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stdlib"),
        tools: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools")),
        compiler: None,
    });
    let messy = "( define-test parse-empty (int= 0 (vec-len [])) )";
    let formatted = live.format_source(messy).unwrap();
    assert_eq!(
        formatted,
        "(define-test parse-empty (int= 0 (vec-len [])))\n"
    );
    assert_eq!(live.format_source(&formatted).unwrap(), formatted);
    let block = live
        .format_source("(define-test check (if true (int= 0 0) false))")
        .unwrap();
    assert_eq!(
        block,
        "(define-test check\n  (if true (int= 0 0) false))\n"
    );
}
