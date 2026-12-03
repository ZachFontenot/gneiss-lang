//! Recovery through the live policy and validation at the Rust trust boundary.
#[path = "support/harness.rs"]
mod wire;

use gneiss::{
    core::ir::{DefId, TypeScheme},
    live::{GenId, LiveSession},
    span::Span,
};
use std::collections::BTreeMap;
use wire::{boot, ok, parse, Node};

fn conditions(result: Node) -> Vec<Node> {
    assert_eq!(result.list()[0].text(), "needs-repair");
    assert_eq!(result.field("base-gen").number(), 1);
    result.field("conditions").list().to_vec()
}
fn condition<'a>(items: &'a [Node], tag: &str) -> &'a Node {
    items
        .iter()
        .find(|row| row.list()[0].text() == tag)
        .unwrap_or_else(|| panic!("missing {tag}: {items:?}"))
}

#[test]
fn removed_selective_import_still_reports_caller_and_global_obstacle() {
    let app = "(module app)\n(import helper [f])\n(define (g x) (+ (f x) 1))";
    let mut k = boot(&[
        ("app", app),
        ("helper", "(module helper)\n(define (f x) (+ x 1))"),
    ]);
    ok(
        &mut k,
        r#"eval (module "helper") (expr "f") (bind-root "callback")"#,
    );
    let items = conditions(ok(&mut k, r#"undefine (module "helper") (name "f")"#));
    let import_start = app.find("(import").unwrap();
    let import = Span::new(0, import_start, import_start + "(import helper [f])".len());
    let err = condition(&items, "compile-error");
    assert!(err
        .field("message")
        .text()
        .contains("item f is not exported"));
    assert_eq!(err.field("span").span(), import);
    let caller = condition(&items, "incompatible-caller");
    assert_eq!(caller.field("def").text(), "app.g");
    assert_eq!(caller.field("changed-target").text(), "helper.f");
    assert_eq!(caller.field("actual-scheme").text(), "nil");
    assert_eq!(caller.field("span").span(), import);
    let obstacle = condition(&items, "live-closure-obstacle");
    assert_eq!(obstacle.field("root").text(), "callback");
    assert_eq!(obstacle.field("gc-id").text(), "nil");
    assert_eq!(
        *obstacle.field("changed-target"),
        parse(r#"(def "helper.f")"#)
    );
    assert_eq!(k.with_user(|s| s.active_gen.id), GenId(1));
    assert_eq!(
        ok(&mut k, r#"eval (module "app") (expr "(g 1)")"#)
            .field("value")
            .text(),
        "3"
    );
}

#[test]
fn independent_purity_failure_is_not_hidden_by_broken_caller() {
    let original = "(module app)\n(define (f x) (+ x 1))\n(define (g x) (+ (f x) 1))";
    let candidate = "(module app)\n(define (f x) (if (int= x 0) \"a\" \"b\"))\n(define (g x) (+ (f x) 1))\n(define side (io-println \"oops\"))";
    let mut k = boot(&[("app", original)]);
    let items = conditions(ok(&mut k, &format!("load-module (source {candidate:?})")));
    let caller = condition(&items, "incompatible-caller");
    assert_eq!(caller.field("def").text(), "app.g");
    assert_eq!(caller.field("changed-target").text(), "app.f");
    let start = candidate.find("io-println").unwrap();
    assert!(
        items
            .iter()
            .any(|row| row.list()[0].text() == "compile-error"
                && row
                    .field("message")
                    .text()
                    .contains("live purity: app.side contains io-println")
                && row.field("span").span() == Span::new(0, start, start + "io-println".len())),
        "{items:?}"
    );
    k.with_user(|s| {
        assert_eq!(s.active_gen.id, GenId(1));
        assert!(s.vm.stdout.is_empty());
    });
}

#[test]
fn mutually_recursive_target_schemes_are_recovered_before_broken_callers() {
    let original = "(module app)\n(define (f x) (if (int= x 0) 1 (h (- x 1))))\n(define (h x) (f x))\n(define (g x) (+ (f x) 1))";
    let candidate = original.replace("x 0) 1", "x 0) \"done\"");
    let mut k = boot(&[("app", original)]);
    let items = conditions(ok(&mut k, &format!("load-module (source {candidate:?})")));
    let caller = condition(&items, "incompatible-caller");
    assert_eq!(caller.field("def").text(), "app.g");
    assert_eq!(caller.field("changed-target").text(), "app.f");
    assert_eq!(
        *caller.field("actual-scheme"),
        parse("((vars ()) (body (fun Int String)))")
    );
    assert_eq!(k.with_user(|s| s.active_gen.id), GenId(1));
    assert_eq!(
        ok(&mut k, r#"eval (expr "(g 2)")"#).field("value").text(),
        "2"
    );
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
    let mut k = boot(&[("user", "(module user)\n")]);
    let items = conditions(ok(
        &mut k,
        &format!("load-project (sources ((\"poly\" {poly_lib:?}) (\"app\" {app:?})))"),
    ));
    let [diagnostic] = items.as_slice() else {
        panic!("unexpected cascading errors: {items:?}")
    };
    let bad = "(define (bad xs) (p.unwrap xs))";
    let start = app.find(bad).unwrap();
    assert_eq!(diagnostic.list()[0].text(), "compile-error");
    assert!(diagnostic
        .field("message")
        .text()
        .contains("Definition `bad` does not match its `decl`"));
    assert_eq!(
        diagnostic.field("span").span(),
        Span::new(0, start, start + bad.len())
    );
    ok(
        &mut k,
        &format!("load-project (sources ((\"poly\" {poly_lib:?})))"),
    );
    assert_eq!(
        ok(
            &mut k,
            r#"eval (module "poly") (expr "(unwrap (use-fold 42))")"#
        )
        .field("value")
        .text(),
        "42"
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
