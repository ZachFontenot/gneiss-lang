//! One real self-hosted image, from shipped scenario through atomic migration.
use gneiss::{
    core::ir::DefId,
    live::{
        frontend::SelfHostedFrontend, CandidateId, ClosureCodeStatus, Condition, GenId,
        LiveSession, PathStep, PublishOutcome, RepairAction, RepairError, RepairOutcome,
        RetainingPath, ValueDetails,
    },
    project::Sysroot,
    vm::heap::Value,
};
use std::{collections::BTreeMap, fs, path::Path, rc::Rc, time::Instant};

fn sources(root: &Path, module: &str, result: &mut BTreeMap<String, String>) {
    let relative = format!("{}.gneiss", module.replace('.', "/"));
    let path = if module.starts_with("gneiss.") {
        root.join("stdlib").join(relative)
    } else {
        root.join("examples/live-sim").join(relative)
    };
    let key = path.to_str().unwrap().to_owned();
    if result.contains_key(&key) {
        return;
    }
    let text = fs::read_to_string(&path).unwrap();
    result.insert(key, text.clone());
    for line in text.lines().filter(|line| line.starts_with("(import ")) {
        sources(root, line.split_whitespace().nth(1).unwrap(), result);
    }
}

fn eval(live: &mut LiveSession, expr: &str, root: Option<&str>) -> Value {
    live.eval(Some("sim.engine"), expr, root)
        .unwrap_or_else(|error| panic!("{expr}: {error:?}"))
        .value
}
fn published(outcome: PublishOutcome) {
    assert!(
        matches!(outcome, PublishOutcome::Published { .. }),
        "{outcome:?}"
    );
}
fn replace(candidate: CandidateId, expected_gen: GenId, extract: &str, expr: &str) -> RepairAction {
    RepairAction::ReplaceRoot {
        candidate,
        expected_gen,
        root: "world".into(),
        module: Some("sim.engine".into()),
        expr: expr.into(),
        extract: Some(extract.into()),
        extract_module: Some("sim.engine".into()),
        bind: Some("old".into()),
    }
}
fn define(live: &mut LiveSession, candidate: CandidateId, expected_gen: GenId, source: &str) {
    live.repair(RepairAction::DefineForm {
        candidate,
        expected_gen,
        module: "sim.engine".into(),
        source: source.into(),
    })
    .unwrap();
}

#[test]
fn depot_survives_live_rules_checkpoints_and_schema_migration() {
    let started = Instant::now();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let frontend = SelfHostedFrontend::new(
        &Sysroot {
            stdlib: root.join("stdlib"),
            tools: Some(root.join("tools")),
            compiler: Some(root.join("compiler")),
        },
        true,
    )
    .unwrap();
    let example = root.join("examples/live-sim");
    let manifest_path = gneiss::project::find_manifest(&example.join("sim")).unwrap();
    assert_eq!(manifest_path, example.join("gneiss-project.sexp"));
    let manifest =
        gneiss::project::parse_manifest(0, &example, &fs::read_to_string(manifest_path).unwrap())
            .unwrap();
    assert_eq!(manifest.entry, Some(example.join("sim/engine.gneiss")));
    assert_eq!(manifest.roots, vec![example.join(".")]);
    let mut files = BTreeMap::new();
    sources(root, "sim.engine", &mut files);
    let engine = fs::read_to_string(root.join("examples/live-sim/sim/engine.gneiss")).unwrap();
    let model = fs::read_to_string(root.join("examples/live-sim/sim/model.gneiss")).unwrap();
    let parser = fs::read_to_string(root.join("examples/live-sim/sim/parser.gneiss")).unwrap();
    let mut live = LiveSession::from_sources_with_frontend(files, Rc::new(frontend)).unwrap();
    live.set_entry_module("sim.engine").unwrap();
    eprintln!("live-sim cold self-hosted image: {:?}", started.elapsed());
    let scenario = fs::read_to_string(root.join("examples/live-sim/scenario.txt")).unwrap();
    eval(&mut live, &format!("(match (load-scenario {scenario:?}) [(Ok world) world] [(Err message) (panic message)])"), Some("world"));
    let run_ticks = live
        .vm
        .global(&DefId("sim.engine.run-ticks".into()))
        .unwrap();
    let runner = live.vm.call(run_ticks, Value::Int(1000)).unwrap();
    let runtime_start = Instant::now();
    live.vm.call(runner, live.roots["world"].value).unwrap();
    eprintln!("live-sim 1000 ticks VM only: {:?}", runtime_start.elapsed());
    let run = Instant::now();
    eval(&mut live, "(run-ticks 1000 world)", Some("world"));
    eprintln!(
        "live-sim 1000 ticks (including eval compilation): {:?}",
        run.elapsed()
    );
    assert_eq!(
        eval(&mut live, "(m.world-tick world)", None),
        Value::Int(1000)
    );
    assert_eq!(
        eval(&mut live, "(m.world-processed world)", None),
        Value::Int(1000)
    );
    assert_eq!(
        eval(&mut live, "(m.world-score world)", None),
        Value::Int(4000)
    );
    assert_eq!(
        eval(
            &mut live,
            "(m.agent-stock (im.get-or (m.Agent 0) 1 (m.world-agents world)))",
            None
        ),
        Value::Int(260)
    );
    eval(&mut live, "world", Some("world-snap"));
    assert_eq!(live.roots["world"].value, live.roots["world-snap"].value);
    eval(&mut live, "(run-ticks 100 world-snap)", Some("branch-a"));
    eval(&mut live, "(m.world-policy world)", Some("policy"));
    eval(&mut live, "(m.world-follow world)", Some("following"));
    eval(&mut live, "routing-cost", Some("named"));
    let old_policy = live.active_gen.revisions[&DefId("sim.engine.routing-cost".into())];
    assert!(matches!(
        live.inspect_root("policy").unwrap().details,
        ValueDetails::Closure {
            code_status: ClosureCodeStatus::Current,
            ..
        }
    ));
    let compatible_start = Instant::now();
    published(live.define_form(
        "sim.engine",
        "(define (routing-cost bias amount) (+ 10 (+ bias amount)))",
    ));
    eprintln!("live-sim compatible edit: {:?}", compatible_start.elapsed());
    eval(&mut live, "(run-ticks 100 world-snap)", Some("branch-b"));
    assert_eq!(
        eval(
            &mut live,
            "(- (m.world-score branch-b) (m.world-score branch-a))",
            None
        ),
        Value::Int(500)
    );
    eval(&mut live, "(run-ticks 100 world)", Some("world"));
    assert_eq!(
        eval(&mut live, "(m.world-tick world)", None),
        Value::Int(1100)
    );
    assert_eq!(
        eval(&mut live, "(m.world-tick world-snap)", None),
        Value::Int(1000)
    );
    assert_eq!(
        eval(&mut live, "(m.world-score world)", None),
        Value::Int(4900)
    );
    let policy = live.inspect_root("policy").unwrap();
    assert!(policy
        .retaining_paths
        .contains(&RetainingPath(vec![PathStep::Root("policy".into())])));
    for root_name in ["world", "world-snap"] {
        assert!(policy.retaining_paths.contains(&RetainingPath(vec![
            PathStep::Root(root_name.into()),
            PathStep::AdtField {
                ctor: "World".into(),
                field: 7
            },
        ])));
    }
    let old_policy_code = match &policy.details {
        ValueDetails::Closure { code_id, .. } => *code_id,
        other => panic!("expected policy closure: {other:?}"),
    };
    match policy.details {
        ValueDetails::Closure {
            revision,
            code_status,
            calls_globals,
            captures,
            source_excerpt,
            ..
        } => {
            assert_eq!(revision, old_policy);
            assert_eq!(code_status, ClosureCodeStatus::PinnedOlder);
            assert!(calls_globals.is_empty());
            assert!(captures
                .iter()
                .any(|capture| capture.name == "bias" && capture.summary == "3"));
            assert!(source_excerpt.unwrap().contains("(+ bias amount)"));
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(live.inspect_root("following").unwrap().details,
        ValueDetails::Closure { code_status: ClosureCodeStatus::PinnedOlder, calls_globals, .. } if calls_globals == vec![DefId("sim.engine.routing-cost".into())]));
    assert!(
        matches!(live.inspect_root("named").unwrap().details, ValueDetails::Global { def_id, .. } if def_id == DefId("sim.engine.routing-cost".into()))
    );
    assert!(
        matches!(live.inspect_root("world").unwrap().details, ValueDetails::Adt { type_name, .. } if type_name == "sim.model.World")
    );
    eval(&mut live, "(routing-cost 3)", Some("current-policy"));
    assert!(matches!(
        live.inspect_root("current-policy").unwrap().details,
        ValueDetails::Closure {
            code_status: ClosureCodeStatus::Current,
            ..
        }
    ));
    assert_eq!(eval(&mut live, "(policy 2)", None), Value::Int(5));
    assert_eq!(eval(&mut live, "(following 2)", None), Value::Int(12));
    // Only the two worlds remain to obstruct schema evolution.
    for name in [
        "branch-a",
        "branch-b",
        "policy",
        "following",
        "named",
        "current-policy",
    ] {
        live.release_root(name).unwrap();
    }
    let expected_gen = live.active_gen.id;
    let schema_start = model.find("(define-record World").unwrap();
    let schema_end = model[schema_start..]
        .find("[policy : Int -> Int])")
        .unwrap()
        + schema_start
        + "[policy : Int -> Int])".len();
    let schema = model[schema_start..schema_end].replace(
        "[policy : Int -> Int])",
        "[policy : Int -> Int]\n  [region : String])",
    );
    let old_ty = live.roots["world"].ty.clone();
    let old_world_revision = live.roots["world"].origin_revision.unwrap();
    let old_world_snapshot = live.revisions[&old_world_revision].snapshot;
    let candidate_start = Instant::now();
    let (candidate, conditions) = match live.define_form("sim.model", &schema) {
        PublishOutcome::NeedsRepair {
            candidate,
            conditions,
            ..
        } => (candidate, conditions),
        other => panic!("{other:?}"),
    };
    eprintln!("live-sim schema candidate: {:?}", candidate_start.elapsed());
    eprintln!(
        "live-sim schema candidate at {:?}: {} conditions",
        started.elapsed(),
        conditions.len()
    );
    assert!(conditions.iter().any(|c| matches!(c,
        Condition::IncompatibleCaller { def_id, changed_target, .. }
        if def_id == &DefId("sim.engine.advance-until".into())
            && changed_target == &DefId("sim.model.world-pending".into()))));
    assert_eq!(
        conditions
            .iter()
            .filter(|c| matches!(c, Condition::LiveValueObstacle { .. }))
            .count(),
        2
    );
    for name in ["world", "world-snap"] {
        assert!(conditions.iter().any(|c| matches!(c, Condition::LiveValueObstacle { root, path, old_type_id, type_name, .. }
            if root == name && path == &RetainingPath(vec![PathStep::Root(name.into())])
                && old_ty == gneiss::core::ir::CoreType::Adt(*old_type_id, vec![]) && type_name == "sim.model.World")));
    }
    assert_eq!(
        eval(&mut live, "(m.world-score world)", None),
        Value::Int(4900)
    );
    assert_eq!(
        eval(
            &mut live,
            "(str= (summarize world) \"tick=1100 events=1100 score=4900 depots=1:285,2:295\")",
            None
        ),
        Value::Bool(true)
    );
    // Repair every constructor use, through the same form-level path as C-c C-c.
    let engine_v2 = engine
        .replace(
            "(m.world-policy world))",
            "(m.world-policy world) \"north\")",
        )
        .replace(
            "(m.world-policy advanced))))",
            "(m.world-policy advanced) \"north\")))",
        )
        .replace("(routing-cost bias))))", "(routing-cost bias) \"north\")))");
    // Extract complete top-level forms using the real delimiter-preserving lexer.
    let mut repaired_engine_forms = Vec::new();
    for form in gneiss::syntax::lexer::read(0, &engine_v2).unwrap() {
        let source = &engine_v2[form.span.start as usize..form.span.end as usize];
        if source.starts_with("(define (step ")
            || source.starts_with("(define (run-ticks ")
            || source.starts_with("(define (restore ")
        {
            repaired_engine_forms.push(source);
        }
    }
    assert_eq!(repaired_engine_forms.len(), 3);
    let repair_start = Instant::now();
    define(
        &mut live,
        candidate,
        expected_gen,
        &repaired_engine_forms.join("\n"),
    );
    eprintln!("live-sim engine repair: {:?}", repair_start.elapsed());
    eprintln!("live-sim engine repaired at {:?}", started.elapsed());
    let parser_v2 = parser.replace(
        "follow\n              policy))",
        "follow\n              policy \"north\"))",
    );
    assert_ne!(
        parser_v2, parser,
        "parser constructor migration must change its source"
    );
    for form in gneiss::syntax::lexer::read(0, &parser_v2).unwrap() {
        let source = &parser_v2[form.span.start as usize..form.span.end as usize];
        if source.starts_with("(define (parse-scenario ") {
            live.repair(RepairAction::DefineForm {
                candidate,
                expected_gen,
                module: "sim.parser".into(),
                source: source.into(),
            })
            .unwrap();
        }
    }
    eprintln!("live-sim parser repaired at {:?}", started.elapsed());
    live.repair(RepairAction::ReleaseRoot {
        candidate,
        expected_gen,
        root: "world-snap".into(),
    })
    .unwrap();
    // This stages successfully; runtime failure must roll back ALL staged work.
    let bad = "(let [_ (/ 1 0)] (restore old))";
    live.repair(replace(
        candidate,
        expected_gen,
        "(export-state world)",
        bad,
    ))
    .unwrap();
    let before = live.active_gen.clone();
    let roots = live.roots.clone();
    let counts = (
        live.vm.heap.live(),
        live.vm.code_store.live(),
        live.revisions.len(),
        live.snapshots.len(),
    );
    match live
        .repair(RepairAction::RetryCommit {
            candidate,
            expected_gen,
        })
        .unwrap_err()
    {
        RepairError::RuntimeTrap(diagnostic) => {
            assert!(
                diagnostic.message.contains("division by zero"),
                "{diagnostic:?}"
            );
            assert_eq!(
                &bad[diagnostic.span.start as usize..diagnostic.span.end as usize],
                "(/ 1 0)"
            );
        }
        other => panic!("{other:?}"),
    }
    assert!(Rc::ptr_eq(&live.active_gen, &before));
    for (name, original) in roots {
        assert_eq!(live.roots[&name].value, original.value);
        assert_eq!(live.roots[&name].ty, original.ty);
        assert_eq!(live.roots[&name].origin_revision, original.origin_revision);
        assert_eq!(live.roots[&name].created_gen, original.created_gen);
    }
    assert_eq!(
        counts,
        (
            live.vm.heap.live(),
            live.vm.code_store.live(),
            live.revisions.len(),
            live.snapshots.len()
        )
    );
    eval(&mut live, "(export-state world)", Some("portable-before"));
    live.repair(replace(
        candidate,
        expected_gen,
        "(export-state world)",
        "(restore old)",
    ))
    .unwrap();
    assert!(
        matches!(live.repair(RepairAction::RetryCommit { candidate, expected_gen }).unwrap(), RepairOutcome::Committed { new_gen, .. } if new_gen == GenId(expected_gen.0 + 1))
    );
    assert_eq!(
        eval(
            &mut live,
            r#"(let [(Pair a (Pair b c)) portable-before
        (Pair x (Pair y z)) (export-state world)]
      (let [same-row (fn [left right]
              (and (int= (vec.len left) (vec.len right))
                (vec.all? (fn [pair] (let [(Pair l r) pair] (int= l r))) (vec.zip left right))))]
        (and (same-row a x)
          (and (int= (vec.len b) (vec.len y))
            (and (int= (vec.len c) (vec.len z))
              (and (vec.all? (fn [pair] (let [(Pair l r) pair] (same-row l r))) (vec.zip b y))
                   (vec.all? (fn [pair] (let [(Pair l r) pair] (same-row l r))) (vec.zip c z))))))))"#,
            None
        ),
        Value::Bool(true)
    );
    assert_ne!(live.roots["world"].ty, old_ty);
    assert!(!live.roots.contains_key("world-snap"));
    assert_eq!(
        eval(&mut live, "(m.world-tick world)", None),
        Value::Int(1100)
    );
    assert_eq!(
        eval(&mut live, "(m.world-score world)", None),
        Value::Int(4900)
    );
    assert_eq!(
        live.eval(
            Some("sim.model"),
            "(str= (world-region world) \"north\")",
            None
        )
        .unwrap()
        .value,
        Value::Bool(true)
    );
    eval(&mut live, "(run-ticks 100 world)", Some("world"));
    assert_eq!(
        eval(&mut live, "(m.world-tick world)", None),
        Value::Int(1200)
    );
    assert_eq!(
        eval(&mut live, "(m.world-processed world)", None),
        Value::Int(1200)
    );
    assert_eq!(
        eval(&mut live, "(m.world-score world)", None),
        Value::Int(6300)
    );
    live.release_root("portable-before").unwrap();
    let report = live.gc_revisions();
    assert!(
        report.revisions_freed > 0 && report.code_chunks_freed > 0 && report.snapshots_freed > 0,
        "{report:?}"
    );
    assert!(!live.revisions.contains_key(&old_policy));
    assert!(!live.vm.code_store.contains(old_policy_code));
    assert!(!live.revisions.contains_key(&old_world_revision));
    assert!(!live.snapshots.contains_key(&old_world_snapshot));
    eprintln!(
        "live-sim complete workflow: {:?}; {report:?}",
        started.elapsed()
    );
}
