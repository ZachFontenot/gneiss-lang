use gneiss::{
    core::ir::{CoreType, DefId, PrimType, TypeScheme},
    diag::Diagnostic,
    live::{
        CandidateId, CandidateStatus, Condition, GenId, InspectError, LiveSession, ObstacleTarget,
        PathStep, PublishOutcome, RepairAction, RepairError, RepairOutcome, RetainingPath,
        RootPlan,
    },
    span::Span,
    vm::heap::{Object, Value},
};
use std::{collections::BTreeMap, rc::Rc};

fn session(body: &str) -> LiveSession {
    LiveSession::from_sources(BTreeMap::from([(
        "app".into(),
        format!("(module app)\n{body}\n"),
    )]))
    .unwrap()
}
fn needs(outcome: PublishOutcome) -> (CandidateId, Vec<Condition>) {
    match outcome {
        PublishOutcome::NeedsRepair {
            candidate,
            base_gen,
            conditions,
        } => {
            assert_eq!(base_gen, GenId(1));
            assert!(!conditions.is_empty());
            (candidate, conditions)
        }
        other => panic!("expected candidate: {other:?}"),
    }
}
fn edit(live: &mut LiveSession, candidate: CandidateId, source: &str) {
    let result = live
        .repair(RepairAction::DefineForm {
            candidate,
            expected_gen: live.active_gen.id,
            module: "app".into(),
            source: source.into(),
        })
        .unwrap();
    assert!(matches!(result, RepairOutcome::Updated { candidate: id, .. } if id == candidate));
}
fn commit(live: &mut LiveSession, candidate: CandidateId, generation: u64) {
    match live
        .repair(RepairAction::RetryCommit {
            candidate,
            expected_gen: live.active_gen.id,
        })
        .unwrap()
    {
        RepairOutcome::Committed { new_gen, .. } => assert_eq!(new_gen, GenId(generation)),
        other => panic!("expected commit: {other:?}"),
    }
    assert_eq!(
        live.candidate(candidate).unwrap().status,
        CandidateStatus::Committed
    );
    let terminal = live.candidate(candidate).unwrap();
    assert!(terminal.sources.is_empty());
    assert!(terminal.root_plan.is_empty());
    assert!(terminal.conditions.is_empty());
}
fn value(live: &mut LiveSession, expr: &str) -> Value {
    live.eval(Some("app"), expr, None).unwrap().value
}
fn assert_diag(diag: &Diagnostic, reason: &str, file: u32, source: &str, offending: &str) {
    assert!(diag.message.contains(reason), "{diag}");
    let start = if offending == ")" {
        source.rfind(offending)
    } else {
        source.find(offending)
    }
    .unwrap();
    assert_eq!(diag.span, Span::new(file, start, start + offending.len()));
}
fn caller(
    conditions: &[Condition],
    target: &str,
    dependent: &str,
    actual: Option<TypeScheme>,
    source: &str,
    offending: &str,
) {
    let found = conditions
        .iter()
        .find_map(|condition| match condition {
            Condition::IncompatibleCaller {
                def_id,
                changed_target,
                expected_scheme,
                actual_scheme,
                span,
            } if def_id.0 == dependent && changed_target.0 == target => {
                Some((expected_scheme, actual_scheme, span))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing caller {dependent} -> {target}: {conditions:?}"));
    assert_eq!(
        found.0,
        &TypeScheme::mono(CoreType::fun(
            CoreType::Prim(PrimType::Int),
            CoreType::Prim(PrimType::Int)
        ))
    );
    assert_eq!(found.1, &actual);
    let start = source.rfind(offending).unwrap();
    assert_eq!(*found.2, Span::new(0, start, start + offending.len()));
}
fn string_function() -> TypeScheme {
    TypeScheme::mono(CoreType::fun(
        CoreType::Prim(PrimType::Int),
        CoreType::Prim(PrimType::String),
    ))
}

#[test]
fn l4_signature_and_caller_repair_publish_atomically() {
    let mut live = session("(define (f x) (+ x 1))\n(define (g x) (+ (f x) 1))");
    let before = live.active_gen.clone();
    let codes = live.vm.code_store.live();
    let (candidate, conditions) =
        needs(live.define_form("app", "(define (f x) (if (int= x 0) \"zero\" \"other\"))"));
    caller(
        &conditions,
        "app.f",
        "app.g",
        Some(string_function()),
        &live.candidate(candidate).unwrap().sources["app"],
        "(f x)",
    );
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.vm.code_store.live(), codes);
    assert_eq!(value(&mut live, "(g 1)"), Value::Int(3));
    edit(&mut live, candidate, "(define (g x) (str-byte-len (f x)))");
    assert_eq!(live.active_gen.id, GenId(1));
    commit(&mut live, candidate, 2);
    assert_eq!(value(&mut live, "(g 1)"), Value::Int(5));
}

#[test]
fn l3b_static_caller_and_captured_closure_are_reported_together() {
    let mut live = session("(define (helper x) (+ x 1))\n(define (g x) (+ (helper x) 1))");
    let closure = live
        .eval(None, "(let [k 10] (fn [y] (helper (+ k y))))", Some("c"))
        .unwrap();
    let (candidate, conditions) = needs(live.define_form(
        "app",
        "(define (helper x) (if (int= x 0) \"zero\" \"other\"))",
    ));
    caller(
        &conditions,
        "app.helper",
        "app.g",
        Some(string_function()),
        &live.candidate(candidate).unwrap().sources["app"],
        "(helper x)",
    );
    let Value::Heap(gc) = closure.value else {
        panic!("closure")
    };
    assert!(conditions.iter().any(|condition| matches!(condition,
        Condition::LiveClosureObstacle { root, path, gc_id, revision, def_id: None, changed_target: ObstacleTarget::Def(target), reason }
        if root == "c" && path == &RetainingPath(vec![PathStep::Root("c".into())]) && *gc_id == Some(gc)
            && *revision == closure.revision && target.0 == "app.helper" && !reason.is_empty())));
    assert_eq!(value(&mut live, "(c 1)"), Value::Int(12));
    let before = live.active_gen.clone();
    let codes = live.vm.code_store.live();
    match live
        .repair(RepairAction::RetryCommit {
            candidate,
            expected_gen: GenId(1),
        })
        .unwrap_err()
    {
        RepairError::ConditionsRemain {
            candidate: id,
            conditions,
        } => {
            assert_eq!(id, candidate);
            assert!(conditions
                .iter()
                .any(|c| matches!(c, Condition::LiveClosureObstacle { .. })));
            assert!(conditions
                .iter()
                .any(|c| matches!(c, Condition::IncompatibleCaller { .. })));
        }
        other => panic!("{other:?}"),
    }
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.vm.code_store.live(), codes);
    live.repair(RepairAction::ReleaseRoot {
        candidate,
        expected_gen: GenId(1),
        root: "c".into(),
    })
    .unwrap();
    assert_eq!(live.roots["c"].value, closure.value);
    edit(
        &mut live,
        candidate,
        "(define (g x) (str-byte-len (helper x)))",
    );
    commit(&mut live, candidate, 2);
    assert!(!live.roots.contains_key("c"));
    assert_eq!(value(&mut live, "(g 1)"), Value::Int(5));
}

#[test]
fn l5_nominal_edit_reports_nested_value_and_stages_replacement_and_release() {
    let mut live = session("(define-type Box (Box Int))\n(define (read b) (match b [(Box n) n]))");
    let old_type = live.active_gen.modules["app"].types["Box"].0;
    let b = live.eval(None, "(Box 42)", Some("b")).unwrap().value;
    let nested = live.eval(None, "[(Box 7)]", Some("nested")).unwrap().value;
    let Value::Heap(vector) = nested else {
        panic!("vector")
    };
    let Object::Vector(items) = live.vm.heap.get(vector) else {
        panic!("vector")
    };
    let Value::Heap(inner) = items[0] else {
        panic!("box")
    };
    let (candidate, conditions) =
        needs(live.define_form("app", "(define-type Box (Box Int String))"));
    let diagnostic = conditions
        .iter()
        .find_map(|c| match c {
            Condition::CompileError { diagnostic } => Some(diagnostic),
            _ => None,
        })
        .expect("broken constructor caller");
    assert_diag(
        diagnostic,
        "constructor pattern arity mismatch",
        0,
        &live.candidate(candidate).unwrap().sources["app"],
        "(Box n)",
    );
    match live
        .repair(RepairAction::RetryCommit {
            candidate,
            expected_gen: GenId(1),
        })
        .unwrap_err()
    {
        RepairError::ConditionsRemain { conditions, .. } => assert!(conditions
            .iter()
            .any(|c| matches!(c, Condition::LiveValueObstacle { .. }))),
        other => panic!("{other:?}"),
    }
    assert_eq!(live.active_gen.id, GenId(1));
    assert_eq!(live.roots["b"].value, b);

    assert!(conditions.iter().any(|c| matches!(c, Condition::LiveValueObstacle { root, path, gc_id, old_type_id, type_name }
        if root == "nested" && path == &RetainingPath(vec![PathStep::Root("nested".into()), PathStep::VecIndex(0)])
        && *gc_id == Some(inner) && *old_type_id == old_type && type_name.ends_with("Box"))));
    live.repair(RepairAction::ReplaceRoot {
        candidate,
        expected_gen: GenId(1),
        root: "b".into(),
        module: Some("app".into()),
        expr: "(Box 42 \"ok\")".into(),
        extract: None,
        extract_module: None,
        bind: None,
    })
    .unwrap();
    live.repair(RepairAction::ReleaseRoot {
        candidate,
        expected_gen: GenId(1),
        root: "nested".into(),
    })
    .unwrap();
    let before = live.active_gen.clone();
    let codes = live.vm.code_store.live();
    match live
        .repair(RepairAction::RetryCommit {
            candidate,
            expected_gen: GenId(1),
        })
        .unwrap_err()
    {
        RepairError::ConditionsRemain {
            candidate: id,
            conditions,
        } => {
            assert_eq!(id, candidate);
            assert!(!conditions.is_empty());
        }
        other => panic!("{other:?}"),
    }
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.vm.code_store.live(), codes);
    assert_eq!(live.roots["b"].value, b);
    assert_eq!(live.roots["nested"].value, nested);
    edit(
        &mut live,
        candidate,
        "(define (read b) (match b [(Box n text) n]))",
    );
    commit(&mut live, candidate, 2);
    assert_ne!(live.active_gen.modules["app"].types["Box"].0, old_type);
    assert!(!live.roots.contains_key("nested"));
    assert_eq!(value(&mut live, "(read b)"), Value::Int(42));
}

#[test]
fn l6_all_mutations_check_generation_first_and_rebase_preserves_sibling_edit() {
    let mut live = session("(define (f x) (+ x 1))\n(define (sibling x) (+ x 2))");
    live.eval(None, "f", Some("cb")).unwrap();
    let (candidate, _) = needs(live.define_form("app", "(define (f x) (not x))"));
    live.repair(RepairAction::ReleaseRoot {
        candidate,
        expected_gen: GenId(1),
        root: "cb".into(),
    })
    .unwrap();
    assert!(matches!(
        live.define_form("app", "(define (sibling x) (+ x 100))"),
        PublishOutcome::Published {
            new_gen: GenId(2),
            ..
        }
    ));
    let before = live.active_gen.clone();
    let codes = live.vm.code_store.live();
    let candidate_before = format!("{:?}", live.candidate(candidate).unwrap());
    let actions = vec![
        RepairAction::DefineForm {
            candidate,
            expected_gen: GenId(1),
            module: "missing".into(),
            source: ")".into(),
        },
        RepairAction::EditSources {
            candidate,
            expected_gen: GenId(1),
            edits: BTreeMap::new(),
        },
        RepairAction::ReplaceRoot {
            candidate,
            expected_gen: GenId(1),
            root: "missing".into(),
            module: None,
            expr: ")".into(),
            extract: None,
            extract_module: None,
            bind: None,
        },
        RepairAction::ReleaseRoot {
            candidate,
            expected_gen: GenId(1),
            root: "missing".into(),
        },
        RepairAction::RetryCommit {
            candidate,
            expected_gen: GenId(1),
        },
        RepairAction::Shelve {
            candidate,
            expected_gen: GenId(1),
        },
        RepairAction::Discard {
            candidate,
            expected_gen: GenId(1),
        },
    ];
    for action in actions {
        assert!(matches!(
            live.repair(action).unwrap_err(),
            RepairError::StaleGeneration {
                expected: GenId(1),
                active: GenId(2)
            }
        ));
        assert!(Rc::ptr_eq(&before, &live.active_gen));
        assert_eq!(live.vm.code_store.live(), codes);
        assert_eq!(
            format!("{:?}", live.candidate(candidate).unwrap()),
            candidate_before
        );
        assert!(live.roots.contains_key("cb"));
    }
    assert!(matches!(
        live.repair(RepairAction::Rebase { candidate }).unwrap(),
        RepairOutcome::Rebased {
            base_gen: GenId(2),
            ..
        }
    ));
    commit(&mut live, candidate, 3);
    assert_eq!(value(&mut live, "(sibling 1)"), Value::Int(101));
    assert_eq!(value(&mut live, "(f false)"), Value::Bool(true));
    assert!(!live.roots.contains_key("cb"));
}

#[test]
fn candidate_shelve_rebase_and_discard_are_explicit_states() {
    let mut live = session("(define (f x) (+ x 1))");
    live.eval(None, "f", Some("cb")).unwrap();
    let (candidate, _) = needs(live.define_form("app", "(define (f x) (not x))"));
    assert!(
        matches!(live.repair(RepairAction::Shelve { candidate, expected_gen: GenId(1) }).unwrap(), RepairOutcome::Shelved(id) if id == candidate)
    );
    assert_eq!(
        live.candidates()[&candidate].status,
        CandidateStatus::Shelved
    );
    assert!(matches!(
        live.repair(RepairAction::RetryCommit {
            candidate,
            expected_gen: GenId(1)
        })
        .unwrap_err(),
        RepairError::CandidateNotOpen {
            status: CandidateStatus::Shelved,
            ..
        }
    ));
    live.repair(RepairAction::Rebase { candidate }).unwrap();
    assert_eq!(live.candidates()[&candidate].status, CandidateStatus::Open);
    assert!(
        matches!(live.repair(RepairAction::Discard { candidate, expected_gen: GenId(1) }).unwrap(), RepairOutcome::Discarded(id) if id == candidate)
    );
    assert_eq!(
        live.candidates()[&candidate].status,
        CandidateStatus::Discarded
    );
    let terminal = live.candidate(candidate).unwrap();
    assert!(terminal.sources.is_empty());
    assert!(terminal.root_plan.is_empty());
    assert!(terminal.conditions.is_empty());
    assert_eq!(value(&mut live, "(cb 1)"), Value::Int(2));
}

#[test]
fn ln5_invalid_replacement_and_runtime_trap_roll_back_everything() {
    let mut live = session("(define (f x) (+ x 1))");
    live.eval(None, "f", Some("cb")).unwrap();
    live.eval(None, "42", Some("saved")).unwrap();
    let (candidate, _) = needs(live.define_form("app", "(define (f x) (not x))"));
    live.repair(RepairAction::ReleaseRoot {
        candidate,
        expected_gen: GenId(1),
        root: "cb".into(),
    })
    .unwrap();
    let before = live.active_gen.clone();
    let codes = live.vm.code_store.live();
    let snapshots = live.snapshots.len();
    let revisions = live.revisions.len();
    for (expression, reason) in [
        (" )", "mismatched closing delimiter"),
        ("cb", "unknown value `cb`"),
    ] {
        let previous = format!("{:?}", live.candidate(candidate).unwrap());
        match live
            .repair(RepairAction::ReplaceRoot {
                candidate,
                expected_gen: GenId(1),
                root: "saved".into(),
                module: None,
                expr: expression.into(),
                extract: None,
                extract_module: None,
                bind: None,
            })
            .unwrap_err()
        {
            RepairError::InvalidReplacement { root, diagnostic } => {
                assert_eq!(root, "saved");
                assert_diag(&diagnostic, reason, 1, expression, expression.trim());
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(
            format!("{:?}", live.candidate(candidate).unwrap()),
            previous
        );
    }
    let bad = "(+ true 1)";
    match live
        .repair(RepairAction::ReplaceRoot {
            candidate,
            expected_gen: GenId(1),
            root: "saved".into(),
            module: None,
            expr: bad.into(),
            extract: None,
            extract_module: None,
            bind: None,
        })
        .unwrap_err()
    {
        RepairError::InvalidReplacement { root, diagnostic } => {
            assert_eq!(root, "saved");
            assert_diag(
                &diagnostic,
                "1st argument to `+` has the wrong type",
                1,
                bad,
                "true",
            );
        }
        other => panic!("{other:?}"),
    }
    let trap = "(/ 1 0)";
    live.repair(RepairAction::ReplaceRoot {
        candidate,
        expected_gen: GenId(1),
        root: "saved".into(),
        module: None,
        expr: trap.into(),
        extract: None,
        extract_module: None,
        bind: None,
    })
    .unwrap();
    match live
        .repair(RepairAction::RetryCommit {
            candidate,
            expected_gen: GenId(1),
        })
        .unwrap_err()
    {
        RepairError::RuntimeTrap(diagnostic) => {
            assert_diag(&diagnostic, "division by zero", 1, trap, trap)
        }
        other => panic!("{other:?}"),
    }
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.vm.code_store.live(), codes);
    assert_eq!(live.snapshots.len(), snapshots);
    assert_eq!(live.revisions.len(), revisions);
    assert_eq!(live.roots["saved"].value, Value::Int(42));
    assert!(live.roots.contains_key("cb"));
    assert_eq!(
        live.candidate(candidate).unwrap().status,
        CandidateStatus::Open
    );
    assert_eq!(value(&mut live, "(cb 1)"), Value::Int(2));
}

#[test]
fn removed_definition_reports_absent_scheme_and_global_obstacle() {
    let mut live = session("(define (f x) (+ x 1))\n(define (g x) (+ (f x) 1))");
    let callback = live.eval(None, "f", Some("cb")).unwrap();
    let revision = live.active_gen.revisions[&DefId("app.f".into())];
    let (candidate, conditions) = needs(live.undefine("app", "f"));
    caller(
        &conditions,
        "app.f",
        "app.g",
        None,
        &live.candidate(candidate).unwrap().sources["app"],
        "f",
    );
    assert!(conditions.iter().any(|c| matches!(c, Condition::LiveClosureObstacle { root, path, gc_id: None, revision: found, def_id: Some(def), changed_target: ObstacleTarget::Def(target), .. }
        if root == "cb" && path == &RetainingPath(vec![PathStep::Root("cb".into())]) && *found == revision && def.0 == "app.f" && target == def)));
    assert_eq!(live.roots["cb"].value, callback.value);
    assert_eq!(value(&mut live, "(g 1)"), Value::Int(3));
}

#[test]
fn heap_paths_cover_maps_empty_typed_roots_and_shortest_shared_nodes() {
    let mut live = session("(define-type Box (Box Int))");
    for (name, expression) in [
        ("empty", "(let [[xs : [Box]] []] xs)"),
        (
            "ints",
            "(int-map-insert 9 (Box 9) (int-map-insert -2 (Box 2) int-map-empty))",
        ),
        (
            "strings",
            "(str-map-insert \"z\" (Box 9) (str-map-insert \"a\" (Box 2) str-map-empty))",
        ),
        ("shared", "(let [b (Box 1)] (Pair [b] b))"),
    ] {
        live.eval(None, expression, Some(name)).unwrap();
    }
    let old_type = live.active_gen.modules["app"].types["Box"].0;
    let (_, conditions) = needs(live.define_form("app", "(define-type Box (Box Int String))"));
    let paths: Vec<_> = conditions
        .iter()
        .filter_map(|condition| match condition {
            Condition::LiveValueObstacle {
                root,
                path,
                old_type_id,
                ..
            } => {
                assert_eq!(*old_type_id, old_type);
                Some((root.as_str(), path.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        paths,
        vec![
            ("empty", RetainingPath(vec![PathStep::Root("empty".into())])),
            (
                "ints",
                RetainingPath(vec![
                    PathStep::Root("ints".into()),
                    PathStep::IntMapValue(-2)
                ])
            ),
            (
                "ints",
                RetainingPath(vec![
                    PathStep::Root("ints".into()),
                    PathStep::IntMapValue(9)
                ])
            ),
            (
                "shared",
                RetainingPath(vec![
                    PathStep::Root("shared".into()),
                    PathStep::AdtField {
                        ctor: "Pair".into(),
                        field: 1
                    }
                ])
            ),
            (
                "strings",
                RetainingPath(vec![
                    PathStep::Root("strings".into()),
                    PathStep::StrMapValue("a".into())
                ])
            ),
            (
                "strings",
                RetainingPath(vec![
                    PathStep::Root("strings".into()),
                    PathStep::StrMapValue("z".into())
                ])
            ),
        ]
    );
}

#[test]
fn ln3_compile_conditions_remain_retryable_without_runtime_mutation() {
    // stage5_live owns initial parse/resolution/purity and untrusted verifier rollback;
    // this case owns candidate creation and repeated commit rejection for those errors.
    for (source, reason, offending) in [
        ("(module app)\n)", "mismatched closing delimiter", ")"),
        (
            "(module app)\n(define (f x) missing)",
            "unknown value `missing`",
            "missing",
        ),
        (
            "(module app)\n(define (f x) (+ true 1))",
            "1st argument to `+` has the wrong type",
            "true",
        ),
        (
            "(module app)\n(define side (io-println \"no\"))",
            "live purity",
            "io-println",
        ),
    ] {
        let mut live = session("(define (f x) (+ x 1))");
        live.eval(None, "f", Some("cb")).unwrap();
        let before = live.active_gen.clone();
        let root = live.roots["cb"].value;
        let codes = live.vm.code_store.live();
        let (candidate, conditions) =
            needs(live.apply_edits(BTreeMap::from([("app".into(), source.into())])));
        let diagnostic = conditions
            .iter()
            .find_map(|c| match c {
                Condition::CompileError { diagnostic } => Some(diagnostic),
                _ => None,
            })
            .expect("compile condition");
        assert_diag(diagnostic, reason, 0, source, offending);
        match live
            .repair(RepairAction::RetryCommit {
                candidate,
                expected_gen: GenId(1),
            })
            .unwrap_err()
        {
            RepairError::ConditionsRemain {
                candidate: id,
                conditions,
            } => {
                assert_eq!(id, candidate);
                let diagnostic = conditions
                    .iter()
                    .find_map(|c| match c {
                        Condition::CompileError { diagnostic } => Some(diagnostic),
                        _ => None,
                    })
                    .expect("compile condition");
                assert_diag(diagnostic, reason, 0, source, offending);
            }
            other => panic!("{other:?}"),
        }
        assert!(Rc::ptr_eq(&before, &live.active_gen));
        assert_eq!(live.roots["cb"].value, root);
        assert_eq!(live.vm.code_store.live(), codes);
        assert!(live.vm.stdout.is_empty());
        assert_eq!(value(&mut live, "(cb 1)"), Value::Int(2));
    }
}

#[test]
fn malformed_module_load_and_candidate_added_module_remain_repairable() {
    let mut live = session("(define (f x) (+ x 1))");
    let before = live.active_gen.clone();
    let (_, conditions) = needs(live.load_module(None, ")"));
    assert!(conditions.iter().any(|c| matches!(c, Condition::CompileError { diagnostic }
        if diagnostic.message.contains("mismatched closing delimiter") && diagnostic.span == Span::new(0,0,1))));
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    let source = "(module fresh) (define answer missing)";
    let (candidate, conditions) =
        needs(live.apply_edits(BTreeMap::from([("fresh.gneiss".into(), source.into())])));
    let start = source.find("missing").unwrap();
    assert!(conditions.iter().any(|c| matches!(c, Condition::CompileError { diagnostic }
        if diagnostic.message.contains("unknown value `missing`") && diagnostic.span == Span::new(1,start,start+7))));
    live.repair(RepairAction::DefineForm {
        candidate,
        expected_gen: GenId(1),
        module: "fresh".into(),
        source: "(define answer 42)".into(),
    })
    .unwrap();
    commit(&mut live, candidate, 2);
    assert_eq!(
        live.eval(Some("fresh"), "answer", None).unwrap().value,
        Value::Int(42)
    );
}

#[test]
fn cyclic_closure_scan_terminates_with_one_shortest_retaining_path() {
    let mut live = session("(define (helper x) (+ x 1))");
    let output = live
        .eval(
            None,
            "(let [] (define (loop n) (if (int= n 0) (helper 1) (loop (- n 1)))) [loop])",
            Some("cyclic"),
        )
        .unwrap();
    let Value::Heap(vector) = output.value else {
        panic!("expected vector root")
    };
    let Object::Vector(items) = live.vm.heap.get(vector) else {
        panic!("expected vector root")
    };
    let Value::Heap(closure) = items[0] else {
        panic!("expected recursive closure")
    };
    let Object::Closure { env, .. } = live.vm.heap.get(closure) else {
        panic!("expected recursive closure")
    };
    // Establish that this is a real heap cycle, not merely recursive globals.
    assert!(env.contains(&Value::Heap(closure)));
    let before = live.active_gen.clone();
    let (_, conditions) = needs(live.define_form(
        "app",
        "(define (helper x) (if (int= x 0) \"zero\" \"other\"))",
    ));
    assert_eq!(conditions.len(), 1, "{conditions:?}");
    match &conditions[0] {
        Condition::LiveClosureObstacle {
            root,
            path,
            gc_id,
            revision,
            def_id,
            changed_target,
            reason,
        } => {
            assert_eq!(root, "cyclic");
            assert_eq!(
                path,
                &RetainingPath(vec![PathStep::Root("cyclic".into()), PathStep::VecIndex(0)])
            );
            assert_eq!(*gc_id, Some(closure));
            assert_eq!(*revision, output.revision);
            assert_eq!(*def_id, None);
            assert_eq!(
                changed_target,
                &ObstacleTarget::Def(DefId("app.helper".into()))
            );
            assert!(reason.contains("removed or incompatible definition app.helper"));
        }
        other => panic!("expected cyclic closure obstacle: {other:?}"),
    }
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.roots["cyclic"].value, output.value);
    assert_eq!(value(&mut live, "((vec-get 0 cyclic) 3)"), Value::Int(2));
}

const BOX_V1: &str = "(define-record Box [n : Int])";
const BOX_V2: &str = "(define-record Box [n : Int] [label : String])";

fn migration(candidate: CandidateId, root: &str, extract: &str, expr: &str) -> RepairAction {
    RepairAction::ReplaceRoot {
        candidate,
        expected_gen: GenId(1),
        root: root.into(),
        module: None,
        expr: expr.into(),
        extract: Some(extract.into()),
        extract_module: None,
        bind: None,
    }
}

fn box_repair() -> (LiveSession, CandidateId) {
    let mut live = session(&format!(
        "{BOX_V1}\n(decl scale : Int -> Int)\n(define (scale n) (* n 2))"
    ));
    live.eval(None, "(Box 42)", Some("r_box")).unwrap();
    let (candidate, conditions) = needs(live.define_form("app", BOX_V2));
    assert!(matches!(&conditions[..],
        [Condition::LiveValueObstacle { root, .. }] if root == "r_box"));
    (live, candidate)
}

fn stage_box_release(live: &mut LiveSession, candidate: CandidateId) {
    live.repair(RepairAction::ReleaseRoot {
        candidate,
        expected_gen: GenId(1),
        root: "r_box".into(),
    })
    .unwrap();
    assert!(matches!(
        live.candidate(candidate).unwrap().root_plan.get("r_box"),
        Some(RootPlan::Release)
    ));
}

#[test]
fn rebase_prunes_a_release_satisfied_before_compatible_publication() {
    let (mut live, candidate) = box_repair();
    stage_box_release(&mut live, candidate);
    live.release_root("r_box").unwrap();
    assert!(matches!(
        live.define_form("app", "(define (scale n) (* n 3))"),
        PublishOutcome::Published {
            new_gen: GenId(2),
            ..
        }
    ));
    let active = live.active_gen.id;
    assert!(matches!(
        live.repair(RepairAction::Rebase { candidate }).unwrap(),
        RepairOutcome::Rebased { base_gen, conditions, .. }
            if base_gen == active && conditions.is_empty()
    ));
    assert!(live.candidate(candidate).unwrap().root_plan.is_empty());
    edit(
        &mut live,
        candidate,
        "(decl size : Int) (define size (box-n (Box 42 \"new\")))",
    );
    commit(&mut live, candidate, 3);
    assert_eq!(value(&mut live, "(scale size)"), Value::Int(126));
}

#[test]
fn define_form_prunes_a_release_satisfied_in_the_same_generation() {
    let (mut live, candidate) = box_repair();
    stage_box_release(&mut live, candidate);
    live.release_root("r_box").unwrap();
    assert_eq!(live.active_gen.id, GenId(1));
    edit(
        &mut live,
        candidate,
        "(decl size : Int) (define size (box-n (Box 42 \"new\")))",
    );
    assert!(live.candidate(candidate).unwrap().root_plan.is_empty());
    commit(&mut live, candidate, 2);
    assert_eq!(value(&mut live, "size"), Value::Int(42));
}

#[test]
fn rebase_prunes_a_replacement_for_an_externally_released_root() {
    let (mut live, candidate) = box_repair();
    let replace = migration(candidate, "r_box", "(box-n r_box)", "(Box old \"new\")");
    live.repair(replace.clone()).unwrap();
    assert!(matches!(
        live.candidate(candidate).unwrap().root_plan.get("r_box"),
        Some(RootPlan::Replace { .. })
    ));
    live.release_root("r_box").unwrap();
    for action in [
        replace,
        RepairAction::ReleaseRoot {
            candidate,
            expected_gen: GenId(1),
            root: "r_box".into(),
        },
    ] {
        assert!(matches!(
            live.repair(action).unwrap_err(),
            RepairError::UnknownRoot(root) if root == "r_box"
        ));
    }
    assert!(matches!(
        live.repair(RepairAction::Rebase { candidate }).unwrap(),
        RepairOutcome::Rebased { base_gen: GenId(1), conditions, .. } if conditions.is_empty()
    ));
    assert!(live.candidate(candidate).unwrap().root_plan.is_empty());
    commit(&mut live, candidate, 2);
    assert_eq!(
        live.inspect_root("r_box").unwrap_err(),
        InspectError::UnknownRoot("r_box".into())
    );
    assert_eq!(value(&mut live, "(box-n (Box 42 \"new\"))"), Value::Int(42));
}

#[test]
fn l12_migrate_record_and_restore_shadowed_binding() {
    let mut live = session(BOX_V1);
    live.eval(None, "(Box 42)", Some("b")).unwrap();
    live.eval(None, "\"original\"", Some("old")).unwrap();
    live.eval(None, "0", Some("z")).unwrap();
    let old_type = live.roots["b"].ty.clone();
    let (candidate, _) = needs(live.define_form("app", BOX_V2));
    live.repair(migration(
        candidate,
        "b",
        "(box-n b)",
        "(Box old \"migrated\")",
    ))
    .unwrap();
    // A subsequent one-step replacement sees the original String-valued root.
    live.repair(RepairAction::ReplaceRoot {
        candidate,
        expected_gen: GenId(1),
        root: "z".into(),
        module: None,
        expr: "(str-byte-len old)".into(),
        extract: None,
        extract_module: None,
        bind: None,
    })
    .unwrap();
    commit(&mut live, candidate, 2);
    assert_ne!(live.roots["b"].ty, old_type);
    assert_eq!(value(&mut live, "(box-n b)"), Value::Int(42));
    assert_eq!(
        value(&mut live, "(str= (box-label b) \"migrated\")"),
        Value::Bool(true)
    );
    assert_eq!(
        value(&mut live, "(str= old \"original\")"),
        Value::Bool(true)
    );
    assert_eq!(live.roots["z"].value, Value::Int(8));
}

#[test]
fn l12_default_modules_follow_each_generations_entry() {
    let mut live = session(BOX_V1);
    live.eval(None, "(Box 42)", Some("b")).unwrap();
    // Both entry modules have private accessors and constructors.
    let (candidate, _) = needs(live.load_project(BTreeMap::from([(
        "renamed".into(),
        format!("(module renamed)\n{BOX_V2}"),
    )])));
    live.repair(migration(
        candidate,
        "b",
        "(box-n b)",
        "(Box old \"migrated\")",
    ))
    .unwrap();
    commit(&mut live, candidate, 2);
    assert_eq!(
        live.eval(None, "(box-n b)", None).unwrap().value,
        Value::Int(42)
    );
}

#[test]
fn l12_rejects_nonportable_and_malformed_extracts_before_staging() {
    let mut live = session(BOX_V1);
    let original = live.eval(None, "(Box 42)", Some("b")).unwrap().value;
    let (candidate, _) = needs(live.define_form("app", BOX_V2));
    for (extract, reason, offending) in [
        ("b", "nominal type", "b"),
        ("(Some [b])", "nominal type", "(Some [b])"),
        ("(fn [n] (+ n 1))", "function type", "(fn [n] (+ n 1))"),
        ("[(fn [n] (+ n 1))]", "function type", "[(fn [n] (+ n 1))]"),
        ("1 2", "one expression", "1 2"),
        (
            "(+ true 1)",
            "1st argument to `+` has the wrong type",
            "true",
        ),
    ] {
        match live
            .repair(migration(candidate, "b", extract, "0"))
            .unwrap_err()
        {
            RepairError::InvalidReplacement { root, diagnostic } => {
                assert_eq!(root, "b");
                assert_diag(&diagnostic, reason, 1, extract, offending);
            }
            other => panic!("{other:?}"),
        }
        assert!(live.candidate(candidate).unwrap().root_plan.is_empty());
        assert_eq!(live.roots["b"].value, original);
    }
    for name in ["", "two names", "bad)", "bad;comment", "nested.name"] {
        let mut action = migration(candidate, "b", "(box-n b)", "1");
        let RepairAction::ReplaceRoot { bind, .. } = &mut action else {
            unreachable!()
        };
        *bind = Some(name.into());
        match live.repair(action).unwrap_err() {
            RepairError::InvalidReplacement { root, diagnostic } => {
                assert_eq!(root, "b");
                assert_diag(&diagnostic, "simple identifier", 1, name, name);
            }
            other => panic!("{other:?}"),
        }
        assert!(live.candidate(candidate).unwrap().root_plan.is_empty());
    }
}

#[test]
fn l12_traps_in_either_step_roll_back_all_root_replacements() {
    let mut live = session(BOX_V1);
    live.eval(None, "(Box 1)", Some("a")).unwrap();
    live.eval(None, "(Box 42)", Some("b")).unwrap();
    let (candidate, _) = needs(live.define_form("app", BOX_V2));
    live.repair(migration(
        candidate,
        "a",
        "(box-n a)",
        "(Box old \"first\")",
    ))
    .unwrap();
    let before = live.active_gen.clone();
    let roots = live.roots.clone();
    let counts = |live: &LiveSession| {
        (
            live.vm.code_store.live(),
            live.vm.heap.live(),
            live.snapshots.len(),
            live.revisions.len(),
        )
    };
    let initial_counts = counts(&live);
    for (extract, expr, trap_source) in [
        (
            "(+ (box-n b) (/ 1 0))",
            "(Box old \"second\")",
            "(+ (box-n b) (/ 1 0))",
        ),
        (
            "(box-n b)",
            "(Box (+ old (/ 1 0)) \"second\")",
            "(Box (+ old (/ 1 0)) \"second\")",
        ),
    ] {
        live.repair(migration(candidate, "b", extract, expr))
            .unwrap();
        match live
            .repair(RepairAction::RetryCommit {
                candidate,
                expected_gen: GenId(1),
            })
            .unwrap_err()
        {
            RepairError::RuntimeTrap(diagnostic) => {
                assert_diag(&diagnostic, "division by zero", 1, trap_source, "(/ 1 0)");
            }
            other => panic!("{other:?}"),
        }
        assert!(Rc::ptr_eq(&live.active_gen, &before));
        assert_eq!(live.roots.len(), roots.len());
        for (name, original) in &roots {
            let current = &live.roots[name];
            assert_eq!(current.value, original.value);
            assert_eq!(current.ty, original.ty);
            assert_eq!(current.origin_revision, original.origin_revision);
            assert_eq!(current.created_gen, original.created_gen);
        }
        assert_eq!(counts(&live), initial_counts);
        assert_eq!(
            live.candidate(candidate).unwrap().status,
            CandidateStatus::Open
        );
    }
    assert_eq!(value(&mut live, "(box-n b)"), Value::Int(42));
}

#[test]
fn l12_runtime_check_finds_incompatible_global_inside_portable_nominal_value() {
    let mut live =
        session("(define-type Envelope (Envelope (Int -> Int)))\n(define (callback n) (+ n 1))");
    let original = live
        .eval(None, "(Envelope callback)", Some("e"))
        .unwrap()
        .value;
    let (candidate, _) = needs(live.define_form("app", "(define (callback n) (not n))"));
    live.repair(migration(candidate, "e", "e", "42")).unwrap();
    match live
        .repair(RepairAction::RetryCommit {
            candidate,
            expected_gen: GenId(1),
        })
        .unwrap_err()
    {
        RepairError::InvalidReplacement { root, diagnostic } => {
            assert_eq!(root, "e");
            assert_diag(&diagnostic, "app.callback", 1, "e", "e");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(live.active_gen.id, GenId(1));
    assert_eq!(live.roots["e"].value, original);
}

#[test]
fn l12_gc_preserves_extracted_strings_and_replacement_records_through_commit() {
    let mut live = session(&format!(
        "{BOX_V1}\n(define (churn n) (if (int= n 0) 0 (let [_ (int->str n)] (churn (- n 1)))))"
    ));
    for (root, expr) in [("a", "(Box 17)"), ("b", "(Box 42)")] {
        live.eval(None, expr, Some(root)).unwrap();
    }
    let (candidate, _) = needs(live.define_form("app", BOX_V2));
    // Collection during a new constant's initialization precedes both constructors.
    edit(&mut live, candidate, "(define initialized (churn 3000))");
    for root in ["a", "b"] {
        live.repair(migration(
            candidate,
            root,
            &format!("(int->str (box-n {root}))"),
            "(Box (churn 3000) old)",
        ))
        .unwrap();
    }
    let collections = live.vm.heap.collections;
    commit(&mut live, candidate, 2);
    assert!(live.vm.heap.collections >= collections + 3);
    assert_eq!(
        value(&mut live, r#"(str= (box-label a) "17")"#),
        Value::Bool(true)
    );
    assert_eq!(
        value(&mut live, r#"(str= (box-label b) "42")"#),
        Value::Bool(true)
    );
    assert!(!live.roots.contains_key("old"));
}
