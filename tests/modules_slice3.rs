//! Applicative functors through self-hosted admission, Core verification and execution.
use gneiss::{
    core::{
        ir::{CoreDef, CoreProgram, CoreType, DefId, DepRef, TypeId},
        verify,
    },
    diag::Diagnostic,
    live::frontend::{CompiledProject, Frontend, SelfHostedFrontend},
    project::Sysroot,
    span::Span,
    vm::{compile, vm::Vm},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::{mpsc, OnceLock},
    time::Instant,
};

type Sources = BTreeMap<String, String>;
struct Request {
    candidates: Vec<Sources>,
    fresh: bool,
    response: mpsc::Sender<Vec<Result<CompiledProject, Diagnostic>>>,
}
fn sysroot() -> Sysroot {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    Sysroot {
        stdlib: root.join("stdlib"),
        tools: Some(root.join("tools")),
        compiler: Some(root.join("compiler")),
    }
}
// Serialize each edit sequence in one request: another test cannot replace the
// warm cache between the baseline, hostile candidate, and last-good retry.
fn service() -> &'static mpsc::Sender<Request> {
    static SERVICE: OnceLock<mpsc::Sender<Request>> = OnceLock::new();
    SERVICE.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Request>();
        std::thread::Builder::new()
            .name("module-functor-conformance".into())
            .spawn(move || {
                let start = Instant::now();
                let frontend = SelfHostedFrontend::new(&sysroot(), false).unwrap();
                eprintln!("Slice 3 shared frontend: {:?}", start.elapsed());
                for request in rx {
                    let results = request
                        .candidates
                        .iter()
                        .map(|sources| {
                            let start = Instant::now();
                            let result = if request.fresh {
                                SelfHostedFrontend::new(&sysroot(), false)
                                    .unwrap()
                                    .compile_entry(sources, "")
                            } else {
                                frontend.compile_entry(sources, "")
                            };
                            eprintln!(
                                "Slice 3 compile fresh={}: {:?}",
                                request.fresh,
                                start.elapsed()
                            );
                            result
                        })
                        .collect();
                    request.response.send(results).unwrap();
                }
            })
            .unwrap();
        tx
    })
}
fn sequence(candidates: Vec<Sources>, fresh: bool) -> Vec<Result<CompiledProject, Diagnostic>> {
    let (response, result) = mpsc::channel();
    service()
        .send(Request {
            candidates,
            fresh,
            response,
        })
        .unwrap();
    result.recv().unwrap()
}
fn project(sources: Sources) -> Result<CompiledProject, Diagnostic> {
    sequence(vec![sources], false).pop().unwrap()
}
fn sources(source: &str) -> Sources {
    BTreeMap::from([("app.gneiss".into(), source.into())])
}
fn checked(source: &str) -> CoreProgram {
    let compiled = project(sources(source)).unwrap_or_else(|error| panic!("{error:?}\n{source}"));
    verify::verify(&compiled.core).unwrap();
    compiled.core
}
fn execute(core: &CoreProgram, entry: &str) -> (i64, String) {
    let mut vm = Vm::new(compile::compile(core).unwrap());
    let result = vm.run(&DefId(entry.into()), &[]).unwrap();
    (result, vm.stdout)
}
fn assert_error(error: &Diagnostic, source: &str, file: u32, reason: &str, offending: &str) {
    assert!(
        error.message.contains(reason),
        "expected {reason:?}: {error:?}\n{source}"
    );
    let start = source.rfind(offending).unwrap();
    assert_eq!(
        error.span,
        Span::new(file, start, start + offending.len()),
        "{error:?}\n{source}"
    );
}
fn reject(source: &str, reason: &str, offending: &str) -> Diagnostic {
    let error = project(sources(source)).expect_err("invalid functor must not publish Core");
    assert_error(&error, source, 0, reason, offending);
    error
}
fn definition<'a>(core: &'a CoreProgram, id: &str) -> &'a CoreDef {
    core.defs
        .iter()
        .find(|def| def.id.0 == id)
        .unwrap_or_else(|| panic!("missing {id}"))
}
fn nominal(core: &CoreProgram, id: &str) -> TypeId {
    match &definition(core, id).scheme.body {
        CoreType::Adt(id, _) => *id,
        ty => panic!("expected nominal type, got {ty:?}"),
    }
}
fn instance_prefix(functor: &str, arguments: &[&str]) -> String {
    let root = |name: &str| {
        let (file, local) = name.rsplit_once('.').unwrap();
        format!("R{}:{file}{}:{local}", file.len(), local.len())
    };
    let encoded = format!(
        "A{}{}[{}]",
        root(functor),
        arguments.len(),
        arguments.iter().map(|arg| root(arg)).collect::<String>()
    );
    format!(
        "@static-module/{}",
        encoded
            .bytes()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )
}
const BASE: &str = r#"(module test)
(define-sig Ord (type T) (decl compare : T -> T -> Bool))
(define-sig MapSig (type Key) (type (Map v))
  (decl empty : Map v) (decl singleton : Key -> v -> Map v))
(define-struct IntOrd (type T = Int)
  (decl compare : T -> T -> Bool) (define compare int<=))
(define-struct RevIntOrd (type T = Int)
  (decl compare : T -> T -> Bool) (define (compare x y) (int<= y x)))
(define-struct IntOrdAlias IntOrd)
(define-functor (MakeMap [K : Ord])
  (type Key = K.T)
  (define-type (Map v) Empty (Entry Key v))
  (decl empty : Map v) (define empty Empty)
  (decl singleton : Key -> v -> Map v)
  (define (singleton key value) (Entry key value)))
"#;
const APPLICATIONS: &str = r#"
(define-struct IntMap (MakeMap IntOrd))
(define-struct AliasMap (MakeMap IntOrdAlias))
(define-struct ReverseMap (MakeMap RevIntOrd))
"#;
const PAIR: &str = r#"
(define-functor (MakePairOrd [A : Ord] [B : Ord])
  (define-record T [first : A.T] [second : B.T])
  (decl compare : T -> T -> Bool)
  (define (compare x y)
    (if (A.compare (t-first x) (t-first y))
      (B.compare (t-second x) (t-second y)) false)))
"#;

#[test]
fn complete_contract_fixture_executes_with_shared_aliases_and_distinct_arguments() {
    let fixture = include_str!("fixtures/modules/slice1.gneiss");
    let source = format!(
        r#"{fixture}
(decl first : IntMap.Map Int) (define first (IntMap.singleton 1 7))
(decl alias : AliasMap.Map Int) (define alias first)
(decl reverse : ReverseMap.Map Int) (define reverse ReverseMap.empty)
(decl public : IntMap.Map Int) (define public (PublicMap.singleton 2 9))
(decl opaque : OpaqueIntMap.Map Int) (define opaque (OpaqueIntMap.singleton 3 11))
(decl main : [String] -> Int)
(define (main _)
  (match (OptionBind.and-then OptionBind.pure (Some alias))
    [None 0] [(Some value) (match value [IntMap.Empty 0] [(IntMap.Entry key value) value])]))
"#
    );
    let compiled = project(BTreeMap::from([
        ("app.gneiss".into(), source),
        (
            "ord.gneiss".into(),
            include_str!("../stdlib/gneiss/ord.gneiss").into(),
        ),
    ]))
    .unwrap();
    let core = compiled.core;
    verify::verify(&core).unwrap();
    assert_eq!(execute(&core, "app.ordered.main").0, 7);
    let map = nominal(&core, "app.ordered.first");
    assert_eq!(map, nominal(&core, "app.ordered.alias"));
    assert_ne!(map, nominal(&core, "app.ordered.reverse"));
    assert_eq!(core.types.iter().filter(|ty| ty.id == map).count(), 1);
    let prefix = instance_prefix("app.ordered.MakeMap", &["app.ordered.IntOrd"]);
    let defs: Vec<_> = core
        .defs
        .iter()
        .filter(|def| def.id.0.starts_with(&prefix))
        .collect();
    assert_eq!(defs.len(), 2);
    for name in ["empty", "singleton"] {
        assert_eq!(
            definition(&core, &format!("{prefix}.{name}")).deps,
            vec![DepRef::Type { id: map }]
        );
    }
    assert!(!core.defs.iter().any(
        |def| def.id.0.contains("@module-template/") || def.id.0.contains("@module-parameter/")
    ));
    assert!(!core
        .types
        .iter()
        .any(|ty| ty.name.contains("@module-template/") || ty.name.contains("@module-parameter/")));
}

#[test]
fn alias_applications_emit_the_same_fragment_and_ordered_parameters_separate_owners() {
    let body = r#"
(define-struct PairOrd (MakePairOrd IntOrd RevIntOrd))
(define-struct AliasPair (MakePairOrd IntOrdAlias RevIntOrd))
(define-struct Swapped (MakePairOrd RevIntOrd IntOrd))
(decl pair : PairOrd.T) (define pair (PairOrd.T 1 9))
(decl alias : AliasPair.T) (define alias pair)
(decl swapped : Swapped.T) (define swapped (Swapped.T 1 9))
(decl main : [String] -> Int)
(define (main _) (if (AliasPair.compare pair (AliasPair.T 2 8)) 7 0))
"#;
    let source = format!("{BASE}{PAIR}{body}");
    let core = checked(&source);
    assert_eq!(execute(&core, "test.main").0, 7);
    assert_eq!(nominal(&core, "test.pair"), nominal(&core, "test.alias"));
    assert_ne!(nominal(&core, "test.pair"), nominal(&core, "test.swapped"));
    let alternate = checked(&source.replace(
        "(MakePairOrd IntOrd RevIntOrd)",
        "(MakePairOrd IntOrdAlias RevIntOrd)",
    ));
    let prefix = instance_prefix("test.MakePairOrd", &["test.IntOrd", "test.RevIntOrd"]);
    let original: Vec<_> = core
        .defs
        .iter()
        .filter(|def| def.id.0.starts_with(&prefix))
        .collect();
    let alternate: Vec<_> = alternate
        .defs
        .iter()
        .filter(|def| def.id.0.starts_with(&prefix))
        .collect();
    assert!(!original.is_empty());
    assert_eq!(
        original, alternate,
        "application aliases must preserve the emitted template fragment"
    );
}

#[test]
fn unused_functors_are_checked_parametrically_without_emitting_abstract_core() {
    for (body, reason, offending) in [
        (
            "(decl compare : K.T -> K.T -> Bool) (define compare K.missing)",
            "member is not exposed",
            "K.missing",
        ),
        (
            "(decl value : K.T) (define value 1)",
            "type mismatch",
            "(define value 1)",
        ),
        (
            "(decl value : Int) (define value true)",
            "type mismatch",
            "(define value true)",
        ),
    ] {
        reject(
            &format!("{BASE}\n(define-functor (Bad [K : Ord]) {body})"),
            reason,
            offending,
        );
    }
    reject(&format!("{BASE}\n(define-functor (Wrong [K : Ord]) : (sig (decl id : Int -> Int)) (define (id x) x))"),
        "signature value scheme mismatch", "id");
    reject("(module test) (define-functor (Unused [K : (sig (type (T a)))]) (decl value : K.T) (define value 1))",
        "type constructor arity mismatch", "K.T");
    let bad_result = format!("{BASE}\n(define-functor (BadResult [K : Ord]) : (sig (decl value : Int)) (decl value : Bool) (define value true))");
    let error =
        project(sources(&bad_result)).expect_err("unused result annotations must be checked");
    assert!(
        error.message.contains("signature value scheme mismatch"),
        "{error:?}"
    );
    let start = bad_result.find("(decl value : Bool)").unwrap() + "(decl ".len();
    assert_eq!(error.span, Span::new(0, start, start + "value".len()));
    let core = checked(&format!(
        r#"{BASE}
(define-functor (Polymorphic [P : (sig (decl anything : a))])
  (decl integer : Int) (define integer P.anything)
  (decl boolean : Bool) (define boolean P.anything))
(define-functor (Unused [K : Ord])
  (define-struct Local (MakeMap K))
  (decl compare : K.T -> K.T -> Bool) (define compare K.compare))
(decl main : [String] -> Int) (define (main _) 7)
"#
    ));
    assert_eq!(execute(&core, "test.main").0, 7);
    assert!(!core.defs.iter().any(|def| def.id.0.starts_with('@')));
    assert!(!core
        .types
        .iter()
        .any(|ty| ty.name.contains("Map") || ty.name.starts_with('@')));
}

#[test]
fn argument_count_matching_and_nominal_mismatch_report_source_references() {
    let base =
        format!("{BASE}{PAIR}{APPLICATIONS}\n(define-struct OptionBind (type (M a) = Option a))");
    reject(
        &format!("{base}\n(define-struct Bad (MakeMap OptionBind))"),
        "functor argument signature mismatch",
        "OptionBind",
    );
    let arity = reject(
        &format!("{base}\n(define-struct Bad (MakePairOrd IntOrd))"),
        "functor argument count mismatch",
        "(MakePairOrd IntOrd)",
    );
    let detail = format!("{} {:?}", arity.message, arity.notes);
    assert!(
        detail.contains("expected 2") && detail.contains("got 1"),
        "{detail}"
    );
    let mismatch = reject(
        &format!("{base}\n(decl wrong : IntMap.Map Int) (define wrong ReverseMap.empty)"),
        "type mismatch",
        "ReverseMap.empty",
    );
    let detail = format!("{:?}", mismatch.notes);
    assert!(
        detail.contains("test.MakeMap(test.IntOrd)")
            && detail.contains("test.MakeMap(test.RevIntOrd)"),
        "canonical owners missing: {mismatch:?}"
    );
}

#[test]
fn recursive_functor_template_graphs_reject_the_closing_reference() {
    for (declarations, closing) in [
        ("(define-functor (F [K : Ord]) (define-struct Recur (F K)))", "F"),
        ("(define-functor (F [K : Ord]) (define-struct Next (G K)))\n(define-functor (G [K : Ord]) (define-struct Next (F K)))", "F"),
    ] {
        let error = reject(&format!("{BASE}\n{declarations}"), "cyclic module dependency", closing);
        assert!(!error.notes.is_empty(), "cycle definitions must be related: {error:?}");
    }
}

#[test]
fn transparent_and_sealed_functor_results_preserve_capability_views() {
    let transparent = BASE.replace(
        "(define-functor (MakeMap [K : Ord])",
        "(define-functor (MakeMap [K : Ord]) : (MapSig :where [Key K.T])",
    );
    let annotated_demand = format!(
        r#"{transparent}
(define-struct PublicDemand (MakeMap IntOrd))
(define-struct HiddenOrd :seal Ord IntOrd)
(define-struct HiddenDemand (MakeMap HiddenOrd))
(decl make : HiddenOrd.T -> HiddenDemand.Map Bool)
(define (make key) (HiddenDemand.singleton key true))
(decl main : [String] -> Int) (define (main _) 7)
"#
    );
    assert_eq!(execute(&checked(&annotated_demand), "test.main").0, 7);
    let hidden = BASE.split_once("(define-functor").unwrap().1;
    let hidden = format!("(define-functor{hidden}").replace(
        "(MakeMap [K : Ord])",
        "(MakeHiddenMap [K : Ord]) :seal (MapSig :where [Key K.T])",
    );
    let prefix = format!("{transparent}\n{hidden}\n(define-struct Visible (MakeMap IntOrd))\n(define-struct Hidden (MakeHiddenMap IntOrd))");
    let good = format!(
        r#"{prefix}
(decl value : Hidden.Map Int) (define value (Hidden.singleton 1 7))
(decl consume : Hidden.Map Int -> Int) (define (consume _) 7)
(decl main : [String] -> Int) (define (main _) (consume value))
"#
    );
    assert_eq!(execute(&checked(&good), "test.main").0, 7);
    reject(
        &format!("{prefix}\n(define bad Hidden.Empty)"),
        "member is not exposed",
        "Hidden.Empty",
    );
    // Transparent result projection also limits exported names, but retains Key.
    reject(
        &format!("{prefix}\n(define bad Visible.Empty)"),
        "member is not exposed",
        "Visible.Empty",
    );
    let same_owner = format!(
        "{BASE}{APPLICATIONS}\n(define-struct Sealed :seal (MapSig :where [Key Int]) IntMap)"
    );
    let valid = format!("{same_owner}\n(decl main : [String] -> Int) (define (main _) 7)");
    let hostile =
        format!("{same_owner}\n(define bad (: IntMap.singleton Int -> Int -> Sealed.Map Int))");
    let result = sequence(
        vec![sources(&valid), sources(&hostile), sources(&valid)],
        false,
    );
    assert_eq!(
        result[0].as_ref().unwrap().core,
        result[2].as_ref().unwrap().core
    );
    assert_error(
        result[1].as_ref().unwrap_err(),
        &hostile,
        0,
        "abstract type equation is not exposed",
        "IntMap.singleton",
    );
}

#[test]
fn parameter_signature_polymorphism_nested_members_and_prior_parameters_are_checked() {
    let core = checked(
        r#"(module test)
(define-sig Bind (type (M a)) (decl pure : a -> M a))
(define-sig Nested (struct Inner : (sig (type T) (decl value : T))))
(define-struct OptionBind (type (M a) = Option a)
  (decl pure : a -> M a) (define pure Some))
(define-struct NestedInt (define-struct Inner (type T = Int)
  (decl value : T) (define value 7)))
(define-functor (Use [B : Bind] [N : Nested])
  (decl int : B.M Int) (define int (B.pure 1))
  (decl bool : B.M Bool) (define bool (B.pure true))
  (decl value : N.Inner.T) (define value N.Inner.value))
(define-functor (Related [A : (sig (type T) (decl value : T))]
                         [B : (sig (type T = A.T) (decl value : T))])
  (decl first : A.T) (define first B.value))
(define-struct A (type T = Int) (decl value : T) (define value 7))
(define-struct B (type T = Int) (decl value : T) (define value 9))
(define-struct Used (Use OptionBind NestedInt))
(define-struct Same (Related A B))
(decl main : [String] -> Int)
(define (main _) (match Used.bool [None 0] [(Some yes) (if yes (+ Used.value Same.first) 0)]))
"#,
    );
    assert_eq!(execute(&core, "test.main").0, 16);
    for (declaration, offending) in [
        ("(define-functor (Bad [A : (sig (type T = A.T))]))", "A.T"),
        (
            "(define-functor (Bad [A : (sig (type T = B.T))] [B : (sig (type T))]))",
            "B.T",
        ),
    ] {
        reject(
            &format!("(module test)\n{declaration}"),
            "functor parameter signature cannot reference itself or a later parameter",
            offending,
        );
    }
}

fn cross_file_sources() -> Sources {
    let ordered = BASE.replacen("(module test)", "(module ordered)", 1)
        .replace("(decl empty : Map v) (define empty Empty)",
            "(decl empty : Map v) (define empty Empty)\n  (decl initialize : Unit -> Int) (define (initialize _) (io-print \"instance\\n\") 7)\n  (decl stamp : Int) (define stamp (initialize ()))");
    BTreeMap::from([
        ("a.gneiss".into(), "(module a)\n(import ordered as ordered)\n(define-struct M1 (ordered.MakeMap ordered.IntOrd))\n(decl value : M1.Map Int) (define value (M1.singleton 1 7))\n".into()),
        ("b.gneiss".into(), "(module b)\n(import ordered as ordered)\n(define-struct M2 (ordered.MakeMap ordered.IntOrd))\n(decl value : M2.Map Int) (define value (M2.singleton 2 9))\n".into()),
        ("ordered.gneiss".into(), ordered),
        ("test.gneiss".into(), "(module test)\n(import a as a)\n(import b as b)\n(decl from-a : a.M1.Map Int) (define from-a b.value)\n(decl main : [String] -> Int)\n(define (main _) (match from-a [a.M1.Empty 0] [(a.M1.Entry key value) value]))\n".into()),
    ])
}
fn assert_same_metadata(left: &CompiledProject, right: &CompiledProject) {
    assert_eq!(left.entry, right.entry);
    assert_eq!(
        left.modules.keys().collect::<Vec<_>>(),
        right.modules.keys().collect::<Vec<_>>()
    );
    for (name, left) in &left.modules {
        let right = &right.modules[name];
        assert_eq!(left.source, right.source, "{name}");
        assert_eq!(left.path, right.path, "{name}");
        assert_eq!(left.file_id, right.file_id, "{name}");
        assert_eq!(left.types, right.types, "{name}");
        assert_eq!(left.values, right.values, "{name}");
        assert_eq!(left.docs, right.docs, "{name}");
        assert_eq!(left.exports, right.exports, "{name}");
        let forms = |module: &gneiss::live::store::LoadedModule| {
            module
                .forms
                .iter()
                .map(|form| (form.kind.clone(), form.name.clone(), form.span))
                .collect::<Vec<_>>()
        };
        assert_eq!(forms(left), forms(right));
    }
    assert_eq!(
        left.sources
            .iter()
            .map(|source| (&source.path, &source.text))
            .collect::<Vec<_>>(),
        right
            .sources
            .iter()
            .map(|source| (&source.path, &source.text))
            .collect::<Vec<_>>()
    );
    let types = |project: &CompiledProject| {
        project
            .type_metadata
            .iter()
            .map(|(id, metadata)| {
                (
                    *id,
                    metadata.is_record,
                    metadata.doc.clone(),
                    metadata.record_fields.clone(),
                    metadata.module.clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(types(left), types(right));
}
fn assert_shared_instance(core: &CoreProgram) -> TypeId {
    verify::verify(core).unwrap();
    let id = nominal(core, "a.value");
    assert_eq!(id, nominal(core, "b.value"));
    assert_eq!(core.types.iter().filter(|ty| ty.id == id).count(), 1);
    let prefix = instance_prefix("ordered.MakeMap", &["ordered.IntOrd"]);
    let ids: Vec<_> = core
        .defs
        .iter()
        .filter(|def| def.id.0.starts_with(&prefix))
        .map(|def| &def.id)
        .collect();
    assert_eq!(ids.len(), 4);
    assert_eq!(ids.iter().collect::<BTreeSet<_>>().len(), ids.len());
    assert_eq!(execute(core, "test.main"), (9, "instance\n".into()));
    id
}

#[test]
fn cross_file_instances_have_canonical_ownership_and_initialize_once_in_any_requester_order() {
    let sources = cross_file_sources();
    let mut reversed = sources.clone();
    reversed.get_mut("test.gneiss").unwrap().replace_range(
        ..,
        &sources["test.gneiss"].replace(
            "(import a as a)\n(import b as b)",
            "(import b as b)\n(import a as a)",
        ),
    );
    let results = sequence(vec![sources, reversed], false);
    let first = &results[0].as_ref().unwrap().core;
    let reversed = &results[1].as_ref().unwrap().core;
    assert_eq!(
        assert_shared_instance(first),
        assert_shared_instance(reversed)
    );
    let prefix = instance_prefix("ordered.MakeMap", &["ordered.IntOrd"]);
    let fragment = |core: &CoreProgram| {
        core.defs
            .iter()
            .filter(|def| def.id.0.starts_with(&prefix))
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(fragment(first), fragment(reversed));
    let id = nominal(first, "a.value");
    assert_eq!(
        first.types.iter().find(|ty| ty.id == id),
        reversed.types.iter().find(|ty| ty.id == id)
    );
}

#[test]
fn warm_cache_matches_cold_across_upstream_body_interface_layout_edits_and_requester_removal() {
    let baseline = cross_file_sources();
    let mut body = baseline.clone();
    body.get_mut("ordered.gneiss").unwrap().replace_range(
        ..,
        &baseline["ordered.gneiss"].replace(
            "(define compare int<=)",
            "(define (compare x y) (int<= y x))",
        ),
    );
    let mut interface = body.clone();
    interface.insert(
        "ordered.gneiss".into(),
        body["ordered.gneiss"]
            .replace("-> Bool", "-> Int")
            .replace("(int<= y x)", "(if (int<= y x) 1 0)"),
    );
    let mut layout = interface.clone();
    let changed = layout["ordered.gneiss"]
        .replace("(Entry Key v)", "(Entry Key v String)")
        .replace("(Entry key value)", "(Entry key value \"layout\")");
    layout.insert("ordered.gneiss".into(), changed);
    let changed =
        layout["test.gneiss"].replace("(a.M1.Entry key value)", "(a.M1.Entry key value text)");
    layout.insert("test.gneiss".into(), changed);
    let mut removed = baseline.clone();
    removed.remove("a.gneiss");
    removed.insert("test.gneiss".into(), "(module test)\n(import b as b)\n(decl main : [String] -> Int) (define (main _) (match b.value [b.M2.Empty 0] [(b.M2.Entry key value) value]))".into());
    let candidates = vec![baseline.clone(), baseline, body, interface, layout, removed];
    let warm = sequence(candidates.clone(), false);
    let cold = sequence(candidates[1..].to_vec(), true);
    assert_eq!(
        warm[0].as_ref().unwrap().core,
        warm[1].as_ref().unwrap().core
    );
    for (index, (warm, cold)) in warm.iter().skip(1).zip(&cold).enumerate() {
        let warm = warm
            .as_ref()
            .unwrap_or_else(|error| panic!("warm {index}: {error:?}"));
        let cold = cold
            .as_ref()
            .unwrap_or_else(|error| panic!("cold {index}: {error:?}"));
        verify::verify(&warm.core).unwrap();
        assert_eq!(warm.core, cold.core, "candidate {index}");
        assert_same_metadata(warm, cold);
        assert_eq!(execute(&warm.core, "test.main"), (9, "instance\n".into()));
    }
    let core = |index: usize| &warm[index].as_ref().unwrap().core;
    let original = nominal(core(0), "b.value");
    assert_eq!(
        original,
        nominal(core(2), "b.value"),
        "comparator bodies do not enter nominal keys"
    );
    assert_ne!(
        definition(core(0), "ordered.IntOrd.compare").body,
        definition(core(2), "ordered.IntOrd.compare").body
    );
    assert_ne!(
        original,
        nominal(core(4), "b.value"),
        "layout revisions propagate into instances"
    );
    assert_eq!(
        original,
        nominal(core(5), "b.value"),
        "removing one requester cannot change canonical ownership"
    );
}

#[test]
fn hostile_warm_argument_check_and_failed_candidates_preserve_last_good_artifacts() {
    let valid = cross_file_sources();
    let mut bad = valid.clone();
    bad.get_mut("ordered.gneiss")
        .unwrap()
        .push_str("\n(define-struct OptionBind (type (M a) = Option a))");
    bad.insert(
        "b.gneiss".into(),
        valid["b.gneiss"].replace(
            "(ordered.MakeMap ordered.IntOrd)",
            "(ordered.MakeMap ordered.OptionBind)",
        ),
    );
    let mut hidden = valid.clone();
    hidden.insert(
        "ordered.gneiss".into(),
        valid["ordered.gneiss"].replace(
            "(define-functor (MakeMap [K : Ord])",
            "(define-functor (MakeMap [K : Ord]) :seal (MapSig :where [Key K.T])",
        ),
    );
    hidden.insert(
        "test.gneiss".into(),
        "(module test)\n(import a as a)\n(import b as b)\n(define bad a.M1.Empty)".into(),
    );
    let results = sequence(
        vec![
            valid.clone(),
            bad.clone(),
            valid.clone(),
            hidden.clone(),
            valid.clone(),
        ],
        false,
    );
    assert_error(
        results[1].as_ref().unwrap_err(),
        &bad["b.gneiss"],
        1,
        "functor argument signature mismatch",
        "ordered.OptionBind",
    );
    assert_error(
        results[3].as_ref().unwrap_err(),
        &hidden["test.gneiss"],
        3,
        "member is not exposed",
        "a.M1.Empty",
    );
    let first = results[0].as_ref().unwrap();
    for index in [2, 4] {
        let restored = results[index].as_ref().unwrap();
        assert_eq!(first.core, restored.core);
        assert_same_metadata(first, restored);
    }
    let cold = sequence(vec![valid], true).pop().unwrap().unwrap();
    assert_eq!(first.core, cold.core);
    assert_same_metadata(first, &cold);
}

#[test]
fn canonical_instance_hits_do_not_widen_a_sealed_argument_view() {
    let base = format!(
        r#"{BASE}
(define-struct IntMap (MakeMap IntOrd))
(define-struct HiddenOrd :seal Ord IntOrd)
(define-struct HiddenMap (MakeMap HiddenOrd))
(decl main : [String] -> Int) (define (main _) 7)
"#
    );
    let hostile =
        format!("{base}\n(define bad (: HiddenMap.singleton Int -> Int -> HiddenMap.Map Int))");
    let hostile_constructor =
        format!("{base}\n(define bad (: HiddenMap.Entry Int -> Int -> HiddenMap.Map Int))");
    let candidates = vec![
        sources(&base),
        sources(&hostile),
        sources(&hostile_constructor),
        sources(&base),
    ];
    let warm = sequence(candidates.clone(), false);
    let cold = sequence(candidates[..3].to_vec(), true);
    assert_eq!(
        warm[0].as_ref().unwrap().core,
        warm[3].as_ref().unwrap().core
    );
    for results in [&warm, &cold] {
        let first = results[0].as_ref().unwrap();
        assert_error(
            results[1].as_ref().unwrap_err(),
            &hostile,
            0,
            "abstract type equation is not exposed",
            "HiddenMap.singleton",
        );
        assert_error(
            results[2].as_ref().unwrap_err(),
            &hostile_constructor,
            0,
            "abstract type equation is not exposed",
            "HiddenMap.Entry",
        );
        verify::verify(&first.core).unwrap();
        let prefix = instance_prefix("test.MakeMap", &["test.IntOrd"]);
        assert_eq!(
            first
                .core
                .defs
                .iter()
                .filter(|def| def.id.0.starts_with(&prefix))
                .count(),
            2
        );
    }
    assert_eq!(
        warm[0].as_ref().unwrap().core,
        cold[0].as_ref().unwrap().core
    );
}

#[test]
fn nested_concrete_instance_bodies_and_local_applications_use_canonical_owners() {
    let core = checked(&format!(
        r#"{BASE}
(define-functor (Bundle [K : Ord])
  (define-struct Local (MakeMap K))
  (define-struct Inner
    (define-type T (Box K.T))
    (decl make : K.T -> T) (define make Box)))
(define-struct A (Bundle IntOrd))
(define-struct Alias (Bundle IntOrdAlias))
(decl box : A.Inner.T) (define box (Alias.Inner.make 7))
(decl item : A.Local.Map Int) (define item (Alias.Local.singleton 1 9))
(decl main : [String] -> Int)
(define (main _) (match box [(A.Inner.Box n) n]))
"#
    ));
    assert_eq!(execute(&core, "test.main").0, 7);
    let encoded = "MAR4:test6:Bundle1[R4:test6:IntOrd]5:Inner";
    let prefix = format!(
        "@static-module/{}",
        encoded
            .bytes()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    assert_eq!(
        definition(&core, &format!("{prefix}.make")).deps,
        vec![DepRef::Type {
            id: nominal(&core, "test.box")
        }]
    );
    let local = instance_prefix("test.MakeMap", &["test.IntOrd"]);
    assert!(core
        .defs
        .iter()
        .any(|def| def.id.0 == format!("{local}.singleton")));
    assert!(!core
        .defs
        .iter()
        .any(|def| def.id.0.starts_with("test.A.") || def.id.0.starts_with("test.Alias.")));
}

#[test]
fn sealed_argument_constructor_fields_stay_abstract_in_calls_and_patterns() {
    let base = format!(
        r#"{BASE}
(define-struct IntMap (MakeMap IntOrd))
(define-struct HiddenOrd :seal Ord IntOrd)
(define-struct HiddenMap (MakeMap HiddenOrd))
"#
    );
    reject(
        &format!("{base}\n(define bad (HiddenMap.Entry 1 true))"),
        "abstract type equation is not exposed",
        "1",
    );
    reject(
        &format!(
            r#"{base}
(decl bad : HiddenMap.Map Bool -> Bool)
(define (bad value) (match value [HiddenMap.Empty false]
  [(HiddenMap.Entry key _) (int<= key 0)]))
"#
        ),
        "abstract type equation is not exposed",
        "key",
    );
    let core = checked(
        r#"(module test)
(define-sig Key (type T) (decl key : T))
(define-struct Source (type T = Int) (decl key : T) (define key 7))
(define-struct Hidden :seal Key Source)
(define-functor (Make [K : Key])
  (define-type (T a b) (C b K.T a)))
(define-struct Public (Make Source))
(define-struct Private (Make Hidden))
(define constructor Private.C)
(decl value : Private.T Int Bool)
(define value (constructor true Hidden.key 9))
(decl main : [String] -> Int)
(define (main _) (match value [(Private.C yes key value) (if yes value 0)]))
"#,
    );
    assert_eq!(execute(&core, "test.main").0, 9);
}

#[test]
fn cross_file_public_and_sealed_arguments_share_fragments_without_sharing_capabilities() {
    let original = cross_file_sources();
    let mut sources = original.clone();
    sources
        .get_mut("ordered.gneiss")
        .unwrap()
        .push_str("\n(define-struct HiddenOrd :seal Ord IntOrd)\n");
    sources.insert("b.gneiss".into(), "(module b)\n(import ordered as ordered)\n(define-struct M2 (ordered.MakeMap ordered.HiddenOrd))\n(decl value : M2.Map Int) (define value M2.empty)".into());
    sources.insert("test.gneiss".into(), "(module test)\n(import a as a)\n(import b as b)\n(decl main : [String] -> Int) (define (main _) (match a.value [a.M1.Empty 0] [(a.M1.Entry key value) value]))".into());
    let mut reversed = sources.clone();
    reversed.insert(
        "test.gneiss".into(),
        sources["test.gneiss"].replace(
            "(import a as a)\n(import b as b)",
            "(import b as b)\n(import a as a)",
        ),
    );
    let mut hostile = sources.clone();
    hostile
        .get_mut("b.gneiss")
        .unwrap()
        .push_str("\n(define bad (: M2.singleton Int -> Int -> M2.Map Int))");
    let mut hostile_ctor = sources.clone();
    hostile_ctor
        .get_mut("b.gneiss")
        .unwrap()
        .push_str("\n(define bad (: M2.Entry Int -> Int -> M2.Map Int))");
    let results = sequence(
        vec![sources, reversed, hostile.clone(), hostile_ctor.clone()],
        false,
    );
    let prefix = instance_prefix("ordered.MakeMap", &["ordered.IntOrd"]);
    for result in &results[..2] {
        let core = &result.as_ref().unwrap().core;
        verify::verify(core).unwrap();
        assert_eq!(nominal(core, "a.value"), nominal(core, "b.value"));
        assert_eq!(
            core.defs
                .iter()
                .filter(|def| def.id.0.starts_with(&prefix))
                .count(),
            4
        );
        assert_eq!(execute(core, "test.main"), (7, "instance\n".into()));
    }
    assert_error(
        results[2].as_ref().unwrap_err(),
        &hostile["b.gneiss"],
        1,
        "abstract type equation is not exposed",
        "M2.singleton",
    );
    assert_error(
        results[3].as_ref().unwrap_err(),
        &hostile_ctor["b.gneiss"],
        1,
        "abstract type equation is not exposed",
        "M2.Entry",
    );
}

#[test]
fn imported_parameter_signatures_keep_definition_site_source_spans() {
    let library = format!(
        "(module signatures)\n; {}\n(define-sig Ord (type T) (decl compare : T -> T -> Bool))",
        "definition-site padding ".repeat(100)
    );
    let client = r#"(module test)
(import signatures as signatures)
(define-functor (Compare [K : signatures.Ord])
  (decl compare : K.T -> K.T -> Bool)
  (define compare K.compare))
(define-struct IntOrd (type T = Int)
  (decl compare : T -> T -> Bool) (define compare int<=))
(define-struct Applied (Compare IntOrd))
(decl main : [String] -> Int)
(define (main _) (if (Applied.compare 1 2) 7 0))
"#;
    let result = project(BTreeMap::from([
        ("signatures.gneiss".into(), library),
        ("test.gneiss".into(), client.into()),
    ]))
    .unwrap();
    verify::verify(&result.core).unwrap();
    assert_eq!(execute(&result.core, "test.main"), (7, String::new()));
}

#[test]
fn parameter_shadowing_cannot_retain_outer_structure_members() {
    reject(
        r#"(module test)
(define-sig S (type T))
(define-struct K (type T = Int) (decl missing : Int) (define missing 7))
(define-functor (Bad [K : S]) (decl bad : Int) (define bad K.missing))
"#,
        "member is not exposed",
        "K.missing",
    );
}

#[test]
fn sealed_argument_nominal_views_cannot_bridge_through_public_constructor_paths() {
    let source = format!(
        r#"{BASE}{APPLICATIONS}
(define-struct HiddenOrd :seal Ord IntOrd)
(define-struct HiddenMap (MakeMap HiddenOrd))
(decl leak : HiddenOrd.T -> Int)
(define (leak key)
  (match (HiddenMap.Entry key true)
    [(IntMap.Entry raw _) raw]
    [_ 0]))
"#
    );
    reject(
        &source,
        "abstract type equation is not exposed",
        "(IntMap.Entry raw _)",
    );
    let source = r#"(module test)
(define-sig Key (type T))
(define-struct KeyInt (type T = Int))
(define-struct HiddenKey :seal Key KeyInt)
(define-functor (Wrap [K : Key])
  (define-type Inner (Inner K.T))
  (define-type Outer (Outer Inner))
  (define-struct Child (define-type Box (Box Outer))))
(define-struct Public (Wrap KeyInt))
(define-struct Private (Wrap HiddenKey))
(decl leak : Private.Child.Box -> Int)
(define (leak box)
  (match (: box Private.Child.Box) [(Public.Child.Box (Public.Outer (Public.Inner key))) key]))
"#;
    reject(
        source,
        "abstract type equation is not exposed",
        "(Public.Child.Box (Public.Outer (Public.Inner key)))",
    );
    let accepted = source.replace(
        "[(Public.Child.Box (Public.Outer (Public.Inner key))) key]",
        "[(Private.Child.Box (Private.Outer (Private.Inner _))) 7]",
    );
    let accepted = format!("{accepted}\n(decl main : [String] -> Int) (define (main _) 7)");
    assert_eq!(execute(&checked(&accepted), "test.main").0, 7);
}
