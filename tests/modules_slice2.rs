//! Slice 2 admission through the real compiler service and unchanged Core/VM.
use gneiss::{
    core::{
        ir::{CoreProgram, DefId, DepRef},
        verify,
    },
    diag::Diagnostic,
    live::frontend::{CompiledProject, Frontend, SelfHostedFrontend},
    project::Sysroot,
    span::Span,
    vm::{compile, vm::Vm},
};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{mpsc, OnceLock},
    time::Instant,
};

struct Request {
    sources: BTreeMap<String, String>,
    fresh: bool,
    response: mpsc::Sender<Result<CompiledProject, Diagnostic>>,
}
fn sysroot() -> Sysroot {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    Sysroot {
        stdlib: root.join("stdlib"),
        tools: Some(root.join("tools")),
        compiler: Some(root.join("compiler")),
    }
}
// The frontend owns Rc/RefCell VM state. A single owner thread shares its cold
// compilation across tests without adding unsafe Send/Sync implementations.
fn service() -> &'static mpsc::Sender<Request> {
    static SERVICE: OnceLock<mpsc::Sender<Request>> = OnceLock::new();
    SERVICE.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Request>();
        std::thread::Builder::new()
            .name("module-conformance".into())
            .spawn(move || {
                let start = Instant::now();
                let frontend = SelfHostedFrontend::new(&sysroot(), false).unwrap();
                eprintln!(
                    "modules Slice 2 shared frontend initialization: {:?}",
                    start.elapsed()
                );
                for request in rx {
                    let start = Instant::now();
                    let result = if request.fresh {
                        SelfHostedFrontend::new(&sysroot(), false)
                            .unwrap()
                            .compile_entry(&request.sources, "")
                    } else {
                        frontend.compile_entry(&request.sources, "")
                    };
                    eprintln!(
                        "modules Slice 2 compile (fresh={}): {:?}",
                        request.fresh,
                        start.elapsed()
                    );
                    request.response.send(result).unwrap();
                }
            })
            .unwrap();
        tx
    })
}
fn project(sources: BTreeMap<String, String>, fresh: bool) -> Result<CompiledProject, Diagnostic> {
    let (tx, rx) = mpsc::channel();
    service()
        .send(Request {
            sources,
            fresh,
            response: tx,
        })
        .unwrap();
    rx.recv().unwrap()
}
fn sources(source: &str) -> BTreeMap<String, String> {
    BTreeMap::from([("test.gneiss".into(), source.into())])
}
fn checked(source: &str) -> CoreProgram {
    let result =
        project(sources(source), false).unwrap_or_else(|error| panic!("{error}\n{source}"));
    verify::verify(&result.core).unwrap();
    result.core
}
fn run(core: &CoreProgram, entry: &str) -> i64 {
    Vm::new(compile::compile(core).unwrap())
        .run(&DefId(entry.into()), &[])
        .unwrap()
}
fn reject(source: &str, reason: &str, offending: &str) -> Diagnostic {
    let error = project(sources(source), false).expect_err("invalid module program was accepted");
    assert!(
        error.message.contains(reason),
        "expected {reason:?}, got {error:?}\n{source}"
    );
    let start = source.rfind(offending).expect("offending source exists");
    assert_eq!(
        error.span,
        Span::new(0, start, start + offending.len()),
        "{error:?}\n{source}"
    );
    error
}
const MAP: &str = r#"(module test)
(define-sig MapSig
  (type Key)
  (type (Map v))
  (decl empty : Map v)
  (decl singleton : Key -> v -> Map v))
(define-struct IntMap
  (type Key = Int)
  (define-type (Map v) Empty (Entry Key v))
  (decl empty : Map v)
  (define empty Empty)
  (decl singleton : Key -> v -> Map v)
  (define (singleton key value) (Entry key value)))
(define-struct PublicMap : MapSig IntMap)
(define-struct OpaqueIntMap :seal (MapSig :where [Key Int]) IntMap)
(define-struct AliasMap IntMap)
"#;
const BIND: &str = r#"(module test)
(define-sig Bind
  (type (M a))
  (decl pure : a -> M a)
  (decl and-then : (a -> M b) -> M a -> M b))
(define-struct OptionBind : (Bind :where [(M a) (Option a)])
  (type (M a) = Option a)
  (decl pure : a -> M a)
  (define (pure x) (Some x))
  (decl and-then : (a -> M b) -> M a -> M b)
  (define-fn and-then [(f None) None] [(f (Some x)) (f x)]))
"#;

#[test]
fn signatures_concrete_structures_and_minimal_dependencies() {
    let core = checked(
        r#"(module test)
(define-type Ordering Less Equal Greater)
(define-sig Ord (type T) (decl compare : T -> T -> Ordering))
(define-struct IntOrd
  (type T = Int)
  (decl compare : T -> T -> Ordering)
  (define (compare x y) (if (int< x y) Less (if (int= x y) Equal Greater))))
(define-struct PublicOrd : Ord IntOrd)
(define-struct Constant
  (decl seven : Int)
  (define seven 7))
(decl main : [String] -> Int)
(define (main _) (match (PublicOrd.compare 1 2) [Less Constant.seven] [Equal 0] [Greater 0]))
"#,
    );
    assert_eq!(run(&core, "test.main"), 7);
    let constant = core
        .defs
        .iter()
        .find(|def| def.id.0 == "test.Constant.seven")
        .unwrap();
    assert!(constant.deps.is_empty(), "membership adds no dependencies");
    let compare = core
        .defs
        .iter()
        .find(|def| def.id.0 == "test.IntOrd.compare")
        .unwrap();
    let ordering = core
        .types
        .iter()
        .find(|ty| ty.name == "test.Ordering")
        .unwrap();
    assert_eq!(compare.deps, vec![DepRef::Type { id: ordering.id }]);
    assert!(!core
        .defs
        .iter()
        .any(|def| def.id.0.starts_with("test.PublicOrd.")));
}

#[test]
fn transparent_opaque_and_alias_views_erase_without_duplicate_declarations() {
    let core = checked(&format!(
        r#"{MAP}
(decl public : IntMap.Map Int)
(define public (PublicMap.singleton 1 7))
(decl private : OpaqueIntMap.Map Int)
(define private (OpaqueIntMap.singleton 2 9))
(decl alias : AliasMap.Map Int)
(define alias public)
(decl main : [String] -> Int)
(define (main _) (match alias [IntMap.Empty 0] [(IntMap.Entry key value) value]))
"#
    ));
    assert_eq!(run(&core, "test.main"), 7);
    assert_eq!(
        core.types
            .iter()
            .filter(|ty| ty.name.starts_with("test."))
            .count(),
        1
    );
    assert_eq!(
        core.defs
            .iter()
            .filter(|def| def.id.0.starts_with("test.IntMap."))
            .count(),
        2
    );
    for view in ["PublicMap", "OpaqueIntMap", "AliasMap"] {
        assert!(!core
            .defs
            .iter()
            .any(|def| def.id.0.starts_with(&format!("test.{view}."))));
        assert!(!core
            .types
            .iter()
            .any(|ty| ty.name.starts_with(&format!("test.{view}."))));
    }
}

#[test]
fn first_order_parameterized_equations_and_nested_refinements_execute() {
    let bind = checked(&format!(
        r#"{BIND}
(decl main : [String] -> Int)
(define (main _) (match (OptionBind.and-then OptionBind.pure (Some 7)) [None 0] [(Some n) n]))
"#
    ));
    assert_eq!(run(&bind, "test.main"), 7);
    // Core has only fully applied nominal types; no synthetic M declaration.
    assert!(!bind.types.iter().any(|ty| ty.name.contains("OptionBind")));
    let nested = checked(
        r#"(module test)
(define-sig OuterSig (struct Inner : (sig (type T) (decl value : T))))
(define-struct InnerImpl (type T = Int) (decl value : T) (define value 7))
(define-struct Outer : (OuterSig :where [Inner.T Int])
  (define-struct Inner InnerImpl))
(define-struct Inline : (sig (type T = Int) (decl value : T)) InnerImpl)
(decl main : [String] -> Int)
(define (main _) (+ Outer.Inner.value Inline.value))
"#,
    );
    assert_eq!(run(&nested, "test.main"), 14);
}

#[test]
fn file_exports_imports_preserve_public_nested_and_alias_views() {
    let modules = BTreeMap::from([
        (
            "ordered.gneiss".into(),
            r#"(module ordered)
(export Ord IntOrd Outer Alias)
(define-sig Ord (type T) (decl compare : T -> T -> Bool))
(define-struct IntOrd (type T = Int) (decl compare : T -> T -> Bool) (define compare int<=))
(define-struct Outer (define-struct Inner : Ord IntOrd))
(define-struct Alias Outer)
"#
            .into(),
        ),
        (
            "test.gneiss".into(),
            r#"(module test)
(import ordered as ordered)
(import ordered [Ord IntOrd])
(define-struct Local : Ord IntOrd)
(decl answer : ordered.Outer.Inner.T)
(define answer 7)
(decl main : [String] -> Int)
(define (main _) (if (ordered.Alias.Inner.compare answer 9) (if (Local.compare 1 2) answer 0) 0))
"#
            .into(),
        ),
    ]);
    let core = project(modules, false).unwrap().core;
    verify::verify(&core).unwrap();
    assert_eq!(run(&core, "test.main"), 7);
}

#[test]
fn cross_file_sealed_structure_exports_keep_abstract_values_usable() {
    let implementation = MAP.replacen(
        "(module test)",
        "(module ordered)\n(export MapSig OpaqueIntMap)",
        1,
    );
    let client = r#"(module test)
(import ordered as ordered)
(import ordered [OpaqueIntMap])
(define-struct Alias OpaqueIntMap)
(decl consume : ordered.OpaqueIntMap.Map Int -> Int)
(define (consume _) 7)
(decl main : [String] -> Int)
(define (main _) (consume (Alias.singleton 1 9)))
"#;
    let core = project(
        BTreeMap::from([
            ("ordered.gneiss".into(), implementation),
            ("test.gneiss".into(), client.into()),
        ]),
        false,
    )
    .unwrap()
    .core;
    verify::verify(&core).unwrap();
    assert_eq!(run(&core, "test.main"), 7);
}

#[test]
fn module_diagnostics_have_exact_reasons_and_spans() {
    reject(
        &format!("{MAP}\n(define bad OpaqueIntMap.Empty)"),
        "member is not exposed",
        "OpaqueIntMap.Empty",
    );
    reject(
        &format!("{MAP}\n(define bad (: IntMap.singleton Int -> Int -> OpaqueIntMap.Map Int))"),
        "abstract type equation is not exposed",
        "IntMap.singleton",
    );
    reject(
        &format!("{BIND}\n(decl bad : OptionBind.M)\n(define bad None)"),
        "type constructor arity mismatch",
        "OptionBind.M",
    );
    for (forms, reason, offending) in [
        ("(define-sig Ord (type T)) (define-struct Bad : (Ord :where [Missing Int]))", "unknown signature type component", "Missing"),
        ("(define-sig Ord (type T)) (define-struct Bad : ((Ord :where [T Int]) :where [T Int]))", "cannot refine manifest type component", "T"),
        ("(define-sig Bind (type (M a))) (define-struct Bad : (Bind :where [M Int]))", "type component arity mismatch", "M"),
        ("(define-sig Bind (type (M a))) (define-struct Bad : (Bind :where [(M a) (Pair a b)]))", "unbound type parameter", "b"),
        ("(define-struct A B) (define-struct B A)", "cyclic module dependency", "A"),
        ("(define-struct IntOrd) (define-sig IntOrd)", "duplicate module name", "IntOrd"),
        ("(define-struct Bad (type T = U) (type U = T))", "cyclic type equation", "T"),
        ("(define-sig Ord (type T)) (define-struct IntOrd (type T = Int)) (define-struct BadOrd : (Ord :where [T String]) IntOrd)", "manifest type equation mismatch", "IntOrd"),
        ("(define-struct Body (decl id : a -> a) (define (id x) x) (decl bad : [a]) (define bad (id [])))", "polymorphic binding requires a non-expansive value", "(define bad (id []))"),
        ("(define-struct Body (define-struct Inner (decl value : Int) (define value 7))) (define-struct Hidden : (sig (struct Inner : (sig))) Body) (define bad Hidden.Inner.value)", "member is not exposed", "Hidden.Inner.value"),
        ("(define-functor (F [K : (sig)]))", "static functors are not implemented yet", "(define-functor (F [K : (sig)]))"),
    ] {
        reject(&format!("(module test)\n{forms}"), reason, offending);
    }
    let mismatch = "(module test)\n(define-sig Ord (type T) (decl compare : T -> T -> Int))\n(define-struct IntOrd : Ord (type T = Int) (decl compare : T -> T -> Bool) (define compare int<=))";
    let error = project(sources(mismatch), false).unwrap_err();
    assert!(
        error.message.contains("signature value scheme mismatch"),
        "{error:?}"
    );
    let start = mismatch.find("(decl compare : T -> T -> Bool)").unwrap() + "(decl ".len();
    assert_eq!(error.span, Span::new(0, start, start + "compare".len()));
    assert!(
        !error.notes.is_empty(),
        "requirement must be a related span"
    );
}

#[test]
fn module_warm_cache_matches_fresh_and_non_module_identity_stays_stable() {
    let source = format!("{MAP}\n(decl main : [String] -> Int) (define (main _) 7)");
    let first = project(sources(&source), false).unwrap();
    let warm = project(sources(&source), false).unwrap();
    let fresh = project(sources(&source), true).unwrap();
    assert_eq!(first.core, warm.core);
    assert_eq!(warm.core, fresh.core);
    let legacy = "(module test) (define-type Legacy (Legacy Int)) (decl main : [String] -> Int) (define (main _) 7)";
    let before = checked(legacy);
    let after = checked(&format!(
        "{legacy}\n(define-sig Empty) (define-struct EmptyStruct)"
    ));
    let legacy_id = |program: &CoreProgram| {
        program
            .types
            .iter()
            .find(|ty| ty.name == "test.Legacy")
            .unwrap()
            .id
    };
    let seed =
        gneiss::types::infer::infer(&gneiss::resolve::resolve_sources(&sources(legacy)).unwrap())
            .unwrap();
    assert_eq!(legacy_id(&before), legacy_id(&seed));
    assert_eq!(legacy_id(&before), legacy_id(&after));
    assert_eq!(before.defs, after.defs);
}

#[test]
fn mixed_nominal_dependencies_preserve_legacy_ids_and_propagate_layout_changes() {
    let source = r#"(module test)
(define-type Outer (Outer S.T))
(define-struct S (define-type T (K Base)))
(define-type Base (Base Int))
(define (main args)
  (match (Outer (S.K (Base 7))) [(Outer (S.K (Base _))) 7]))
"#;
    let first = checked(source);
    assert_eq!(run(&first, "test.main"), 7);
    let legacy = checked("(module test) (define-type Base (Base Int))");
    let id =
        |core: &CoreProgram, name: &str| core.types.iter().find(|ty| ty.name == name).unwrap().id;
    assert_eq!(id(&first, "test.Base"), id(&legacy, "test.Base"));
    let reordered = checked(&source.replace(
        "(define-type Outer (Outer S.T))\n(define-struct S (define-type T (K Base)))\n(define-type Base (Base Int))",
        "(define-type Base (Base Int))\n(define-struct S (define-type T (K Base)))\n(define-type Outer (Outer S.T))",
    ));
    let changed = checked(
        &source
            .replace("(Base Int)", "(Base Bool)")
            .replace("(Base 7)", "(Base true)"),
    );
    assert_eq!(run(&changed, "test.main"), 7);
    for name in ["test.Base", "test.S.T", "test.Outer"] {
        assert_eq!(id(&first, name), id(&reordered, name), "{name}");
        assert_ne!(id(&first, name), id(&changed, name), "{name}");
    }
}

#[test]
fn nominal_cycle_crossing_structure_boundary_reports_closing_reference() {
    reject(
        "(module test)\n(define-type Outer (Loop Outer) (Into S.T))\n(define-struct S (define-type T (K Outer)))",
        "cyclic module dependency",
        "Outer",
    );
}

#[test]
fn sealed_schemes_preserve_type_argument_order_and_phantom_parameters() {
    let core = checked(
        r#"(module test)
(define-sig SwapSig
  (type (T a b))
  (decl make : a -> b -> T a b)
  (decl first : T a b -> a))
(define-struct Swap
  (type (T a b) = Pair b a)
  (decl make : a -> b -> T a b)
  (define (make x y) (Pair y x))
  (decl first : T a b -> a)
  (define-fn first [((Pair ignored x)) x]))
(define-struct HiddenSwap :seal SwapSig Swap)
(define-sig PhantomSig
  (type (T a))
  (decl make : Int -> T a)
  (decl read : T a -> Int))
(define-struct Phantom
  (type (T a) = Int)
  (decl make : Int -> T a)
  (define (make x) x)
  (decl read : T a -> Int)
  (define (read x) x))
(define-struct HiddenPhantom :seal PhantomSig Phantom)
(decl main : [String] -> Int)
(define (main _) (+ (HiddenSwap.first (HiddenSwap.make 7 true))
  (HiddenPhantom.read (: (HiddenPhantom.make 9) HiddenPhantom.T Bool))))
"#,
    );
    assert_eq!(run(&core, "test.main"), 16);
}

#[test]
fn sealed_primitive_option_and_function_equations_erase() {
    let core = checked(
        r#"(module test)
(define-sig CellSig (type T) (decl make : Int -> T) (decl read : T -> Int))
(define-struct Cell (type T = Int)
  (decl make : Int -> T) (define (make x) x)
  (decl read : T -> Int) (define (read x) x))
(define-struct HiddenCell :seal CellSig Cell)
(define-sig OptionSig (type (T a)) (decl make : a -> T a) (decl count : T a -> Int))
(define-struct Optional (type (T a) = Option a)
  (decl make : a -> T a) (define (make x) (Some x))
  (decl count : T a -> Int) (define-fn count [(None) 0] [((Some x)) 1]))
(define-struct HiddenOptional :seal OptionSig Optional)
(define-sig FunctionSig (type (T a)) (decl identity : T a) (decl apply : T a -> a -> a))
(define-struct Function (type (T a) = a -> a)
  (decl identity : T a) (define (identity x) x)
  (decl apply : T a -> a -> a) (define (apply f x) (f x)))
(define-struct HiddenFunction :seal FunctionSig Function)
(decl main : [String] -> Int)
(define (main _) (+ (HiddenCell.read (HiddenCell.make 7))
  (+ (HiddenOptional.count (HiddenOptional.make true))
    (HiddenFunction.apply HiddenFunction.identity 9))))
"#,
    );
    assert_eq!(run(&core, "test.main"), 17);
}

#[test]
fn sealed_type_can_appear_in_another_nominal_declaration() {
    let core = checked(&format!(
        r#"{MAP}
(define-type Wrapped (Wrapped (OpaqueIntMap.Map Int)))
(decl boxed : Wrapped)
(define boxed (Wrapped (OpaqueIntMap.singleton 1 7)))
(decl main : [String] -> Int)
(define (main _) (match boxed [(Wrapped _) 7]))
"#
    ));
    assert_eq!(run(&core, "test.main"), 7);
}

#[test]
fn aliases_and_resealing_preserve_opaque_capabilities_without_revealing_equations() {
    let core = checked(&format!(
        r#"{MAP}
(define-struct Again :seal (MapSig :where [Key Int]) OpaqueIntMap)
(define-struct Separate :seal (MapSig :where [Key Int]) IntMap)
(define-struct Short Again)
(decl value : OpaqueIntMap.Map Int)
(define value (Short.singleton 1 7))
(decl consume : Separate.Map Int -> Int)
(define (consume _) 7)
(decl main : [String] -> Int)
(define (main _) (consume value))
"#
    ));
    assert_eq!(run(&core, "test.main"), 7);
    reject(&format!("{MAP}\n(define-struct Alias OpaqueIntMap)\n(define bad (: IntMap.singleton Int -> Int -> Alias.Map Int))"),
        "abstract type equation is not exposed", "IntMap.singleton");
}

#[test]
fn sealing_values_that_already_use_an_opaque_phantom_type_preserves_quantifiers() {
    let source = r#"(module test)
(define-sig PhantomSig (type (T a)) (decl make : Int -> T a) (decl read : T a -> Int))
(define-struct Phantom (type (T a) = Int)
  (decl make : Int -> T a) (define (make x) x)
  (decl read : T a -> Int) (define (read x) x))
(define-struct Hidden :seal PhantomSig Phantom)
(define-sig ConsumerSig (decl read : Hidden.T a -> Int))
(define-struct Consumer (decl read : Hidden.T a -> Int) (define read Hidden.read))
(define-struct PublicConsumer :seal ConsumerSig Consumer)
(decl main : [String] -> Int)
(define (main _) (PublicConsumer.read (: (Hidden.make 7) Hidden.T Bool)))
"#;
    for source in [
        source.to_owned(),
        source.replace(
            "(define-struct Consumer (decl read : Hidden.T a -> Int)",
            "(define-struct Consumer",
        ),
    ] {
        let core = checked(&source);
        assert_eq!(run(&core, "test.main"), 7);
    }
}

fn initialization_trap(source: &str, expression: &str, reason: &str) {
    let core = checked(source);
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    let trap = vm.initialize().expect_err("initialization should trap");
    assert!(trap.message.contains(reason), "{trap:?}");
    let start = source.find(expression).unwrap();
    assert_eq!(trap.span, Span::new(0, start, start + expression.len()));
}

#[test]
fn type_only_structure_dependencies_initialize_prerequisites_first() {
    initialization_trap(
        r#"(module test)
(define-struct A
  (type T = B.T)
  (decl a : Int)
  (define a (panic "dependent A initialized first")))
(define-struct B
  (type T = Int)
  (decl b : Int)
  (define b (panic "prerequisite B")))
"#,
        r#"(panic "prerequisite B")"#,
        "prerequisite B",
    );
}

#[test]
fn independent_ordinary_and_structure_initializers_keep_source_order() {
    initialization_trap(
        r#"(module test)
(decl first : Int)
(define first (panic "ordinary first"))
(define-struct Later (decl later : Int) (define later (panic "structure later")))
"#,
        r#"(panic "ordinary first")"#,
        "ordinary first",
    );
    initialization_trap(
        r#"(module test)
(define-struct Earlier (decl earlier : Int) (define earlier (panic "structure first")))
(decl last : Int)
(define last (panic "ordinary later"))
"#,
        r#"(panic "structure first")"#,
        "structure first",
    );
}

#[test]
fn module_dependency_cycle_notes_identify_each_definition() {
    let source = "(module test)\n(define-struct A B)\n(define-struct B A)";
    let error = reject(source, "cyclic module dependency", "A");
    for definition in ["(define-struct A B)", "(define-struct B A)"] {
        let start = source.find(definition).unwrap();
        let location = Span::new(0, start, start + definition.len());
        assert!(
            error.notes.iter().any(|note| note.span == location),
            "missing {definition}: {error:?}"
        );
    }
}

#[test]
fn nested_views_keep_outer_type_bindings_and_forward_sibling_aliases() {
    let core = checked(
        r#"(module test)
(define-sig S (type T) (struct Inner : (sig (decl value : T))))
(define-struct A
  (type T = Int)
  (define-struct Inner (decl value : T) (define value 7)))
(define-struct B : S A)
(define-struct C :seal S A)
(define-struct Outer
  (type Parent = Int)
  (decl before : Int) (define before (+ Inner.value 1))
  (define-struct Alias Inner)
  (define-struct Inner (type T = Parent) (decl value : T) (define value 6)))
(decl main : [String] -> Int)
(define (main _) (+ B.Inner.value (+ Outer.before Outer.Alias.value)))
"#,
    );
    assert_eq!(run(&core, "test.main"), 20);
}

#[test]
fn exported_signature_retains_private_definition_site_imports() {
    let modules = BTreeMap::from([
        (
            "ord.gneiss".into(),
            include_str!("../stdlib/gneiss/ord.gneiss").into(),
        ),
        (
            "lib.gneiss".into(),
            r#"(module lib)
(import gneiss.ord as ord)
(export Ord IntOrd)
(define-sig Ord (type T) (decl compare : T -> T -> ord.Ordering))
(define-struct IntOrd (type T = Int)
  (decl compare : T -> T -> ord.Ordering)
  (define compare ord.compare-int))
"#
            .into(),
        ),
        (
            "test.gneiss".into(),
            r#"(module test)
(import lib as lib)
(define-struct Checked : lib.Ord lib.IntOrd)
(decl main : [String] -> Int)
(define (main _) (let [ordering (Checked.compare 1 2)] 7))
"#
            .into(),
        ),
    ]);
    let core = project(modules, false).unwrap().core;
    verify::verify(&core).unwrap();
    assert_eq!(run(&core, "test.main"), 7);
}

#[test]
fn public_views_hide_omitted_types_values_constructors_and_record_helpers() {
    let prefix = r#"(module test)
(define-struct Full
  (define-record Cell [value : Int])
  (define-type Secret Secret)
  (decl make : Int -> Cell) (define make Cell)
  (decl helper : Int) (define helper 7))
(define-struct Public : (sig (type Cell) (decl make : Int -> Cell)) Full)
"#;
    for (suffix, offending) in [
        ("(define bad Public.Cell)", "Public.Cell"),
        ("(define bad Public.helper)", "Public.helper"),
        ("(define bad Public.cell-value)", "Public.cell-value"),
        (
            "(decl bad : Public.Secret) (define bad Full.Secret)",
            "Public.Secret",
        ),
    ] {
        reject(
            &format!("{prefix}\n{suffix}"),
            "member is not exposed",
            offending,
        );
    }
}

#[test]
fn inferred_structure_values_match_exact_schemes_after_body_checking() {
    let core = checked(
        r#"(module test)
(define-sig S (decl x : Int) (decl id : a -> a))
(define-struct A : S (define x 7) (define (id value) value))
(decl main : [String] -> Int)
(define (main _) (A.id A.x))
"#,
    );
    assert_eq!(run(&core, "test.main"), 7);
    let source = "(module test) (define-sig S (decl id : Int -> Int)) (define-struct A : S (define (id x) x))";
    let error = reject(source, "signature value scheme mismatch", "id");
    assert!(
        !error.notes.is_empty(),
        "required scheme must have a related span"
    );
    reject("(module test) (define-sig S (decl x : Int)) (define-struct A : S (decl x : Bool) (define x 7))",
        "type mismatch", "(define x 7)");
}

#[test]
fn module_admission_checks_unused_signature_types_and_duplicate_components() {
    for declaration in [
        "(define-sig Unused (type T = Missing))",
        "(define-sig Unused (decl value : Missing))",
        "(define-sig Unused (struct Inner : (sig (decl value : Missing))))",
    ] {
        reject(
            &format!("(module test)\n{declaration}"),
            "unknown type or unbound type variable",
            "Missing",
        );
    }
    reject(
        "(module test) (define-sig Unused (type T) (type T))",
        "duplicate signature component",
        "T",
    );
}

#[test]
fn module_admission_rejects_local_type_and_constructor_collisions_with_imported_structures() {
    for declaration in ["(define-type M C)", "(define-type T M)"] {
        let source = format!("(module test)\n(import zlib [M])\n{declaration}\n");
        let modules = BTreeMap::from([
            ("test.gneiss".into(), source.clone()),
            (
                "zlib.gneiss".into(),
                "(module zlib) (export M) (define-struct M)".into(),
            ),
        ]);
        let error = project(modules, false).expect_err("imported module name was shadowed");
        assert!(error.message.contains("duplicate module name"), "{error:?}");
        let start = source.rfind('M').unwrap();
        assert_eq!(error.span, Span::new(0, start, start + 1));
    }
}

#[test]
fn cross_file_module_cycles_report_closing_import_token_and_both_origins() {
    let first = "(module a)\n(import b as b)\n(define-struct A)";
    let second = "(module b)\n; λ keeps offsets byte-based\n(import a as a)";
    let error = project(
        BTreeMap::from([
            ("a.gneiss".into(), first.into()),
            ("b.gneiss".into(), second.into()),
        ]),
        false,
    )
    .expect_err("cyclic module imports must not publish Core");
    assert!(
        error.message.contains("cyclic module dependency"),
        "{error:?}"
    );
    let start = second.find("a as a").unwrap();
    assert_eq!(error.span, Span::new(1, start, start + 1));
    for (file, source, header) in [(0, first, "(module a)"), (1, second, "(module b)")] {
        let start = source.find(header).unwrap();
        let expected = Span::new(file, start, start + header.len());
        assert!(
            error.notes.iter().any(|note| note.span == expected),
            "missing {header}: {error:?}"
        );
    }
}

#[test]
fn exported_signature_retains_a_private_opaque_type_capability() {
    let modules = BTreeMap::from([
        (
            "lib.gneiss".into(),
            r#"(module lib)
(export S get)
(define-sig Hide (type T) (decl value : T))
(define-struct Representation (type T = Int) (decl value : T) (define value 7))
(define-struct Hidden :seal Hide Representation)
(define-sig S (decl get : Unit -> Hidden.T))
(decl get : Unit -> Hidden.T)
(define (get _) Hidden.value)
"#
            .into(),
        ),
        (
            "test.gneiss".into(),
            r#"(module test)
(import lib as lib)
(define-struct A : lib.S (define get lib.get))
(decl main : [String] -> Int)
(define (main _) (let [value (A.get ())] 7))
"#
            .into(),
        ),
    ]);
    let core = project(modules, false).unwrap().core;
    verify::verify(&core).unwrap();
    assert_eq!(run(&core, "test.main"), 7);
}

#[test]
fn primitive_type_reservations_do_not_reserve_the_structure_namespace() {
    for (form, name) in [
        ("(define-struct S (type Int = String))", "Int"),
        ("(define-sig S (type (Vec a)))", "Vec"),
        ("(define-struct S (define-type Int I))", "Int"),
    ] {
        reject(
            &format!("(module test)\n{form}"),
            "cannot redefine built-in type",
            name,
        );
    }
    let core = checked(
        r#"(module test)
(define-struct IntMap
  (decl identity : IntMap Int -> IntMap Int)
  (define (identity value) value))
(decl main : [String] -> Int)
(define (main _) 7)
"#,
    );
    assert_eq!(run(&core, "test.main"), 7);
}
