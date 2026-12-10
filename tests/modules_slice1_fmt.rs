use gneiss::{
    core::{ir::DefId, verify},
    resolve,
    types::infer,
    vm::{bytecode::Program, compile, vm::Vm},
};
use std::{
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-module-fmt-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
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
        let path = temp.0.join("test.gneiss");
        fs::write(
            &path,
            r#"(module test)
(import gneiss.fmt as fmt)
(define (main args)
  (match (fmt.format-source 37 (vec-get 0 args))
    [(Ok text) (io-print text) 0]
    [(Err _) 1]))"#,
        )
        .unwrap();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let resolved =
            resolve::load_with_roots(&path, &[root.join("tools"), root.join("stdlib")]).unwrap();
        let core = infer::infer(&resolved).unwrap();
        verify::verify(&core).unwrap();
        compile::compile(&core).unwrap()
    })
}
fn format(source: &str) -> String {
    let mut vm = Vm::new(harness().clone());
    assert_eq!(
        vm.run(&DefId("test.main".into()), &[source.into()])
            .unwrap(),
        0,
        "{source}"
    );
    assert!(vm.max_frames <= 64, "{} frames", vm.max_frames);
    vm.stdout
}
fn golden(source: &str, expected: &str) {
    let actual = format(source);
    assert_eq!(actual, expected);
    assert_eq!(format(&actual), actual);
}
#[test]
fn module_bodies_aliases_and_empty_forms() {
    golden(
        "(define-sig Ord (type T) (decl compare : T -> T -> Int))",
        "(define-sig Ord\n  (type T)\n  (decl compare : T -> T -> Int))\n",
    );
    golden(
        "(define-struct Outer (define-struct Inner (type T = Int)))",
        "(define-struct Outer\n  (define-struct Inner\n    (type T = Int)))\n",
    );
    golden(
        "(define-functor (MakeMap [K : Ord]) :seal MapSig (type Key = K.T))",
        "(define-functor (MakeMap [K : Ord]) :seal MapSig\n  (type Key = K.T))\n",
    );
    for source in [
        "(define-sig Empty)",
        "(sig)",
        "(define-struct Empty)",
        "(define-functor (Empty [K : Ord]))",
        "(define-struct View :seal S Target)",
        "(define-struct Map (MakeMap IntOrd))",
        "(type (M a) = Option a)",
        "(struct Inner : (Ord :where [T Int]))",
    ] {
        golden(source, &format!("{source}\n"));
    }
}
#[test]
fn module_long_headers_sharing_and_manifest_tails() {
    let sig = "VeryLongSignatureName".repeat(3);
    golden(
        &format!("(define-struct View :seal {sig} Target)"),
        &format!("(define-struct View\n  :seal {sig}\n  Target)\n"),
    );
    let sig = "VeryLongSignatureName".repeat(4);
    golden(
        &format!("(struct Inner : {sig})"),
        &format!("(struct Inner\n  :\n    {sig})\n"),
    );
    let component = "LongComponentName".repeat(4);
    golden(
        &format!("(Ord :where [{component} Int Other String])"),
        &format!("(Ord\n  :where\n  [{component} Int\n   Other String])\n"),
    );
    let rhs = "VeryLongTypeName".repeat(5);
    golden(
        &format!("(type T = {rhs})"),
        &format!("(type T\n  =\n    {rhs})\n"),
    );
    let param = "LongParameterSignature".repeat(2);
    golden(&format!("(define-functor (Make [A : {param}] [B : {param}]))"), &format!("(define-functor (Make\n                  [A : {param}]\n                  [B : {param}]))\n"));
}
#[test]
fn module_comments_crlf_and_deep_nesting_are_stable() {
    golden("(define-struct ; head\r\n View ; name\r\n :seal ; annotation\r\n S ; signature\r\n Target)\r\n", "(define-struct ; head\n  View ; name\n  :seal ; annotation\n    S ; signature\n  Target)\n");
    let source = format!(
        "{}(type T = Int){}",
        "(define-struct Nested ".repeat(150),
        ")".repeat(150)
    );
    let formatted = format(&source);
    assert_eq!(format(&formatted), formatted);
}
#[test]
fn complete_contract_fixture_is_canonical_and_idempotent() {
    golden(
        include_str!("fixtures/modules/slice1.gneiss"),
        include_str!("fixtures/modules/slice1.formatted.gneiss"),
    );
}
#[test]
fn complete_type_tails_parameter_brackets_and_sharing_rhs_wrap() {
    let name = "LongTypeName".repeat(3);
    golden(
        &format!("(type T = Pair {name} {name})"),
        &format!("(type T\n  =\n    Pair {name}\n    {name})\n"),
    );
    let sig = "LongSignatureName".repeat(4);
    golden(
        &format!("(define-functor (Make [A : {sig}]))"),
        &format!("(define-functor (Make\n                  [A :\n                    {sig}]))\n"),
    );
    let component = "LongComponentName".repeat(3);
    let ty = "LongTypeName".repeat(3);
    golden(
        &format!("(S :where [{component} {ty} Other Int])"),
        &format!("(S\n  :where\n  [{component}\n     {ty}\n   Other Int])\n"),
    );
    let arg = "LongArgumentName".repeat(3);
    golden(
        &format!("(define-struct Map (MakeMap {arg} {arg}))"),
        &format!("(define-struct Map\n  (MakeMap\n    {arg}\n    {arg}))\n"),
    );
    golden(
        "(define-struct X : (sig (type T)))",
        "(define-struct X\n  :\n    (sig\n      (type T)))\n",
    );
}
#[test]
fn internal_layout_contexts_do_not_capture_ordinary_function_heads() {
    let argument = "x".repeat(60);
    golden(
        &format!("(module-sharing {argument} {argument})"),
        &format!("(module-sharing\n  {argument}\n  {argument})\n"),
    );
    let argument = "x".repeat(70);
    golden(
        &format!("(module-parameters [value : {argument}])"),
        &format!("(module-parameters\n  [value\n    :\n    {argument}])\n"),
    );
    let target = "LongStructureName".repeat(4);
    golden(
        &format!("(define-struct Alias {target})"),
        &format!("(define-struct Alias\n  {target})\n"),
    );
}
