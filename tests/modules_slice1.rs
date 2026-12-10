//! Static module syntax through the real self-hosted parser, without elaboration.
use gneiss::{
    core::{
        ir::{CtorId, DefId},
        verify,
    },
    resolve,
    types::infer,
    vm::{
        bytecode::Program,
        compile,
        heap::{Object, Value},
        vm::Vm,
    },
};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::Instant,
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-modules-parser-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[derive(Debug, PartialEq)]
enum Node {
    C(String, Vec<Node>),
    V(Vec<Node>),
    S(String),
    I(i64),
    B(bool),
    U,
    Ch(char),
}
impl Node {
    fn fields(&self, name: &str) -> &[Node] {
        match self {
            Self::C(n, xs) if n == name => xs,
            _ => panic!("expected {name}: {self:?}"),
        }
    }
    fn vector(&self) -> &[Node] {
        match self {
            Self::V(xs) => xs,
            _ => panic!("expected vector: {self:?}"),
        }
    }
    fn contains(&self, wanted: &Node) -> bool {
        self == wanted
            || match self {
                Self::C(_, xs) | Self::V(xs) => xs.iter().any(|x| x.contains(wanted)),
                _ => false,
            }
    }
}
struct Harness {
    program: Program,
    ctors: BTreeMap<CtorId, String>,
}
fn harness() -> &'static Harness {
    static H: OnceLock<Harness> = OnceLock::new();
    H.get_or_init(|| {
        let start = Instant::now();
        let temp = Temp::new();
        let path = temp.0.join("test.gneiss");
        fs::write(
            &path,
            r#"(module test)
(import gneiss.compiler.parser as p)
(import gneiss.compiler.resolve as r)
(import gneiss.compiler.expand as e)
(import gneiss.compiler.syntax as s)
(import gneiss.reader as reader)
(import gneiss.vec as vec)
(define (parse source) (p.parse 37 source))
(define (resolve source) (let [(Pair _ result) (r.resolve-source source)] (match result [(Ok _) (Ok ())] [(Err error) (Err error)])))
(define (expanded source)
  (match (reader.read 37 source)
    [(Err error) (panic "reader")]
    [(Ok forms)
      (match (e.expand-forms e.empty-env e.initial-state (vec.map s.from-sexp forms))
        [(Err error) (panic "expansion")]
        [(Ok (Pair _ expanded)) (p.parse-forms 37 (vec.map s.to-sexp expanded))])]))
"#,
        )
        .unwrap();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let resolved = resolve::load_with_roots(
            &path,
            &[
                root.join("compiler"),
                root.join("tools"),
                root.join("stdlib"),
            ],
        )
        .unwrap();
        let core = infer::infer(&resolved).unwrap();
        verify::verify(&core).unwrap();
        let ctors = core
            .types
            .iter()
            .flat_map(|t| &t.ctors)
            .map(|c| (c.id, c.name.rsplit('.').next().unwrap().to_owned()))
            .collect();
        eprintln!(
            "module parser shared seed compilation: {:?}",
            start.elapsed()
        );
        Harness {
            program: compile::compile(&core).unwrap(),
            ctors,
        }
    })
}
fn node(h: &Harness, vm: &Vm, value: Value) -> Node {
    match value {
        Value::Int(n) => Node::I(n),
        Value::Bool(b) => Node::B(b),
        Value::Unit => Node::U,
        Value::Char(c) => Node::Ch(c),
        Value::Heap(id) => match vm.heap.get(id) {
            Object::String(s) => Node::S(s.clone()),
            Object::Vector(xs) => Node::V(xs.iter().map(|x| node(h, vm, *x)).collect()),
            Object::Adt(id, xs) => Node::C(
                h.ctors[id].clone(),
                xs.iter().map(|x| node(h, vm, *x)).collect(),
            ),
            x => panic!("unexpected object {x:?}"),
        },
        x => panic!("unexpected value {x:?}"),
    }
}
fn run(function: &str, source: &str) -> Node {
    let h = harness();
    let mut vm = Vm::new(h.program.clone());
    vm.initialize().unwrap();
    let f = vm.global(&DefId(format!("test.{function}"))).unwrap();
    let input = vm.string(source);
    let start = Instant::now();
    let value = vm.call(f, input).unwrap();
    eprintln!(
        "module {function}: {:?}, {} frames",
        start.elapsed(),
        vm.max_frames
    );
    assert!(vm.max_frames < 128, "{} frames", vm.max_frames);
    node(h, &vm, value)
}
fn span(source: &str, offending: &str) -> Node {
    let start = source.rfind(offending).unwrap();
    Node::C(
        "Span".into(),
        vec![
            Node::I(37),
            Node::I(start as i64),
            Node::I((start + offending.len()) as i64),
        ],
    )
}
fn reject(source: &str, reason: &str, offending: &str) {
    let result = run("parse", source);
    let diagnostic = result.fields("Err")[0].fields("Diagnostic");
    assert_eq!(diagnostic[0], span(source, offending));
    match &diagnostic[1] {
        Node::S(message) => assert!(message.contains(reason), "{message:?} lacks {reason:?}"),
        x => panic!("{x:?}"),
    }
}
#[test]
fn complete_contract_fixture_has_typed_module_ast_and_exact_spans() {
    let source = include_str!("fixtures/modules/slice1.gneiss");
    let result = run("parse", source);
    let module = result.fields("Ok")[0].fields("Module");
    let declarations = module[6].vector();
    assert_eq!(declarations.len(), 16);
    assert_eq!(declarations[0].fields("TopSig")[0], Node::S("Ord".into()));
    assert_eq!(
        declarations[6].fields("TopFunctor")[0],
        Node::S("MakeMap".into())
    );
    for text in [
        "(type T)",
        "(type (Map v))",
        "(type Key = K.T)",
        "[K : Ord]",
        "(MakeMap IntOrd)",
        "(struct Inner : Ord)",
        "(define-struct Inner IntOrd)",
    ] {
        assert!(
            result.contains(&span(source, text)),
            "missing exact span for {text}"
        );
    }
    assert_eq!(
        run("expanded", source),
        result,
        "module headers/bodies must survive Slice 1 expansion intact"
    );
}
#[test]
fn module_parse_errors_report_reasons_and_exact_offending_spans() {
    for (form, reason, offending) in [
        (
            "(define-sig S (type T Int))",
            "expected = in manifest type equation",
            "Int",
        ),
        (
            "(define-struct Hidden :> MapSig IntMap)",
            "invalid keyword",
            ":>",
        ),
        (
            "(define-functor (Empty))",
            "functor requires at least one parameter",
            "(Empty)",
        ),
        (
            "(define-struct M (MakeMap (MakeMap IntOrd)))",
            "expected module path argument",
            "(MakeMap IntOrd)",
        ),
        (
            "(define-struct M (define-sig Local))",
            "signature definitions are file-top-level only",
            "(define-sig Local)",
        ),
        (
            "(define-struct M (define-functor (F [K : S])))",
            "functor definitions are file-top-level only",
            "(define-functor (F [K : S]))",
        ),
        (
            "(define-struct M : (Ord :where [T]))",
            "missing sharing equation right-hand side",
            "T",
        ),
        (
            "(define-struct M (define))",
            "incomplete definition",
            "(define)",
        ),
        (
            "(define-functor (F [K : S]) (define-fn))",
            "incomplete definition",
            "(define-fn)",
        ),
        (
            "(define-sig S (type (M a a)))",
            "duplicate type parameter",
            "a",
        ),
        (
            "(define-sig S (type t))",
            "expected UpperCase type component name",
            "t",
        ),
        (
            "(define-struct M A (define x 1))",
            "cannot mix module expression and structure body",
            "(define x 1)",
        ),
        (
            "(define-struct M (define x 1) A)",
            "unexpected delimiter or atom",
            "A",
        ),
        (
            "(define-struct M : (Ord :where []))",
            "sharing vector must not be empty",
            "[]",
        ),
        (
            "(define-struct M (struct A : S))",
            "expected structure item",
            "(struct A : S)",
        ),
        (
            "(define-functor (F [A : S] [A : S]))",
            "duplicate functor parameter",
            "A",
        ),
        (
            "(define-struct lower)",
            "name must start with an uppercase letter",
            "lower",
        ),
        (
            "(define-struct M Outer.inner.Map)",
            "expected module path argument",
            "Outer.inner.Map",
        ),
        (
            "(define-struct M /foo.Ord)",
            "expected module path argument",
            "/foo.Ord",
        ),
        (
            "(define-struct M : Outer.Inner.S)",
            "expected signature path",
            "Outer.Inner.S",
        ),
        (
            "(define-struct M (type T))",
            "structure type aliases require a manifest equation",
            "(type T)",
        ),
        (
            "(decl x : Outer.inner.T) (define x 0)",
            "invalid qualified path",
            "Outer.inner.T",
        ),
        (
            "(define x Outer.inner.value)",
            "invalid qualified path",
            "Outer.inner.value",
        ),
    ] {
        reject(&format!("(module test)\n{form}"), reason, offending);
    }
    reject("(module app.Ordered)", "invalid module path", "app.Ordered");
}
#[test]
fn module_forms_reach_explicit_resolution_boundary() {
    for form in ["(define-sig S)", "(define-struct M)"] {
        run("resolve", &format!("(module test)\n{form}")).fields("Ok");
    }
    {
        let form = "(define-functor (F [K : S]))";
        let source = format!("(module test)\n{form}");
        let result = run("resolve", &source);
        let diagnostic = result.fields("Err")[0].fields("Diagnostic");
        let mut expected = span(&source, form);
        if let Node::C(_, fields) = &mut expected {
            fields[0] = Node::I(0);
        }
        assert_eq!(diagnostic[0], expected);
        assert_eq!(
            diagnostic[1],
            Node::S("static functors are not implemented yet".into())
        );
    }
}
#[test]
fn nested_signatures_sharing_and_many_parameters_parse_with_bounded_frames() {
    let source = "(module test) (define-functor (PairOrd [A : Ord] [B : (sig (type T))]) : (Ord :where [T A.T]) (define-struct Inner :seal (sig (type (M a) = Option a))))";
    run("parse", source).fields("Ok");
    let deep = format!(
        "(module test) (define-sig S (struct Inner : {}Ord{}))",
        "(sig (struct Inner : ".repeat(300),
        "))".repeat(300)
    );
    run("parse", &deep).fields("Ok");
}
