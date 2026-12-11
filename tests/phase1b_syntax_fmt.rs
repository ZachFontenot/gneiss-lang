//! Phase 1b Slice 1A: `:derive`/`(derive ...)`/`do`/`:with` surface syntax and
//! canonical formatting through the real self-hosted parser and formatter.
use gneiss::{
    core::{ir::CtorId, verify},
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
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-phase1b-syntax-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, source: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, source).unwrap();
        path
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, PartialEq, Clone)]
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
    fn string(&self) -> &str {
        match self {
            Self::S(text) => text,
            _ => panic!("expected string: {self:?}"),
        }
    }
    fn ctor(&self) -> &str {
        match self {
            Self::C(name, _) => name,
            _ => panic!("expected constructor: {self:?}"),
        }
    }
}
fn contains_var(node: &Node, name: &str) -> bool {
    match node {
        Node::C(ctor, values) => {
            (ctor == "ExprVar" && values[0].string() == name)
                || values.iter().any(|value| contains_var(value, name))
        }
        Node::V(values) => values.iter().any(|value| contains_var(value, name)),
        _ => false,
    }
}
fn contains_ctor(node: &Node, name: &str) -> bool {
    match node {
        Node::C(ctor, values) => {
            ctor == name || values.iter().any(|value| contains_ctor(value, name))
        }
        Node::V(values) => values.iter().any(|value| contains_ctor(value, name)),
        _ => false,
    }
}
struct Harness {
    program: Program,
    ctors: BTreeMap<CtorId, String>,
}
fn harness() -> &'static Harness {
    static H: OnceLock<Harness> = OnceLock::new();
    H.get_or_init(|| {
        let temp = Temp::new();
        let path = temp.0.join("test.gneiss");
        fs::write(
            &path,
            r#"(module test)
(import gneiss.compiler.parser as p)
(import gneiss.compiler.expand as e)
(import gneiss.compiler.syntax as s)
(import gneiss.reader as reader)
(import gneiss.vec as vec)
(import gneiss.span as span)
(import gneiss.fmt as fmt)
(define (parse source) (p.parse 37 source))
(define (parse-expr source) (p.parse-expr 37 source))
(define (format-text source) (fmt.format-source 37 source))
(define (expanded source)
  (match (reader.read 37 source)
    [(Err error) (Err error)]
    [(Ok forms)
      (match (e.expand-forms e.prelude-macros e.initial-state (vec.map s.from-sexp forms))
        [(Err _) (Err (span.Diagnostic (span.Span 37 0 0) "macro expansion failed"))]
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
    let f = vm
        .global(&gneiss::core::ir::DefId(format!("test.{function}")))
        .unwrap();
    let input = vm.string(source);
    let value = vm.call(f, input).unwrap();
    assert!(vm.max_frames <= 128, "{} frames", vm.max_frames);
    node(h, &vm, value)
}
fn parse_module(source: &str) -> Node {
    run("parse", source)
}
fn parse_expr(source: &str) -> Node {
    run("parse-expr", source)
}
fn format(source: &str) -> String {
    let result = run("format-text", source);
    match &result.fields("Ok")[0] {
        Node::S(text) => text.clone(),
        x => panic!("{x:?}"),
    }
}
fn span(start: usize, end: usize) -> Node {
    Node::C(
        "Span".into(),
        vec![Node::I(37), Node::I(start as i64), Node::I(end as i64)],
    )
}
fn span_text(source: &str, text: &str) -> Node {
    let start = source.rfind(text).unwrap();
    span(start, start + text.len())
}
fn span_after(source: &str, hint: &str, text: &str) -> Node {
    let base = source.find(hint).unwrap();
    let start = base + source[base..].find(text).unwrap();
    span(start, start + text.len())
}
fn span_form(source: &str, start: usize) -> Node {
    let end = source[start..].find(')').unwrap() + start + 1;
    span(start, end)
}
fn message(diagnostic: &Node) -> &str {
    match &diagnostic.fields("Diagnostic")[1] {
        Node::S(text) => text,
        x => panic!("{x:?}"),
    }
}
fn reject(function: &str, source: &str, reason: &str, expected: Node) {
    let result = run(function, source);
    let diagnostic = result.fields("Err")[0].fields("Diagnostic");
    assert_eq!(diagnostic[0], expected, "{source}");
    assert!(
        message(&result.fields("Err")[0]).contains(reason),
        "{source}: {:?} lacks {reason:?}",
        message(&result.fields("Err")[0])
    );
}
fn module_parts(source: &str) -> (Vec<Node>, Vec<Node>) {
    let result = parse_module(source);
    let module = result.fields("Ok")[0].fields("Module");
    (module[3].vector().to_vec(), module[6].vector().to_vec())
}
fn derive_spec(declaration: &Node) -> Vec<Node> {
    let structure = declaration.fields("TopStruct")[0].fields("StructDef");
    structure[2].fields("StructDerive")[0]
        .fields("DeriveSpec")
        .to_vec()
}

#[test]
fn monomorphic_derive_desugars_to_structures_with_exact_spans() {
    let source = "(module test)\n(define-record Coord :derive [Eq Ord Show] [x : Int] [y : Int])";
    let (types, declarations) = module_parts(source);
    assert_eq!(types.len(), 1);
    assert_eq!(types[0].fields("TypeDecl")[0], Node::S("Coord".into()));
    assert_eq!(declarations.len(), 3);
    let names = ["CoordEq", "CoordOrd", "CoordShow"];
    let derivers = ["Eq", "Ord", "Show"];
    let header_start = source.find(":derive").unwrap();
    let header_end = source.find(']').unwrap() + 1;
    for (index, declaration) in declarations.iter().enumerate() {
        assert_eq!(declaration.ctor(), "TopStruct");
        let structure = declaration.fields("TopStruct")[0].fields("StructDef");
        assert_eq!(structure[0], Node::S(names[index].into()));
        assert_eq!(structure[1], Node::C("None".into(), vec![]));
        let spec = derive_spec(declaration);
        assert_eq!(spec[0], Node::S(derivers[index].into()));
        assert_eq!(spec[1], Node::S("Coord".into()));
        assert_eq!(spec[2], span_text(source, derivers[index]));
        assert_eq!(spec[3], span_text(source, "Coord"));
        assert_eq!(spec[4], span(header_start, header_end));
        assert_eq!(structure[3], span(header_start, header_end));
    }
}

#[test]
fn parameterized_derive_desugars_to_functors_with_exact_spans() {
    let source = "(module test)\n(define-type (Tree a) :derive [Eq Ord Show] Leaf (Branch a (Tree a) (Tree a)))";
    let (types, declarations) = module_parts(source);
    assert_eq!(types.len(), 1);
    assert_eq!(
        types[0].fields("TypeDecl")[1].vector(),
        [Node::S("a".into())]
    );
    assert_eq!(declarations.len(), 3);
    let names = ["TreeEq", "TreeOrd", "TreeShow"];
    let derivers = ["Eq", "Ord", "Show"];
    let header_start = source.find(":derive").unwrap();
    let header_end = source.find(']').unwrap() + 1;
    let target = span(
        source.find("Tree").unwrap(),
        source.find("Tree").unwrap() + 4,
    );
    for (index, declaration) in declarations.iter().enumerate() {
        assert_eq!(declaration.ctor(), "TopFunctorDerive");
        let fields = declaration.fields("TopFunctorDerive");
        assert_eq!(fields[0], Node::S(names[index].into()));
        assert_eq!(fields[1], Node::C("None".into(), vec![]));
        let spec = fields[2].fields("DeriveSpec");
        assert_eq!(spec[0], Node::S(derivers[index].into()));
        assert_eq!(spec[1], Node::S("Tree".into()));
        assert_eq!(spec[2], span_text(source, derivers[index]));
        assert_eq!(spec[3], target);
        assert_eq!(spec[4], span(header_start, header_end));
        assert_eq!(fields[3], span(header_start, header_end));
    }
}

#[test]
fn standalone_derive_structures_and_functors_keep_source_spans() {
    let source = "(module test)\n(define-struct SpanShow (derive Show span.Span))";
    let (_, declarations) = module_parts(source);
    assert_eq!(declarations.len(), 1);
    let structure = declarations[0].fields("TopStruct")[0].fields("StructDef");
    assert_eq!(structure[0], Node::S("SpanShow".into()));
    let spec = structure[2].fields("StructDerive")[0].fields("DeriveSpec");
    let derive_start = source.find("(derive").unwrap();
    assert_eq!(spec[0], Node::S("Show".into()));
    assert_eq!(spec[1], Node::S("span.Span".into()));
    assert_eq!(spec[2], span_after(source, "(derive ", "Show"));
    assert_eq!(spec[3], span_text(source, "span.Span"));
    assert_eq!(spec[4], span_form(source, derive_start));

    let source = "(module test)\n(define-struct SpanShow :seal ShowSig (derive Show span.Span))";
    let (_, declarations) = module_parts(source);
    let structure = declarations[0].fields("TopStruct")[0].fields("StructDef");
    let ascription = structure[1].fields("Some")[0].fields("Ascription");
    assert_eq!(ascription[0], Node::B(true));
    assert_eq!(
        ascription[1].fields("SigExpr")[0].fields("SigPath")[0],
        Node::S("ShowSig".into())
    );
    assert_eq!(
        structure[2].fields("StructDerive")[0].fields("DeriveSpec")[1],
        Node::S("span.Span".into())
    );

    for (source, sealed) in [
        (
            "(module test)\n(define-functor TreeOrd (derive Ord Tree))",
            false,
        ),
        (
            "(module test)\n(define-functor TreeOrd : Ord (derive Ord Tree))",
            false,
        ),
        (
            "(module test)\n(define-functor TreeOrd :seal Ord (derive Ord Tree))",
            true,
        ),
    ] {
        let (_, declarations) = module_parts(source);
        assert_eq!(declarations.len(), 1, "{source}");
        let fields = declarations[0].fields("TopFunctorDerive");
        assert_eq!(fields[0], Node::S("TreeOrd".into()));
        match &fields[1] {
            Node::C(name, values) if name == "None" => {
                assert!(values.is_empty());
                assert!(!sealed, "{source}");
            }
            Node::C(name, values) if name == "Some" => {
                let ascription = values[0].fields("Ascription");
                assert_eq!(ascription[0], Node::B(sealed));
                assert_eq!(
                    ascription[1].fields("SigExpr")[0].fields("SigPath")[0],
                    Node::S("Ord".into())
                );
            }
            x => panic!("{x:?}"),
        }
        let spec = fields[2].fields("DeriveSpec");
        assert_eq!(spec[0], Node::S("Ord".into()));
        assert_eq!(spec[1], Node::S("Tree".into()));
        assert_eq!(spec[3], span_after(source, "(derive Ord ", "Tree"));
        assert_eq!(spec[4], span_form(source, source.find("(derive").unwrap()));
    }
}

#[test]
fn do_parses_bindings_patterns_wildcards_and_with_module() {
    let source = "(do [x (Some 1) (Pair a b) (Pair 1 2)] (+ x a b))";
    let expression = parse_expr(source);
    let kind = expression.fields("Ok")[0].fields("Expr")[0].fields("ExprDo");
    assert_eq!(kind[0], Node::C("None".into(), vec![]));
    let bindings = kind[1].vector();
    assert_eq!(bindings.len(), 2);
    let first = bindings[0].fields("Pair");
    let first_pattern = first[0].fields("Pattern")[0].fields("PatBind");
    assert_eq!(first_pattern[0], Node::S("x".into()));
    let second = bindings[1].fields("Pair")[0].fields("Pattern")[0].fields("PatCtor");
    assert_eq!(second[0], Node::S("Pair".into()));
    assert_eq!(second[1].vector().len(), 2);
    assert_eq!(
        second[1].vector()[0].fields("Pattern")[0].fields("PatBind")[0],
        Node::S("a".into())
    );
    let body = kind[2].fields("Body");
    assert_eq!(body[1].vector().len(), 1);

    let source = "(do :with parse [x e1] body)";
    let kind = parse_expr(source).fields("Ok")[0].fields("Expr")[0]
        .fields("ExprDo")
        .to_vec();
    let module = kind[0].fields("Some")[0].fields("ModulePath");
    assert_eq!(module[0], Node::S("parse".into()));
    assert_eq!(module[1], span_after(source, ":with ", "parse"));
    assert_eq!(kind[1].vector().len(), 1);

    let kind = parse_expr("(do [] 1)").fields("Ok")[0].fields("Expr")[0]
        .fields("ExprDo")
        .to_vec();
    assert_eq!(kind[0], Node::C("None".into(), vec![]));
    assert_eq!(kind[1].vector().len(), 0);
    assert_eq!(kind[2].fields("Body")[1].vector().len(), 1);

    let wildcard = parse_expr("(do [_ (Some 1)] 2)").fields("Ok")[0].fields("Expr")[0]
        .fields("ExprDo")
        .to_vec();
    assert_eq!(
        wildcard[1].vector()[0].fields("Pair")[0].fields("Pattern")[0],
        Node::C("PatWild".into(), vec![])
    );
}

#[test]
fn explicit_with_elaborator_calls_parse_without_reserving_member_names() {
    let source = "(show :with CoordShow c)";
    let kind = parse_expr(source).fields("Ok")[0].fields("Expr")[0]
        .fields("ExprElabWith")
        .to_vec();
    assert_eq!(kind[0], Node::S("show".into()));
    let module = kind[1].fields("ModulePath");
    assert_eq!(module[0], Node::S("CoordShow".into()));
    assert_eq!(module[1], span_after(source, ":with ", "CoordShow"));
    assert_eq!(kind[2].vector().len(), 1);

    let source = "(sort :with RevIntOrd xs)";
    let kind = parse_expr(source).fields("Ok")[0].fields("Expr")[0]
        .fields("ExprElabWith")
        .to_vec();
    assert_eq!(kind[0], Node::S("sort".into()));
    assert_eq!(kind[1].fields("ModulePath")[0], Node::S("RevIntOrd".into()));

    let kind = parse_expr("(eq? a b)").fields("Ok")[0].fields("Expr")[0].clone();
    assert_eq!(kind.ctor(), "ExprApp");
    let kind = parse_expr("(compare a b)").fields("Ok")[0].fields("Expr")[0].clone();
    assert_eq!(kind.ctor(), "ExprApp");
}

fn checked(source: &str) {
    let temp = Temp::new();
    let path = temp.write("test.gneiss", source);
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
}

#[test]
fn ordinary_eq_and_compare_definitions_still_compile() {
    checked(
        "(module test)
(define (eq? a b) (int= a b))
(define (compare x y) (if (int< x y) 0 1))
(define (use a b) (if (eq? a b) (compare a b) 0))",
    );
}

#[test]
fn derive_and_do_parse_errors_report_exact_spans() {
    let source = "(module test)\n(define-record Coord :derive [Ord Ord] [x : Int])";
    reject(
        "parse",
        source,
        "duplicate derived name",
        span_text(source, "Ord"),
    );
    let source = "(do [x] true)";
    reject(
        "parse-expr",
        source,
        "unmatched do binding",
        span_text(source, "x"),
    );
    let source = "(module test)\n(define-record Coord :derive [] [x : Int])";
    reject(
        "parse",
        source,
        "derive vector must not be empty",
        span_text(source, "[]"),
    );
    let source = "(module test)\n(define-record Coord :derive [ord] [x : Int])";
    reject(
        "parse",
        source,
        "name must start with an uppercase letter",
        span_after(source, ":derive [", "ord"),
    );
    let source = "(do :with Bad.inner [x 1] x)";
    reject(
        "parse-expr",
        source,
        "invalid structure path",
        span_text(source, "Bad.inner"),
    );
    let source = "(do [x 1])";
    reject(
        "parse-expr",
        source,
        "do requires a body",
        span(0, source.len()),
    );
    let source = "(module test)\n(define-struct Bad (derive Ord))";
    reject(
        "parse",
        source,
        "expected (derive Deriver TypePath)",
        span_form(source, source.find("(derive").unwrap()),
    );
    let source = "(module test)\n(define-struct Bad (derive Ord Tree Extra))";
    reject(
        "parse",
        source,
        "expected (derive Deriver TypePath)",
        span_text(source, "Extra"),
    );
    let source = "(show :with)";
    reject(
        "parse-expr",
        source,
        "expected module path after :with",
        span_text(source, ":with"),
    );
    let source = "(sort :with RevIntOrd)";
    reject(
        "parse-expr",
        source,
        "elaborator requires an argument after :with",
        span(0, source.len()),
    );
    let source = "(module test)\n(define-record Coord :derive)";
    reject(
        "parse",
        source,
        "derive requires a vector",
        span_text(source, ":derive"),
    );
}

fn golden(source: &str, expected: &str) {
    let actual = format(source);
    assert_eq!(actual, expected, "{source}");
    assert_eq!(format(&actual), actual, "{source} is not idempotent");
}

#[test]
fn macros_expand_inside_do_bindings_bodies_and_with_arguments() {
    let source = "(module test)
(define (f e) (do [x (when e 1)] (when x 2)))
(define (g e) (show :with CoordShow (when e 1)))";
    let result = run("expanded", source);
    assert!(
        !contains_var(&result, "when"),
        "macro call survived expansion: {result:?}"
    );
    assert!(contains_ctor(&result, "ExprDo"));
    assert!(contains_ctor(&result, "ExprElabWith"));
    let defs = result.fields("Ok")[0].fields("Module")[4].vector();
    assert_eq!(defs.len(), 2);
}

#[test]
fn formatter_lays_out_derive_headers_and_standalone_forms() {
    golden(
        "(define-record Coord :derive [Eq Ord Show] [x : Int] [y : Int])",
        "(define-record Coord :derive [Eq Ord Show]\n  [x : Int]\n  [y : Int])\n",
    );
    golden(
        "(define-type (Tree a) :derive [Eq Ord Show] Leaf (Branch a (Tree a) (Tree a)))",
        "(define-type (Tree a) :derive [Eq Ord Show]\n  Leaf\n  (Branch a (Tree a) (Tree a)))\n",
    );
    golden(
        "(define-struct SpanShow (derive Show span.Span))",
        "(define-struct SpanShow (derive Show span.Span))\n",
    );
    golden(
        "(define-functor TreeOrd (derive Ord Tree))",
        "(define-functor TreeOrd (derive Ord Tree))\n",
    );
    golden(
        "(define-functor TreeOrd :seal Ord (derive Ord Tree))",
        "(define-functor TreeOrd :seal Ord (derive Ord Tree))\n",
    );
    golden("(derive Ord Tree)", "(derive Ord Tree)\n");
    golden(
        "(define-record VeryLongRecordNameThatPushesTheHeaderFarBeyondTheColumnLimit :derive [Eq Ord Show] [x : Int])",
        "(define-record VeryLongRecordNameThatPushesTheHeaderFarBeyondTheColumnLimit\n  :derive [Eq Ord Show]\n  [x : Int])\n",
    );
    golden(
        "(define-record Coord :derive [FirstExtremelyLongDeriverNameOne SecondExtremelyLongDeriverNameTwo ThirdExtremelyLongDeriverNameThree] [x : Int])",
        "(define-record Coord\n  :derive\n  [FirstExtremelyLongDeriverNameOne\n    SecondExtremelyLongDeriverNameTwo\n    ThirdExtremelyLongDeriverNameThree]\n  [x : Int])\n",
    );
}

#[test]
fn formatter_lays_out_do_and_with_calls_like_let() {
    golden(
        "(do [x e1 (Pair a b) e2] body)",
        "(do [x e1\n     (Pair a b) e2]\n  body)\n",
    );
    golden(
        "(do :with parse [x e1] body)",
        "(do :with parse [x e1]\n  body)\n",
    );
    golden("(do [] body)", "(do []\n  body)\n");
    golden("(do [_ e] body)", "(do [_ e]\n  body)\n");
    golden("(show :with CoordShow c)", "(show :with CoordShow c)\n");
    golden("(sort :with RevIntOrd xs)", "(sort :with RevIntOrd xs)\n");
    golden(
        "(do [x 1 ; bind\n y 2] ; body follows\n (+ x y))",
        "(do [x 1 ; bind\n     y 2] ; body follows\n  (+ x y))\n",
    );
    golden(
        "(define-record Coord :derive [Eq ; eq\n Ord Show] [x : Int] [y : Int])",
        "(define-record Coord\n  :derive\n  [Eq ; eq\n    Ord\n    Show]\n  [x : Int]\n  [y : Int])\n",
    );
}
