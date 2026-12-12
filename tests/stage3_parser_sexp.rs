#[path = "support/library.rs"]
mod library;

use gneiss::{
    core::{ir::*, sexp, verify},
    resolve,
    span::Span,
    syntax::{ast, parser},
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
    path::{Path, PathBuf},
    process::Command,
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
            "gneiss-stage3-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, source: &str) -> PathBuf {
        let path = self.0.join("test.gneiss");
        fs::write(&path, source).unwrap();
        path
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}
fn modules() -> Vec<PathBuf> {
    ["stdlib", "tools", "compiler"]
        .into_iter()
        .flat_map(|tier| library::stage0_sources(&root().join(tier).join("gneiss")))
        .collect()
}
fn checked(path: &Path) -> CoreProgram {
    let resolved = resolve::load_with_roots(
        path,
        &[
            root().join("compiler"),
            root().join("tools"),
            root().join("stdlib"),
        ],
    )
    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let core = infer::infer(&resolved).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    verify::verify(&core).unwrap();
    core
}

// A constructor-tagged comparison format shared by the Rust AST and VM values.
// Every record field, constructor, literal and byte span participates.
#[derive(Debug, PartialEq, Eq)]
enum Node {
    C(String, Vec<Node>),
    V(Vec<Node>),
    S(String),
    I(i64),
    B(bool),
    Ch(char),
    U,
}
fn c(name: &str, fields: Vec<Node>) -> Node {
    Node::C(name.into(), fields)
}
trait Canon {
    fn canon(&self) -> Node;
}
impl Canon for String {
    fn canon(&self) -> Node {
        Node::S(self.clone())
    }
}
impl<T: Canon> Canon for Vec<T> {
    fn canon(&self) -> Node {
        Node::V(self.iter().map(Canon::canon).collect())
    }
}
impl<T: Canon> Canon for Option<T> {
    fn canon(&self) -> Node {
        match self {
            Some(x) => c("Some", vec![x.canon()]),
            None => c("None", vec![]),
        }
    }
}
impl<T: Canon> Canon for Box<T> {
    fn canon(&self) -> Node {
        (**self).canon()
    }
}
impl<A: Canon, B: Canon> Canon for (A, B) {
    fn canon(&self) -> Node {
        c("Pair", vec![self.0.canon(), self.1.canon()])
    }
}
impl Canon for Span {
    fn canon(&self) -> Node {
        c(
            "Span",
            vec![
                Node::I(self.file_id.into()),
                Node::I(self.start.into()),
                Node::I(self.end.into()),
            ],
        )
    }
}
impl Canon for Literal {
    fn canon(&self) -> Node {
        match self {
            Self::Int(n) => c("LitInt", vec![Node::I(*n)]),
            Self::Bool(b) => c("LitBool", vec![Node::B(*b)]),
            Self::Unit => c("LitUnit", vec![]),
            Self::Char(ch) => c("LitChar", vec![Node::Ch(*ch)]),
            Self::String(s) => c("LitString", vec![s.canon()]),
        }
    }
}
macro_rules! record {
    ($ty:ty, $name:literal, $($field:ident),+) => { impl Canon for $ty { fn canon(&self) -> Node { c($name, vec![$(self.$field.canon()),+]) } } };
}
record!(ast::Type, "Type", kind, span);
record!(ast::Expr, "Expr", kind, span);
impl Canon for ast::Param {
    fn canon(&self) -> Node {
        c(
            "Param",
            vec![
                self.name.canon(),
                self.annotation.canon(),
                self.span.canon(),
                c("None", vec![]),
            ],
        )
    }
}
record!(ast::Pattern, "Pattern", kind, span);
record!(ast::Body, "Body", defs, exprs, span);
record!(
    ast::Definition,
    "Definition",
    name,
    annotation,
    value,
    span,
    decl_span
);
impl Canon for ast::Clause {
    fn canon(&self) -> Node {
        c(
            "Clause",
            vec![
                self.pattern.canon(),
                self.body.canon(),
                self.span.canon(),
                c("None", vec![]),
            ],
        )
    }
}
impl Canon for ast::FnClause {
    fn canon(&self) -> Node {
        c(
            "FnClause",
            vec![
                self.patterns.canon(),
                self.body.canon(),
                self.span.canon(),
                c("None", vec![]),
            ],
        )
    }
}
record!(
    ast::TypeDecl,
    "TypeDecl",
    name,
    params,
    ctors,
    record_fields,
    span
);
record!(ast::CtorDecl, "CtorDecl", name, fields, span);
record!(ast::Import, "Import", module, mode, span);
impl Canon for ast::Module {
    fn canon(&self) -> Node {
        c(
            "Module",
            vec![
                self.name.canon(),
                self.imports.canon(),
                self.exports.canon(),
                self.types.canon(),
                self.defs.canon(),
                self.span.canon(),
                Node::V(vec![]),
            ],
        )
    }
}
impl Canon for ast::TypeKind {
    fn canon(&self) -> Node {
        match self {
            Self::Name(n) => c("TypeName", vec![n.canon()]),
            Self::App(a, b) => c("TypeApp", vec![a.canon(), b.canon()]),
            Self::Fun(a, b) => c("TypeFun", vec![a.canon(), b.canon()]),
        }
    }
}
impl Canon for ast::PatternKind {
    fn canon(&self) -> Node {
        match self {
            Self::Wild => c("PatWild", vec![]),
            Self::Bind(n, t) => c("PatBind", vec![n.canon(), t.canon()]),
            Self::Lit(l) => c("PatLit", vec![l.canon()]),
            Self::Ctor(n, ps) => c("PatCtor", vec![n.canon(), ps.canon()]),
        }
    }
}
impl Canon for ast::ImportMode {
    fn canon(&self) -> Node {
        match self {
            Self::Qualified(a) => c("Qualified", vec![a.canon()]),
            Self::Selective(xs) => c("Selective", vec![xs.canon()]),
        }
    }
}
impl Canon for ast::ExprKind {
    fn canon(&self) -> Node {
        match self {
            Self::Lit(l) => c("ExprLit", vec![l.canon()]),
            Self::Var(n) => c("ExprVar", vec![n.canon()]),
            Self::Vec(xs) => c("ExprVec", vec![xs.canon()]),
            Self::Fn(ps, b) => c("ExprFn", vec![ps.canon(), b.canon()]),
            Self::MatchFn(cs) => c("ExprMatchFn", vec![cs.canon()]),
            Self::App(f, a) => c("ExprApp", vec![f.canon(), a.canon()]),
            Self::Let(bs, b) => c("ExprLet", vec![bs.canon(), b.canon()]),
            Self::If(a, b, d) => c("ExprIf", vec![a.canon(), b.canon(), d.canon()]),
            Self::Match(e, cs) => c("ExprMatch", vec![e.canon(), cs.canon()]),
            Self::Pipeline(xs) => c("ExprPipeline", vec![xs.canon()]),
            Self::Ascribe(e, t) => c("ExprAscribe", vec![e.canon(), t.canon()]),
        }
    }
}
struct Harness {
    program: Program,
    ctors: BTreeMap<CtorId, String>,
}
impl Harness {
    fn new(source: &str) -> Self {
        let temp = Temp::new();
        let core = checked(&temp.write(source));
        let ctors = core
            .types
            .iter()
            .flat_map(|t| t.ctors.iter())
            .map(|ctor| (ctor.id, ctor.name.rsplit('.').next().unwrap().into()))
            .collect();
        Self {
            program: compile::compile(&core).unwrap(),
            ctors,
        }
    }
    fn node(&self, vm: &Vm, value: Value) -> Node {
        match value {
            Value::Int(n) => Node::I(n),
            Value::Bool(b) => Node::B(b),
            Value::Unit => Node::U,
            Value::Char(ch) => Node::Ch(ch),
            Value::Heap(id) => match vm.heap.get(id) {
                Object::String(s) => Node::S(s.clone()),
                Object::Vector(xs) => Node::V(xs.iter().map(|x| self.node(vm, *x)).collect()),
                Object::Adt(id, xs) => c(
                    &self.ctors[id],
                    xs.iter().map(|x| self.node(vm, *x)).collect(),
                ),
                other => panic!("unexpected AST object {other:?}"),
            },
            other => panic!("unexpected AST value {other:?}"),
        }
    }
    fn parse(&self, source: &str, forms: bool) -> Node {
        let mut vm = Vm::new(self.program.clone());
        vm.initialize().unwrap();
        let f = vm
            .global(&DefId(
                if forms { "test.forms" } else { "test.parse" }.into(),
            ))
            .unwrap();
        let text = vm.string(source);
        let value = vm.call(f, text).unwrap();
        self.node(&vm, value)
    }
}
fn parser_harness() -> &'static Harness {
    static H: OnceLock<Harness> = OnceLock::new();
    H.get_or_init(|| Harness::new(r#"(module test)
(import gneiss.compiler.parser as p)
(import gneiss.reader as r)
(define (parse source) (p.parse 37 source))
(define (forms source) (match (r.read 37 source) [(Err e) (Err e)] [(Ok xs) (p.parse-forms 37 xs)]))"#))
}
fn compiler_modules() -> Vec<PathBuf> {
    modules()
        .into_iter()
        .filter(|p| p.starts_with(root().join("compiler/gneiss/compiler")))
        .collect()
}
#[test]
fn all_compiler_modules_cross_the_trust_boundary() {
    let start = std::time::Instant::now();
    let paths = compiler_modules();
    assert!(!paths.is_empty());
    // One graph checks all private and exported definitions without repeatedly
    // inferring shared dependencies. Resolver entry contexts and cli.main are
    // covered by their dedicated suites.
    let mut source = String::from("(module test)\n");
    for (index, path) in paths.iter().enumerate() {
        let relative = path.strip_prefix(root().join("compiler")).unwrap();
        let module = relative
            .with_extension("")
            .to_str()
            .unwrap()
            .replace('/', ".");
        source.push_str(&format!("(import {module} as dependency{index})\n"));
    }
    let temp = Temp::new();
    let resolved = resolve::load_with_roots(
        &temp.write(&source),
        &[
            root().join("compiler"),
            root().join("tools"),
            root().join("stdlib"),
        ],
    )
    .unwrap();
    let loaded: std::collections::BTreeSet<_> = resolved
        .sources
        .iter()
        .map(|source| source.path.canonicalize().unwrap())
        .collect();
    for path in paths {
        assert!(
            loaded.contains(&path.canonicalize().unwrap()),
            "{} was not loaded",
            path.display()
        );
    }
    // compile itself invokes the independent verifier.
    compile::compile(&infer::infer(&resolved).unwrap()).unwrap();
    eprintln!("compiler seed graph: {:?}", start.elapsed());
}
#[test]
fn all_compiler_modules_are_self_formatted() {
    // Stage 2 owns formatting its modules; this is the sole compiler owner.
    let start = std::time::Instant::now();
    let paths = compiler_modules();
    let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .env_remove("GNEISS_FRONTEND")
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .env_remove("GNEISS_CACHE_DIR")
        .env("GNEISS_NO_CACHE", "1")
        .args(["run", "--frontend", "seed", "--root"])
        .arg(root().join("compiler"))
        .arg("--root")
        .arg(root().join("tools"))
        .arg("--root")
        .arg(root().join("stdlib"))
        .arg(root().join("tools/gneiss/fmt-cli.gneiss"))
        .args(["--", "--check"])
        .args(&paths)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty());
    eprintln!("compiler source formatting: {:?}", start.elapsed());
}
#[test]
fn s3_p1_parser_matches_complete_ast_and_spans() {
    let mut inputs: Vec<_> = (1..=6)
        .map(|i| root().join(format!("tests/fixtures/positive/p{i}.gneiss")))
        .collect();
    inputs.extend(modules());
    for path in inputs {
        let source = fs::read_to_string(&path).unwrap();
        let expected = c("Ok", vec![parser::parse(37, &source).unwrap().canon()]);
        // parse already calls reader.read -> parse-forms. Exercise the corpus once.
        let start = std::time::Instant::now();
        assert_eq!(
            parser_harness().parse(&source, false),
            expected,
            "{}",
            path.display()
        );
        eprintln!("parser {}: {:?}", path.display(), start.elapsed());
    }
}
#[test]
fn s3_p1_parser_entry_points_match_ast_and_spans() {
    for source in [
        "(module alpha.beta) (import other.path as o) (import third [Thing name &&]) (export Thing name ||)",
        "(module test) (define-record (Box a) [value : a]) (define-type Empty Void) (decl f : a -> [a] -> a) (define (f x ys) (define identity (fn [v] v)) (let [[y : a] x (Box z) (Box x)] (and true (or false true)) (match () [() (: z a)])))",
        "(module test) (define x [-9223372036854775808 true false () #\\λ #\\space \"λ😀\\n\"]) (define y (~> x (f 1) g))",
        "(module test) (define-fn choose [((Some x) _) x] [(None y) y])",
    ] {
        let expected = c("Ok",vec![parser::parse(37,source).unwrap().canon()]);
        for forms in [false, true] {
            assert_eq!(parser_harness().parse(source, forms), expected, "{source} (forms={forms})");
        }
    }
}
#[test]
fn s3_n1_parser_diagnostics_match_reason_and_exact_span() {
    let mut cases: Vec<(String, &str)> = vec![];
    for (suffix, reason) in [
        ("(define f (let [x] x))", "unmatched let binding"),
        ("(define f (fn [] 1))", "fn requires a parameter"),
        (
            "(define f (fn [x] (define y 1)))",
            "body requires an expression",
        ),
        ("(decl f : Int)", "orphaned decl f"),
        ("(decl z : Int) (decl a : Bool)", "orphaned decl a"),
        ("(decl f : Int) (decl f : Bool)", "duplicate decl"),
        (
            "(decl f : Int) (define [f : Int] 1)",
            "both decl and inline annotation",
        ),
        ("(define f 1) (define f 2)", "duplicate definition"),
        ("(define-fn f [(x) x] [(x y) y])", "equal positive arity"),
        ("(define-fn f [() 1])", "equal positive arity"),
        (
            "(define f (match x [(Pair x x) x]))",
            "duplicate pattern variable x",
        ),
        ("(define-fn f [(x x) x])", "duplicate pattern variable x"),
        (
            "(define f (let [(Pair x x) y] x))",
            "duplicate pattern variable x",
        ),
        (
            "(define f (let [None y] x))",
            "let requires a binding or constructor destructuring",
        ),
        ("(define f (let [1 y] x))", "invalid pattern"),
        ("(define f (let [() y] x))", "invalid pattern"),
        (
            "(define f (let [(Pair x None) y] x))",
            "let requires a binding or constructor destructuring",
        ),
        ("(define-type X bad)", "uppercase letter"),
        ("(define X 1)", "lowercase binding name"),
        ("(define (f X) X)", "lowercase binding name"),
        ("(define-type (X a a) (C a))", "duplicate type parameter"),
        (
            "(define-record X [a : Int] [a : Bool])",
            "duplicate record field",
        ),
        ("(decl x : -> Int)", "missing arrow operand"),
        ("(decl x : Int ->)", "missing arrow operand"),
        ("(decl x : [])", "empty type"),
        ("(decl x : if)", "expected type"),
        ("(define x (if true 1))", "malformed special form"),
        ("(define x (f))", "zero-argument application"),
        ("(define x _)", "expected expression"),
        ("(define _ 1)", "definition cannot bind wildcard"),
        ("(define (f) 1)", "function requires parameters"),
        ("(define x 1 2)", "value definition requires one expression"),
        ("(import a [])", "empty selective import"),
        ("(define x 1) (import a)", "imports must precede"),
        ("(export x) (export y)", "export must precede"),
        ("(module second)", "module declaration must be first"),
        ("(define x (match y [None]))", "match clause needs body"),
        (
            "(define x (match y [(pair a b) a]))",
            "constructor pattern requires uppercase name",
        ),
    ] {
        cases.push((format!("(module test) {suffix}"), reason));
    }
    for source in [
        "(module if)",
        "(module a.let)",
        "(module a) (import b.match)",
    ] {
        cases.push((source.into(), "invalid module path"));
    }
    for item in ["b.x", "b.Type", "if", "->", "_", ":"] {
        cases.push((
            format!("(module a) (export {item})"),
            "expected unqualified nonreserved import/export item",
        ));
        cases.push((
            format!("(module a) (import b [{item}])"),
            "expected unqualified nonreserved import/export item",
        ));
    }
    cases.push((String::new(), "source must begin"));
    cases.push(("(define x 1)".into(), "source must begin"));
    for (source, reason) in cases {
        for prefix in ["", "; λ😀\r\n"] {
            let source = format!("{prefix}{source}");
            let error = parser::parse(37, &source).unwrap_err();
            assert!(error.message.contains(reason), "{source}: {error}");
            let actual = parser_harness().parse(&source, false);
            let expected = c(
                "Err",
                vec![c(
                    "Diagnostic",
                    vec![error.span.canon(), error.message.canon()],
                )],
            );
            assert_eq!(actual, expected, "{source}");
        }
    }
}

#[test]
fn absolute_import_is_rejected_by_both_parsers() {
    let source = "(module test) (import /tmp/example)";
    let start = source.find("/tmp/example").unwrap();
    let expected_span = Span::new(37, start, start + "/tmp/example".len());
    let error = parser::parse(37, source).unwrap_err();
    assert_eq!(error.message, "invalid module path");
    assert_eq!(error.span, expected_span);
    assert_eq!(
        parser_harness().parse(source, false),
        c(
            "Err",
            vec![c(
                "Diagnostic",
                vec![expected_span.canon(), error.message.canon()],
            )],
        ),
    );
}

const CORE_CORPUS: &str = r##"(module test)
(import gneiss.compiler.core as c)
(import gneiss.compiler.prims as p)
(import gneiss.compiler.sexp as sexp)
(import gneiss.span as span)
(define s (span.Span 17 23 41))
(define int (c.TyPrim c.PrimInt))
(define option-int (c.TyAdt p.option-type-id [int]))
(define identity-scheme (c.TypeScheme [0] (c.TyFun (c.TyVar 0) (c.TyVar 0))))
(define identity (c.CoreDef "demo.identity" identity-scheme
  (c.Lam 0 (c.TyVar 0) (c.Local 0 [] s) s) [] s))
(define (lit n) (c.Lit (c.LitInt n) s))
(define (plain name ty body) (c.CoreDef name (c.scheme-mono ty) body [] s))
(define rich
  (c.CoreDef "demo.rich" (c.scheme-mono int)
    (c.Let 0 [] int (lit 1)
      (c.LetRec []
        [(c.CoreRecBinding 1 (c.TyFun int int)
          (c.Lam 2 int (c.Local 2 [] s) s))]
        (c.If (c.Lit (c.LitBool true) s)
          (c.Case (c.Local 0 [] s) int int
            [(c.ArmLit (c.LitInt 1)
              (c.App (c.Global "demo.identity" [int] s)
                (c.App (c.Local 1 [] s) (lit 1) s) s))]
            (Some (c.App (c.App (c.Prim "+" [] s) (lit 2) s) (lit 3) s)) s)
          (lit 0) s) s) s)
    [(c.DepDef "demo.identity" identity-scheme)] s))
(define ctor-case
  (c.CoreDef "demo.ctor-case" (c.scheme-mono int)
    (c.Case (c.Ctor (c.CtorId p.option-type-id 0) [int] s) option-int int
      [(c.ArmCtor (c.CtorId p.option-type-id 0) [] (lit 0))
       (c.ArmCtor (c.CtorId p.option-type-id 1) [(Pair 0 int)] (c.Local 0 [] s))]
      None s)
    [(c.DepType p.option-type-id)] s))
(define all-types
  (c.CoreTypeDecl "fedcba9876543210" "demo.All" [3]
    [(c.CoreCtorDecl (c.CtorId "fedcba9876543210" 0) "demo.All"
      [(c.TyVar 3) int (c.TyPrim c.PrimBool) (c.TyPrim c.PrimUnit)
       (c.TyPrim c.PrimChar) (c.TyPrim c.PrimString) (c.TyPrim c.PrimBytes) (c.TyVec int)
       (c.TyIntMap int) (c.TyStrMap int) option-int (c.TyFun int int)])] s))
(define program
  (c.CoreProgram (vec-concat p.prelude-types [all-types])
    [identity rich ctor-case
      (plain "demo.min" int (lit -9223372036854775808))
      (plain "demo.unit" (c.TyPrim c.PrimUnit) (c.Lit c.LitUnit s))
      (plain "demo.bool" (c.TyPrim c.PrimBool) (c.Lit (c.LitBool false) s))
      (plain "demo.char" (c.TyPrim c.PrimChar) (c.Lit (c.LitChar #\u{2028}) s))
      (plain "demo.string" (c.TyPrim c.PrimString)
        (c.Lit (c.LitString "\"\\\n\r\t\0\u{7f}λ") s))
      (plain "demo.vec" (c.TyVec int) (c.VecLit int [(lit 0) (lit 1)] s))]))
(define (main args) (io-print (sexp.format-core program)) 0)
"##;
fn run_source(source: &str, args: &[String]) -> Vm {
    let h = Harness::new(source);
    let mut vm = Vm::new(h.program);
    assert_eq!(vm.run(&DefId("test.main".into()), args).unwrap(), 0);
    vm
}
#[test]
fn s3_p2_every_core_variant_is_canonical_and_verified() {
    let vm = run_source(CORE_CORPUS, &[]);
    let parsed = sexp::parse_core(81, &vm.stdout).unwrap();
    assert_eq!(sexp::format_core(&parsed), vm.stdout);
    verify::verify(&parsed).unwrap();
    assert!(vm.stdout.contains("\"fedcba9876543210\""));
    assert!(vm.stdout.contains("-9223372036854775808"));
    assert!(vm.stdout.ends_with('\n') && !vm.stdout.ends_with("\n\n"));
    // This spelling checks that an empty argument vector does not trigger a
    // break, while nonempty vectors and the literal Unit follow Rust's rule.
    assert!(vm.stdout.contains("(ctor 0 \"None\" [])"));
    assert!(vm.stdout.contains("(var 3)"));
}
const PRIMS_CORPUS: &str = r#"(module test)
(import gneiss.compiler.core as c)
(import gneiss.compiler.prims as p)
(import gneiss.compiler.sexp as sexp)
(import gneiss.vec as v)
(define (deps name)
  (match name
    ["str->int" [(c.DepType p.option-type-id)]]
    ["int->char" [(c.DepType p.option-type-id)]]
    ["vec-get-opt" [(c.DepType p.option-type-id)]]
    ["vec-filter-map" [(c.DepType p.option-type-id)]]
    ["vec-find" [(c.DepType p.option-type-id)]]
    ["int-map-get" [(c.DepType p.option-type-id)]]
    ["str-map-get" [(c.DepType p.option-type-id)]]
    ["bytes-index-of-byte" [(c.DepType p.option-type-id)]]
    ["bytes-index-of" [(c.DepType p.option-type-id)]]
    ["str-index-of-byte" [(c.DepType p.option-type-id)]]
    ["bytes-to-str" [(c.DepType p.result-type-id)]]
    ["io-read-bytes" [(c.DepType p.result-type-id)]]
    ["io-write-bytes" [(c.DepType p.result-type-id)]]
    ["io-read-line" [(c.DepType p.option-type-id)]]
    ["io-read-file" [(c.DepType p.result-type-id)]]
    ["io-write-file" [(c.DepType p.result-type-id)]]
    ["with-switch" [(c.DepType p.result-type-id) (c.DepType p.fiber-error-type-id)]]
    ["fiber-await" [(c.DepType p.result-type-id) (c.DepType p.fiber-error-type-id)]]
    ["chan-send" [(c.DepType p.result-type-id) (c.DepType p.chan-error-type-id)]]
    ["chan-recv" [(c.DepType p.result-type-id) (c.DepType p.chan-error-type-id)]]
    ["chan-try-send" [(c.DepType p.option-type-id) (c.DepType p.result-type-id) (c.DepType p.chan-error-type-id)]]
    ["chan-try-recv" [(c.DepType p.option-type-id) (c.DepType p.result-type-id) (c.DepType p.chan-error-type-id)]]
    ["select" [(c.DepType p.select-case-type-id) (c.DepType p.select-result-type-id)]]
    ["flow-read" [(c.DepType p.result-type-id)]]
    ["flow-write" [(c.DepType p.result-type-id)]]
    ["flow-close" [(c.DepType p.result-type-id)]]
    ["flow-close-source" [(c.DepType p.result-type-id)]]
    ["with-env" [(c.DepType p.env-type-id)]]
    ["mock-env" [(c.DepType p.env-type-id)]]
    ["int-map-entries" [(c.DepType p.pair-type-id)]]
    ["str-map-entries" [(c.DepType p.pair-type-id)]]
    [_ []]))
(define (definition name)
  (match (p.prim-signature name)
    [None (panic name)]
    [(Some scheme)
      (c.CoreDef name scheme
        (c.Prim name (v.map c.TyVar (c.type-scheme-vars scheme)) c.empty-span)
        (deps name) c.empty-span)]))
(define (main args)
  (match (p.prim-signature "unknown") [None ()] [(Some _) (panic "unknown primitive accepted")])
  (match (p.prim-signature "int-map-unknown") [None ()] [(Some _) (panic "unknown map primitive accepted")])
  (io-print (sexp.format-core (c.CoreProgram p.prelude-types (v.map definition p.prim-names))))
  0)"#;
#[test]
fn s3_p2_primitive_names_signatures_and_prelude_match_one_for_one() {
    use gneiss::vm::prims;
    let vm = run_source(PRIMS_CORPUS, &[]);
    let parsed = sexp::parse_core(81, &vm.stdout).unwrap();
    assert_eq!(sexp::format_core(&parsed), vm.stdout);
    assert_eq!(parsed.types, prims::prelude_types());
    let names: Vec<_> = parsed.defs.iter().map(|d| d.id.0.as_str()).collect();
    assert_eq!(names, prims::NAMES);
    for def in &parsed.defs {
        assert_eq!(
            Some(def.scheme.clone()),
            prims::signature(&prims::PrimOp(def.id.0.clone())),
            "{}",
            def.id.0
        );
    }
    verify::verify(&parsed).unwrap();
}
#[test]
fn s3_p2_deep_core_formatting_uses_bounded_vm_frames() {
    let vm = run_source(
        r#"(module test)
(import gneiss.compiler.core as c)
(import gneiss.compiler.sexp as sexp)
(define (deep-type n ty) (if (int= n 0) ty (deep-type (- n 1) (c.TyVec ty))))
(define (nest n expr)
  (if (int= n 0) expr
    (nest (- n 1) (c.If (c.Lit (c.LitBool true) c.empty-span) expr (c.Lit (c.LitInt 0) c.empty-span) c.empty-span))))
(define (main args)
  (let [expr (nest 700 (c.Lit (c.LitInt 1) c.empty-span))]
    (io-print (sexp.format-core (c.CoreProgram [(c.CoreTypeDecl "fedcba9876543210" "deep.Box" [] [(c.CoreCtorDecl (c.CtorId "fedcba9876543210" 0) "deep.Box" [(deep-type 350 (c.TyPrim c.PrimInt))])] c.empty-span)] [(c.CoreDef "deep.value" (c.scheme-mono (c.TyPrim c.PrimInt)) expr [] c.empty-span)])))
    0))"#,
        &[],
    );
    assert!(vm.max_frames <= 64, "emitter used {} frames", vm.max_frames);
    // Rust's tree routines intentionally recurse; give this adversarial oracle
    // its own stack instead of reducing the depth of the VM regression.
    std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            let parsed = sexp::parse_core(81, &vm.stdout).unwrap();
            assert_eq!(sexp::format_core(&parsed), vm.stdout);
            verify::verify(&parsed).unwrap();
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn core_helpers_preserve_structure_and_bound_vm_frames() {
    let vm = run_source(
        r##"(module test)
(import gneiss.compiler.core as core)
(import gneiss.compiler.sexp as sexp)
(define (sample ty)
 (let [sp core.empty-span
       leaf (core.Local 0 [ty] sp)
       ctor (core.CtorId "0000000000000003" 0)]
  (core.VecLit ty
   [(core.Lit (core.LitInt 1) sp)
    leaf
    (core.Global "sample.id" [ty] sp)
    (core.Ctor ctor [ty] sp)
    (core.Prim "panic" [ty] sp)
    (core.Lam 1 ty leaf sp)
    (core.App leaf leaf sp)
    (core.Let 2 [3] ty leaf leaf sp)
    (core.LetRec [4] [(core.CoreRecBinding 5 ty leaf)] leaf sp)
    (core.If leaf leaf leaf sp)
    (core.Case leaf ty ty
     [(core.ArmCtor ctor [(Pair 6 ty)] leaf)
      (core.ArmLit core.LitUnit leaf)] (Some leaf) sp)
    (core.Case leaf ty ty [] None sp)] sp)))
(define (render expr)
 (sexp.format-core (core.CoreProgram [] [(core.CoreDef "sample.test" (core.TypeScheme [] (core.TyPrim core.PrimUnit)) expr [] core.empty-span)])))
(define (deep-type n ty)
 (if (int= n 0) ty (deep-type (- n 1) (core.TyVec ty))))
(define (type-depth n ty)
 (match ty [(core.TyVec a) (type-depth (+ n 1) a)] [(core.TyPrim core.PrimInt) n] [_ -1]))
(define (deep-expr n expr)
 (if (int= n 0) expr (deep-expr (- n 1) (core.Lam n (core.TyVar 7) expr core.empty-span))))
(define (expr-depth n expr)
 (match expr
  [(core.Lam _ (core.TyPrim core.PrimInt) body _) (expr-depth (+ n 1) body)]
  [(core.Lit core.LitUnit _) n]
  [_ -1]))
(define (exercise depth)
 (let [i (core.TyPrim core.PrimInt)
       substitutions (int-map-insert 7 i int-map-empty)
       transform (core.substitute substitutions)
       ty (deep-type depth (core.TyVar 7))
       all-types (core.TyFun (core.TyIntMap (core.TyVar 7))
        (core.TyStrMap (core.TyAdt "fedcba9876543210"
         [(core.TyVec (core.TyVar 7)) (core.TyVar 8) i])))
       found (core.free-ty-vars all-types (int-map-insert 99 true int-map-empty))
       mapped (core.map-expr-types transform (sample (core.TyVar 7)))
       tree (deep-expr depth (core.Lit core.LitUnit core.empty-span))]
  (if (and (int= (type-depth 0 (transform ty)) depth)
        (and (int= (expr-depth 0 (core.map-expr-types transform tree)) depth)
         (and (str= (render mapped) (render (sample i)))
          (and (int= (vec-len (int-map-entries found)) 3)
           (and (match (int-map-get 7 found) [(Some true) true] [_ false])
            (and (match (int-map-get 8 found) [(Some true) true] [_ false])
             (and (match (int-map-get 99 found) [(Some true) true] [_ false])
              (match (core.substitute (int-map-insert 7 (core.TyVar 8) (int-map-insert 8 i int-map-empty)) (core.TyVar 7)) [(core.TyVar 8) true] [_ false]))))))))
   (match (transform all-types)
    [(core.TyFun (core.TyIntMap (core.TyPrim core.PrimInt)) (core.TyStrMap (core.TyAdt _ args)))
     (match (vec-get 0 args) [(core.TyVec (core.TyPrim core.PrimInt)) 0] [_ 2])]
    [_ 3])
   1)))
(define (main args) (exercise 3000))
"##,
        &[],
    );
    assert!(vm.max_frames <= 64, "helpers used {} frames", vm.max_frames);
}

#[test]
fn s3_p2_literal_escaping_preserves_values_and_spans() {
    let vm = run_source(
        r##"(module test)
(import gneiss.compiler.core as c)
(import gneiss.compiler.sexp as sexp)
(import gneiss.span as span)
(import gneiss.vec as v)
(define chars [#\space #\newline #\tab #\return #\\ #\u{28} #\u{29} #\u{5b} #\u{5d} #\u{3b} #\u{22} #\u{7b} #\u{7d} #\u{0} #\u{85} #\u{a0} #\u{2028} #\λ #\😀])
(define s (span.Span 4294967295 42 99))
(define (main args)
  (io-print (sexp.format-core (c.CoreProgram []
    [(c.CoreDef "test.chars" (c.scheme-mono (c.TyVec (c.TyPrim c.PrimChar)))
      (c.VecLit (c.TyPrim c.PrimChar) (v.map (fn [ch] (c.Lit (c.LitChar ch) s)) chars) s) [] s)
     (c.CoreDef "test.text" (c.scheme-mono (c.TyPrim c.PrimString))
      (c.Lit (c.LitString "\"\\\n\r\t\0\u{1}\u{7f}\u{85}λ😀") s) [] s)])))
  0)"##,
        &[],
    );
    let parsed = sexp::parse_core(81, &vm.stdout).unwrap();
    assert_eq!(sexp::format_core(&parsed), vm.stdout);
    verify::verify(&parsed).unwrap();
    let span = Span::new(u32::MAX, 42, 99);
    let chars = [
        ' ', '\n', '\t', '\r', '\\', '(', ')', '[', ']', ';', '"', '{', '}', '\0', '\u{85}',
        '\u{a0}', '\u{2028}', 'λ', '😀',
    ];
    let def = parsed.defs.iter().find(|d| d.id.0 == "test.chars").unwrap();
    assert_eq!(def.span, span);
    assert_eq!(
        def.body,
        CoreExpr::VecLit {
            elem_ty: CoreType::Prim(PrimType::Char),
            elems: chars
                .into_iter()
                .map(|ch| CoreExpr::Lit {
                    val: Literal::Char(ch),
                    span
                })
                .collect(),
            span
        }
    );
    let def = parsed.defs.iter().find(|d| d.id.0 == "test.text").unwrap();
    assert_eq!(
        def.body,
        CoreExpr::Lit {
            val: Literal::String("\"\\\n\r\t\0\u{1}\u{7f}\u{85}λ😀".into()),
            span
        }
    );
}

#[test]
fn s3_p2_empty_core_program_layout() {
    let vm = run_source(
        r#"(module test)
(import gneiss.compiler.core as c)
(import gneiss.compiler.sexp as sexp)
(define (main args) (io-print (sexp.format-core (c.CoreProgram [] []))) 0)"#,
        &[],
    );
    assert_eq!(vm.stdout, sexp::format_core(&CoreProgram::default()));
    assert_eq!(
        vm.stdout,
        "(core-program\n  (version 1)\n  (types)\n  (defs))\n"
    );
}

#[test]
fn parser_deep_trees_and_wide_groups_use_bounded_vm_frames() {
    let h = Harness::new(
        r#"(module test)
(import gneiss.compiler.parser as p)
(import gneiss.compiler.ast as ast)
(import gneiss.span as span)
(define (main args)
  (match (p.parse 37 (vec-get 0 args))
    [(Ok m) (if (int= (vec-len (ast.module-defs m)) 1) 0 2)]
    [(Err e) (io-print (span.diagnostic-message e)) 1]))"#,
    );
    let depth = 1200;
    let inputs = [
        format!(
            "(module test) (define x {}0{})",
            "(id ".repeat(depth),
            ")".repeat(depth)
        ),
        format!(
            "(module test) (define x {}0{})",
            "[".repeat(depth),
            "]".repeat(depth)
        ),
        format!(
            "(module test) (define x {}0{})",
            "(let [] ".repeat(depth),
            ")".repeat(depth)
        ),
        format!(
            "(module test) (define x (match y [{}z{} 0]))",
            "(Some ".repeat(depth),
            ")".repeat(depth)
        ),
        format!(
            "(module test) (decl x : {}Int{}) (define x 0)",
            "[".repeat(depth),
            "]".repeat(depth)
        ),
        format!(
            "(module test) (decl x : {}Int) (define x 0)",
            "Int -> ".repeat(depth)
        ),
        format!("(module test) (define x [{}])", "0 ".repeat(10000)),
    ];
    for (index, source) in inputs.into_iter().enumerate() {
        let mut vm = Vm::new(h.program.clone());
        assert_eq!(
            vm.run(&DefId("test.main".into()), &[source]).unwrap(),
            0,
            "input {index}: {}",
            vm.stdout
        );
        assert!(
            vm.max_frames <= 64,
            "parser input {index} used {} frames",
            vm.max_frames
        );
    }
}

#[test]
fn empty_sources_and_types_preserve_file_and_enclosing_span() {
    for (source, reason, start, end) in [
        ("", "source must begin with (module path)", 0, 0),
        ("(module a) (decl f : [])", "empty type", 21, 23),
        ("(module a) (decl f : ())", "empty type", 21, 23),
    ] {
        let error = parser::parse(37, source).unwrap_err();
        assert_eq!(error.message, reason);
        assert_eq!(error.span, Span::new(37, start, end));
        let expected = c(
            "Err",
            vec![c(
                "Diagnostic",
                vec![error.span.canon(), error.message.canon()],
            )],
        );
        for forms in [false, true] {
            assert_eq!(parser_harness().parse(source, forms), expected, "{source}");
        }
    }
}

#[test]
fn expression_parser_preserves_eval_spans_and_rejects_multiple_forms() {
    let harness = Harness::new(
        "(module test) (import gneiss.compiler.parser as p) (define (parse source) (p.parse-expr 37 source))",
    );
    for source in ["(if true 1 2)", "(fn [[x : Int]] (+ x 1))", "(let [x 3] x)"] {
        let forms = gneiss::syntax::lexer::read(37, source).unwrap();
        let expected = parser::expr(&forms[0]).unwrap();
        assert_eq!(
            harness.parse(source, false),
            c("Ok", vec![expected.canon()])
        );
    }
    for source in ["", "1 2"] {
        assert_eq!(
            harness.parse(source, false),
            c(
                "Err",
                vec![c(
                    "Diagnostic",
                    vec![
                        Span::new(37, 0, source.len()).canon(),
                        "eval requires one expression".to_owned().canon(),
                    ]
                )]
            ),
        );
    }
}

#[test]
fn core_service_decoders_validate_schemas_and_bound_deep_type_frames() {
    let harness = Harness::new(
        r#"(module test)
(import gneiss.compiler.sexp as sexp)
(import gneiss.compiler.core as core)
(import gneiss.reader as reader)
(import gneiss.list as list)
(import gneiss.result as result)
(define (read-one decode text)
  (result.and-then (fn [forms] (decode (vec-get 0 forms))) (reader.read 37 text)))
(define (parse text) (read-one sexp.decode-type text))
(define (scheme text) (read-one sexp.decode-scheme text))
(define (declaration text) (read-one sexp.decode-type-decl text))
(define (count-type ty)
  (define (loop pending count)
    (match pending
      [list.Nil count]
      [(list.Cons ty rest)
        (loop (match ty
          [(core.TyFun a b) (list.Cons a (list.Cons b rest))]
          [(core.TyVec a) (list.Cons a rest)]
          [(core.TyIntMap a) (list.Cons a rest)]
          [(core.TyStrMap a) (list.Cons a rest)]
          [(core.TyAdt _ args) (vec-fold (fn [rest arg] (list.Cons arg rest)) rest args)]
          [_ rest]) (+ count 1))]))
  (loop (list.Cons ty list.Nil) 0))
(define (count text) (result.map count-type (parse text)))
"#,
    );
    for (function, source, fragment, reason) in [
        (
            "parse",
            "(var 4294967296)",
            "4294967296",
            "integer exceeds u32 range",
        ),
        (
            "parse",
            "(adt \"ABCDEF0000000001\" [])",
            "\"ABCDEF0000000001\"",
            "TypeId must be a 16-character lowercase hex string",
        ),
        (
            "parse",
            "(adt \"01\" [])",
            "\"01\"",
            "TypeId must be a 16-character lowercase hex string",
        ),
        ("parse", "(vec)", "(vec)", "invalid Core type"),
        ("parse", "(fiber)", "(fiber)", "invalid Core type"),
        ("parse", "(chan (var 0) (var 1))", "(chan (var 0) (var 1))", "invalid Core type"),
        ("parse", "(var -1)", "-1", "expected nonnegative integer"),
        (
            "parse",
            "(fun (prim \"Int\") (prim \"Nope\"))",
            "(prim \"Nope\")",
            "unknown primitive type",
        ),
        ("parse", "(adt 12 [])", "12", "expected string"),
        (
            "parse",
            "(adt \"0000000000000001\" false)",
            "false",
            "expected list",
        ),
        (
            "scheme",
            "(scheme [0] (var -2))",
            "-2",
            "expected nonnegative integer",
        ),
        (
            "scheme",
            "(scheme [\"a\"] (var 0))",
            "\"a\"",
            "expected integer",
        ),
        (
            "scheme",
            "(scheme [])",
            "(scheme [])",
            "invalid Core scheme",
        ),
        (
            "declaration",
            "(type \"0000000000000001\" \"Name\" [] [0 1])",
            "[0 1]",
            "invalid Core span",
        ),
        (
            "declaration",
            "(type \"0000000000000001\" \"Name\" [] [0 1 2] (ctor -1 \"A\" []))",
            "-1",
            "expected nonnegative integer",
        ),
        (
            "declaration",
            "(type \"0000000000000001\" \"Name\" [] [0 1 2] (ctor 0 \"A\"))",
            "(ctor 0 \"A\")",
            "invalid Core constructor",
        ),
    ] {
        let mut vm = Vm::new(harness.program.clone());
        vm.set_host_io(std::rc::Rc::new(gneiss::vm::host_io::SandboxHostIo));
        vm.initialize().unwrap();
        let function = vm.global(&DefId(format!("test.{function}"))).unwrap();
        let arg = vm.string(source);
        let actual = vm.call(function, arg).unwrap();
        let start = source.find(fragment).unwrap();
        assert_eq!(
            harness.node(&vm, actual),
            c(
                "Err",
                vec![c(
                    "Diagnostic",
                    vec![
                        Span::new(37, start, start + fragment.len()).canon(),
                        reason.to_string().canon()
                    ]
                )]
            ),
            "{source}"
        );
    }
    for size in [100, 2000] {
        for (source, count) in [
            (
                format!("{}(prim \"Int\"){}", "(vec ".repeat(size), ")".repeat(size)),
                size + 1,
            ),
            (
                format!("(adt \"0000000000000001\" [{}])", "(var 0) ".repeat(size)),
                size + 1,
            ),
        ] {
            let mut vm = Vm::new(harness.program.clone());
            vm.set_host_io(std::rc::Rc::new(gneiss::vm::host_io::SandboxHostIo));
            vm.initialize().unwrap();
            let function = vm.global(&DefId("test.count".into())).unwrap();
            let arg = vm.string(source);
            vm.max_frames = 0;
            let start = std::time::Instant::now();
            let actual = vm.call(function, arg).unwrap();
            assert_eq!(
                harness.node(&vm, actual),
                c("Ok", vec![Node::I(count as i64)])
            );
            assert!(vm.max_frames <= 32, "size {size}: {} frames", vm.max_frames);
            eprintln!(
                "Core type decoder size {size}: {:?}, {} frames",
                start.elapsed(),
                vm.max_frames
            );
        }
    }
}
