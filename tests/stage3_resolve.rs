#[path = "support/library.rs"]
mod library;
#[path = "support/prelude.rs"]
mod prelude;

use gneiss::{
    core::{ir::*, verify},
    resolve,
    span::Span,
    syntax::ast,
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
            "gneiss-stage3-resolve-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, path: &str, source: &str) -> PathBuf {
        let path = self.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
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
struct Timing(&'static str, Instant);
impl Timing {
    fn new(name: &'static str) -> Self {
        Self(name, Instant::now())
    }
}
impl Drop for Timing {
    fn drop(&mut self) {
        eprintln!("{}: {:?}", self.0, self.1.elapsed());
    }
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
record!(
    ast::Module,
    "Module",
    name,
    imports,
    exports,
    types,
    defs,
    span
);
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
impl Canon for TypeId {
    fn canon(&self) -> Node {
        format!("{:016x}", self.0).canon()
    }
}
impl Canon for TyVarId {
    fn canon(&self) -> Node {
        Node::I(self.0.into())
    }
}
impl Canon for CtorId {
    fn canon(&self) -> Node {
        c("CtorId", vec![self.ty.canon(), Node::I(self.tag.into())])
    }
}
impl Canon for PrimType {
    fn canon(&self) -> Node {
        c(
            match self {
                Self::Int => "PrimInt",
                Self::Bool => "PrimBool",
                Self::Unit => "PrimUnit",
                Self::Char => "PrimChar",
                Self::String => "PrimString",
                Self::Bytes => "PrimBytes",
                Self::Switch => "PrimSwitch",
                Self::Source => "PrimSource",
                Self::Sink => "PrimSink",
                Self::Clock => "PrimClock",
                Self::Fs => "PrimFs",
                Self::Net => "PrimNet",
            },
            vec![],
        )
    }
}
impl Canon for CoreType {
    fn canon(&self) -> Node {
        match self {
            Self::Var(v) => c("TyVar", vec![v.canon()]),
            Self::Prim(p) => c("TyPrim", vec![p.canon()]),
            Self::Vec(t) => c("TyVec", vec![t.canon()]),
            Self::IntMap(t) => c("TyIntMap", vec![t.canon()]),
            Self::StrMap(t) => c("TyStrMap", vec![t.canon()]),
            Self::Fiber(t) => c("TyFiber", vec![t.canon()]),
            Self::Chan(t) => c("TyChan", vec![t.canon()]),
            Self::Adt(id, args) => c("TyAdt", vec![id.canon(), args.canon()]),
            Self::Fun(a, b) => c("TyFun", vec![a.canon(), b.canon()]),
        }
    }
}
record!(CoreCtorDecl, "CoreCtorDecl", id, name, fields);
record!(CoreTypeDecl, "CoreTypeDecl", id, name, params, ctors, span);
impl Canon for resolve::ValueRef {
    fn canon(&self) -> Node {
        match self {
            Self::Global(id) => c("ValGlobal", vec![id.0.canon()]),
            Self::Ctor(id) => c("ValCtor", vec![id.canon()]),
            Self::Prim(p) => c("ValPrim", vec![p.0.canon()]),
        }
    }
}
impl Canon for resolve::ResolvedModule {
    fn canon(&self) -> Node {
        c(
            "ResolvedModule",
            vec![
                self.name.canon(),
                self.defs.canon(),
                Node::V(
                    self.values
                        .iter()
                        .map(|(k, v)| c("Pair", vec![k.canon(), v.canon()]))
                        .collect(),
                ),
                Node::V(
                    self.types
                        .iter()
                        .map(|(k, (id, arity))| {
                            c(
                                "Pair",
                                vec![
                                    k.canon(),
                                    c("TypeEntry", vec![id.canon(), Node::I(*arity as i64)]),
                                ],
                            )
                        })
                        .collect(),
                ),
            ],
        )
    }
}
fn source_node(id: usize, path: &Path, text: &str) -> Node {
    let starts = std::iter::once(Node::I(0))
        .chain(
            text.bytes()
                .enumerate()
                .filter(|(_, b)| *b == b'\n')
                .map(|(i, _)| Node::I((i + 1) as i64)),
        )
        .collect();
    c(
        "SourceFile",
        vec![
            Node::I(id as i64),
            path.to_string_lossy().into_owned().canon(),
            text.to_owned().canon(),
            c("LineIndex", vec![text.to_owned().canon(), Node::V(starts)]),
        ],
    )
}
impl Canon for resolve::Program {
    fn canon(&self) -> Node {
        c(
            "ResolvedProgram",
            vec![
                self.modules.canon(),
                self.types.canon(),
                self.entry.canon(),
                Node::V(
                    self.sources
                        .iter()
                        .enumerate()
                        .map(|(i, s)| {
                            c(
                                "Pair",
                                vec![Node::I(i as i64), source_node(i, &s.path, &s.text)],
                            )
                        })
                        .collect(),
                ),
                // Stage 0 has no macro provenance, macro environments, or
                // static-module signature obligations.
                Node::V(vec![]), // No lexical instance environments in Stage 0.
                Node::V(vec![]),
                Node::V(vec![]),
                Node::V(vec![]),
            ],
        )
    }
}
struct Harness {
    program: Program,
    ctors: BTreeMap<CtorId, String>,
}
impl Harness {
    fn new(source: &str) -> Self {
        let temp = Temp::new();
        let path = temp.write("test.gneiss", source);
        let resolved = resolve::load_with_roots(
            &path,
            &[
                root().join("compiler"),
                root().join("tools"),
                root().join("stdlib"),
            ],
        )
        .unwrap();
        let core = infer::infer(&resolved).unwrap();
        verify::verify(&core).unwrap();
        let ctors = core
            .types
            .iter()
            .flat_map(|t| &t.ctors)
            .map(|c| (c.id, c.name.rsplit('.').next().unwrap().into()))
            .collect();
        Self {
            program: compile::compile(&core).unwrap(),
            ctors,
        }
    }
    fn node(&self, vm: &Vm, value: Value) -> Node {
        match value {
            Value::Int(i) => Node::I(i),
            Value::Bool(b) => Node::B(b),
            Value::Unit => Node::U,
            Value::Char(c) => Node::Ch(c),
            Value::Heap(id) => match vm.heap.get(id) {
                Object::String(s) => s.canon(),
                Object::Vector(v) => Node::V(v.iter().map(|x| self.node(vm, *x)).collect()),
                Object::Adt(id, v) => c(
                    &self.ctors[id],
                    v.iter().map(|x| self.node(vm, *x)).collect(),
                ),
                Object::IntMap(m) => {
                    let mut entries = vec![];
                    m.for_each(&mut |k, v| {
                        entries.push(c("Pair", vec![Node::I(*k), self.node(vm, *v)]))
                    });
                    Node::V(entries)
                }
                Object::StrMap(m) => {
                    let mut entries = vec![];
                    m.for_each(&mut |k, v| {
                        entries.push(c("Pair", vec![k.canon(), self.node(vm, *v)]))
                    });
                    Node::V(entries)
                }
                other => panic!("unexpected object {other:?}"),
            },
            other => panic!("unexpected value {other:?}"),
        }
    }
    fn call(&self, name: &str, args: &[String]) -> Node {
        let mut vm = Vm::new(self.program.clone());
        vm.initialize().unwrap();
        if name.starts_with("sources") {
            vm.set_host_io(std::rc::Rc::new(gneiss::vm::host_io::SandboxHostIo));
        }
        let mut result = vm.global(&DefId(format!("test.{name}"))).unwrap();
        for arg in args {
            let value = vm.string(arg);
            result = vm.call(result, value).unwrap();
        }
        self.node(&vm, result)
    }
}
const RESOLVER_HARNESS: &str = r#"(module test)
(import gneiss.compiler.resolve as r)
(import gneiss.span as span)
(import gneiss.vec as vec)
(define (report result)
 (let [(Pair sources outcome) result]
  (match outcome
   [(Ok program) (Ok (r.resolved-program-with-macros str-map-empty program))]
   [(Err diagnostic) (Err (Pair sources (Pair diagnostic (span.format-diagnostic-in sources diagnostic))))])))
(define (source text) (report (r.resolve-source text)))
(define (sources first second)
 (report (r.resolve-sources
  (str-map-insert "z.gneiss" second (str-map-insert "a.gneiss" first str-map-empty)))))
(define (sources-error first second)
 (match (r.resolve-sources
  (str-map-insert "z.gneiss" second (str-map-insert "a.gneiss" first str-map-empty)))
  [(Pair _ (Err diagnostic)) diagnostic]
  [(Pair _ (Ok _)) (panic "expected resolution failure")]))
(define parent r.path-parent)
(define join r.path-join)
(define (load path roots) (report (r.load-with-roots path [roots])))
(define (load-rich path roots)
 (let [(Pair sources outcome) (r.load-with-roots path [roots])]
  (match outcome
   [(Err diagnostic) (r.enrich-error sources diagnostic)]
   [(Ok _) (panic "expected load failure")])))
(define (load-roots path first second) (report (r.load-with-roots path [first second])))
(define (load-three-roots path first second third) (report (r.load-with-roots path [first second third])))
(define (groups text)
 (match (r.resolve-source text)
  [(Pair _ (Ok program)) (vec.map (fn [m] (r.groups (r.resolved-module-defs m))) (r.resolved-program-modules program))]
  [(Pair _ (Err diagnostic)) (panic (span.diagnostic-message diagnostic))]))
"#;
fn resolver() -> &'static Harness {
    static H: OnceLock<Harness> = OnceLock::new();
    H.get_or_init(|| Harness::new(RESOLVER_HARNESS))
}
fn assert_nodes(actual: &Node, expected: &Node, path: &str) {
    match (actual, expected) {
        (Node::C(a, xs), Node::C(b, ys)) if a == b => {
            assert_eq!(xs.len(), ys.len(), "{path}.{a} field count");
            for (i, (x, y)) in xs.iter().zip(ys).enumerate() {
                assert_nodes(x, y, &format!("{path}.{a}[{i}]"));
            }
        }
        (Node::V(xs), Node::V(ys)) => {
            assert_eq!(xs.len(), ys.len(), "{path} vector length");
            for (i, (x, y)) in xs.iter().zip(ys).enumerate() {
                assert_nodes(x, y, &format!("{path}[{i}]"));
            }
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}
fn assert_source(source: &str) {
    let mut rust = resolve::resolve_source(source).unwrap();
    prelude::curate(&mut rust);
    assert_nodes(
        &resolver().call("source", &[source.into()]),
        &c("Ok", vec![rust.canon()]),
        source,
    );
    let expected = Node::V(
        rust.modules
            .iter()
            .map(|m| {
                c(
                    "Ok",
                    vec![Node::V(
                        resolve::groups(&m.defs)
                            .unwrap()
                            .iter()
                            .map(|g| Node::V(g.iter().map(|i| Node::I(*i as i64)).collect()))
                            .collect(),
                    )],
                )
            })
            .collect(),
    );
    assert_eq!(resolver().call("groups", &[source.into()]), expected);
}
fn assert_load(path: &Path, roots: &[PathBuf]) {
    let mut rust = resolve::load_with_roots(path, roots).unwrap();
    prelude::curate(&mut rust);
    let args = std::iter::once(path.to_string_lossy().into_owned())
        .chain(roots.iter().map(|p| p.to_string_lossy().into_owned()))
        .collect::<Vec<_>>();
    assert_nodes(
        &resolver().call(
            match roots.len() {
                1 => "load",
                2 => "load-roots",
                3 => "load-three-roots",
                count => panic!("unsupported root count: {count}"),
            },
            &args,
        ),
        &c("Ok", vec![rust.canon()]),
        &path.display().to_string(),
    );
}
#[test]
fn s3_p3_hash_matches_unsigned_fnv_and_decimal_conversion() {
    let _time = Timing::new("hash");
    let h = Harness::new(
        r#"(module test) (import gneiss.compiler.hash as h)
 (define (hash text) [(h.hash->hex16 text) (h.hash->u64-dec text)])
 (define dec h.hex16->dec)"#,
    );
    let mut cases = vec![
        String::new(),
        "hello".into(),
        "λ😀é中\0\n".into(),
        "abcdef0123456789λ".repeat(512),
    ];
    cases.extend((0..=127u8).map(|b| String::from(char::from(b))));
    for text in cases {
        let hash = text.bytes().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        }) | 1 << 63;
        assert_eq!(
            h.call("hash", std::slice::from_ref(&text)),
            vec![format!("{hash:016x}"), hash.to_string()].canon(),
            "{text:?}"
        );
    }
    let mut ids = vec![
        0,
        1,
        2,
        3,
        u64::MAX,
        1 << 63,
        (1 << 63) - 1,
        0x0123456789abcdef,
        0xfedcba9876543210,
    ];
    ids.extend((0..64).flat_map(|bit| [1u64 << bit, u64::MAX ^ (1u64 << bit)]));
    for id in ids {
        assert_eq!(
            h.call("dec", &[format!("{id:016x}")]),
            id.to_string().canon()
        );
    }
}
#[test]
fn s3_p3_single_module_records_and_recursive_types() {
    let _time = Timing::new("single module parity");
    for source in [
 "(module empty)",
 "(module test) (define-type A (A B)) (define-type B End (B A))",
 "(module test) (export HTTPBox Tree) (define-type (Tree a) Leaf (Branch a [Tree a])) (define-record (HTTPBox a) [value : a] [next : Option a])",
 "(module test) (define-type (Box a) (Box (a -> a) (Result String a) (Pair Int a) (IntMap a) (StrMap a)))",
 "(module test) (define a (+ b 1)) (define b 2) (define (f x) (g x)) (define (g x) (f x))",
 "(module test) (define a 1) (define (b x) (let [a x y a] (define (inner a) a) (match y [(Some a) a] [None (inner a)])))",
 ] { assert_source(source); }
}
#[test]
fn s3_p3_modules_roots_exports_and_record_bundles() {
    let _time = Timing::new("loader parity");
    let temp = Temp::new();
    temp.write(
        "extra/a/b.gneiss",
        "(module a.b) (export Box) (define-record (Box a) [value : a]) (define hidden 0)",
    );
    for import in ["(import a.b [Box])", "(import a.b)", "(import a.b as b)"] {
        let path = temp.write(
            "entry.gneiss",
            &format!("(module entry) {import} (define x 1)"),
        );
        assert_load(&path, &[temp.0.join("extra")]);
        assert_load(&path, &[temp.0.join("extra/"), temp.0.join("extra")]);
    }
    // Entry-derived roots win over CLI roots, even with a conflicting module.
    temp.write(
        "a/b.gneiss",
        "(module a.b) (define-record Box [local : Bool])",
    );
    let path = temp.write("entry.gneiss", "(module entry) (import a.b [Box])");
    assert_load(&path, &[temp.0.join("extra")]);
}
fn assert_error(
    actual: Node,
    expected: gneiss::diag::Diagnostic,
    reason: &str,
    source_texts: &[String],
) {
    assert!(
        expected.message.contains(reason),
        "oracle: {} vs {reason}",
        expected.message
    );
    let Node::C(tag, mut result) = actual else {
        panic!("expected Err")
    };
    assert_eq!(tag, "Err");
    let Node::C(pair, mut fields) = result.remove(0) else {
        panic!("expected error pair")
    };
    assert_eq!(pair, "Pair");
    let detail = fields.pop().unwrap();
    let sources = fields.pop().unwrap();
    let Node::V(files) = sources else {
        panic!("expected preserved source map")
    };
    assert_eq!(files.len(), source_texts.len());
    for (id, (file, text)) in files.iter().zip(source_texts).enumerate() {
        let Node::C(_, pair) = file else {
            panic!("expected source entry")
        };
        assert_eq!(pair[0], Node::I(id as i64));
        let Node::C(_, fields) = &pair[1] else {
            panic!("expected SourceFile")
        };
        assert_eq!(fields[2], text.canon());
    }
    let Node::C(_, detail) = detail else {
        panic!("expected diagnostic pair")
    };
    assert_eq!(
        detail[0],
        c(
            "Diagnostic",
            vec![expected.span.canon(), expected.message.canon()]
        )
    );
    let Node::S(rendered) = &detail[1] else {
        panic!("expected rendered diagnostic")
    };
    assert!(rendered.contains(reason));
    assert!(
        rendered.contains('\n') && rendered.contains('^'),
        "{rendered}"
    );
    assert!(
        !rendered.starts_with("file "),
        "missing source context: {rendered}"
    );
}
#[test]
fn s3_n2_source_errors_preserve_spans_and_sources() {
    let _time = Timing::new("source diagnostics");
    for (body, reason) in [
        ("(import missing)", "use file loader"),
        ("(define-type A A) (define-type A B)", "duplicate type name"),
        (
            "(define-type A C) (define-type B C)",
            "duplicate constructor name",
        ),
        ("(define a 1) (define a 2)", "duplicate definition"),
        (
            "(define-record A [x : Int]) (define a-x 1)",
            "duplicate definition a-x",
        ),
        (
            "(define-record A [x : Int]) (define a-with-x 1)",
            "duplicate definition a-with-x",
        ),
        ("(export missing)", "unknown export missing"),
        (
            "(define a b) (define b a)",
            "recursive cycle contains non-function",
        ),
        ("(define a a)", "recursive cycle contains non-function"),
        (
            "(define-type A (A Unknown))",
            "unknown type or unbound type variable",
        ),
        ("(define-type A (A Option))", "expects 1 arguments"),
        (
            "(define-type (A a) (A (a Int)))",
            "type variable cannot be applied",
        ),
        (
            "(define-type A (A (Int Bool)))",
            "primitive type takes no arguments",
        ),
        (
            "(define-type A (A Vec))",
            "collection type expects one argument",
        ),
    ] {
        let source = format!("(module test) {body}");
        let expected = resolve::resolve_source(&source).unwrap_err();
        assert_error(
            resolver().call("source", std::slice::from_ref(&source)),
            expected,
            reason,
            &[source],
        );
    }
}
#[test]
fn s3_n2_loader_errors_preserve_multifile_context() {
    let _time = Timing::new("loader diagnostics");
    for (entry, sub, reason, source_count) in [
        (
            "(import a.b)",
            "(module a.b) (import entry)",
            "module import cycle through entry",
            2,
        ),
        (
            "(import missing)",
            "(module a.b)",
            "module file not found",
            1,
        ),
        (
            "(import a.b)",
            "(module wrong)",
            "expected module a.b, found wrong",
            2,
        ),
        (
            "(import a.b)",
            "(module a.b) (define x)",
            "incomplete definition",
            2,
        ),
        (
            "(import a.b [hidden])",
            "(module a.b) (export shown) (define shown 1) (define hidden 2)",
            "item hidden is not exported",
            2,
        ),
        (
            "(import a.b [x]) (import a.b [x])",
            "(module a.b) (define x 1)",
            "selective import collision: x",
            2,
        ),
        (
            "(import a.b [X]) (import a.b [X])",
            "(module a.b) (define-type X X)",
            "selective import collision",
            2,
        ),
        (
            "(import a.b) (import a.b)",
            "(module a.b) (define x 1)",
            "import name collision",
            2,
        ),
        (
            "(import a.b as alias) (import a.b as alias)",
            "(module a.b) (define x 1)",
            "import name collision",
            2,
        ),
        (
            "(import a.b [X]) (define-type X Y)",
            "(module a.b) (define-type X X)",
            "duplicate type name",
            2,
        ),
        (
            "(import a.b [X]) (define-type Y X)",
            "(module a.b) (define-type X X)",
            "duplicate constructor name",
            2,
        ),
        (
            "(import a.b [x]) (define x 2)",
            "(module a.b) (define x 1)",
            "duplicate definition x",
            2,
        ),
    ] {
        let temp = Temp::new();
        let source = format!("(module entry) {entry}");
        let path = temp.write("entry.gneiss", &source);
        temp.write("a/b.gneiss", sub);
        let expected = resolve::load_with_roots(&path, std::slice::from_ref(&temp.0)).unwrap_err();
        let actual = resolver().call(
            "load",
            &[
                path.to_string_lossy().into_owned(),
                temp.0.to_string_lossy().into_owned(),
            ],
        );
        let mut texts = vec![source];
        if source_count == 2 {
            texts.push(sub.into());
        }
        assert_error(actual, expected, reason, &texts);
    }
}
// Keep each entry context: file IDs/order and entry-derived roots differ even
// when dependencies overlap. Separate cases expose their cost and allow libtest
// to schedule them; this does not reduce the differential corpus.
mod library_entries {
    use super::*;

    macro_rules! entries {
        ($($name:ident => $path:literal),+ $(,)?) => {
            const PATHS: &[&str] = &[$($path),+];
            $(#[test]
            fn $name() {
                let _time = Timing::new(concat!("resolve ", $path));
                assert_load(&root().join($path), &[root().join("compiler"), root().join("tools"), root().join("stdlib")]);
            })+
        };
    }
    entries! {
        char => "stdlib/gneiss/char.gneiss",
        fmt => "tools/gneiss/fmt.gneiss",
        fmt_cli => "tools/gneiss/fmt-cli.gneiss",
        list => "stdlib/gneiss/list.gneiss",
        option => "stdlib/gneiss/option.gneiss",
        int => "stdlib/gneiss/int.gneiss",
        pair => "stdlib/gneiss/pair.gneiss",
        ord => "stdlib/gneiss/ord.gneiss",
        reader => "tools/gneiss/reader.gneiss",
        result => "stdlib/gneiss/result.gneiss",
        span => "tools/gneiss/span.gneiss",
        str => "stdlib/gneiss/str.gneiss",
        bytes => "stdlib/gneiss/bytes.gneiss",
        vec => "stdlib/gneiss/vec.gneiss",
        int_map => "stdlib/gneiss/int-map.gneiss",
        str_map => "stdlib/gneiss/str-map.gneiss",
        int_set => "stdlib/gneiss/int-set.gneiss",
        str_set => "stdlib/gneiss/str-set.gneiss",
        queue => "stdlib/gneiss/queue.gneiss",
        map => "stdlib/gneiss/map.gneiss",
        set => "stdlib/gneiss/set.gneiss",
        heap => "stdlib/gneiss/heap.gneiss",
        compiler_ast => "compiler/gneiss/compiler/ast.gneiss",
        compiler_cli => "compiler/gneiss/compiler/cli.gneiss",
        compiler_core => "compiler/gneiss/compiler/core.gneiss",
        compiler_diag => "compiler/gneiss/compiler/diag.gneiss",
        compiler_service => "compiler/gneiss/compiler/service.gneiss",
        compiler_exhaust => "compiler/gneiss/compiler/exhaust.gneiss",
        compiler_hash => "compiler/gneiss/compiler/hash.gneiss",
        compiler_infer => "compiler/gneiss/compiler/infer.gneiss",
        compiler_parser => "compiler/gneiss/compiler/parser.gneiss",
        compiler_expand => "compiler/gneiss/compiler/expand.gneiss",
        compiler_prims => "compiler/gneiss/compiler/prims.gneiss",
        compiler_resolve => "compiler/gneiss/compiler/resolve.gneiss",
        compiler_sexp => "compiler/gneiss/compiler/sexp.gneiss",
        compiler_syntax => "compiler/gneiss/compiler/syntax.gneiss",
        compiler_uf => "compiler/gneiss/compiler/uf.gneiss",
        compiler_core_finish => "compiler/gneiss/compiler/core_finish.gneiss",
        compiler_definition_groups => "compiler/gneiss/compiler/definition_groups.gneiss",
        compiler_derive => "compiler/gneiss/compiler/derive.gneiss",
        compiler_elaborators => "compiler/gneiss/compiler/elaborators.gneiss",
        compiler_prelude_source => "compiler/gneiss/compiler/prelude_source.gneiss",
        compiler_records => "compiler/gneiss/compiler/records.gneiss",
        compiler_scc => "compiler/gneiss/compiler/scc.gneiss",
        compiler_suggest => "compiler/gneiss/compiler/suggest.gneiss",
        compiler_type_format => "compiler/gneiss/compiler/type_format.gneiss",
        compiler_module_alloc => "compiler/gneiss/compiler/module_alloc.gneiss",
        compiler_module_dependencies => "compiler/gneiss/compiler/module_dependencies.gneiss",
        compiler_module_identity => "compiler/gneiss/compiler/module_identity.gneiss",
        compiler_module_rewrite => "compiler/gneiss/compiler/module_rewrite.gneiss",
        compiler_module_sig => "compiler/gneiss/compiler/module_sig.gneiss",
        compiler_modules => "compiler/gneiss/compiler/modules.gneiss",
        compiler_module_capability => "compiler/gneiss/compiler/module_capability.gneiss",
        compiler_module_checks => "compiler/gneiss/compiler/module_checks.gneiss",
        compiler_module_functor => "compiler/gneiss/compiler/module_functor.gneiss",
        compiler_module_instances => "compiler/gneiss/compiler/module_instances.gneiss",
        compiler_module_interfaces => "compiler/gneiss/compiler/module_interfaces.gneiss",
        compiler_builtin_instances => "compiler/gneiss/compiler/builtin_instances.gneiss",
        compiler_resolve_struct => "compiler/gneiss/compiler/resolve_struct.gneiss",
    }

    #[test]
    fn every_library_entry_has_a_case() {
        let mut actual = ["stdlib", "tools", "compiler"]
            .into_iter()
            .flat_map(|tier| library::stage0_sources(&root().join(tier).join("gneiss")))
            .collect::<Vec<_>>();
        actual.sort();
        let mut expected: Vec<_> = PATHS.iter().map(|path| root().join(path)).collect();
        expected.sort();
        assert_eq!(
            actual, expected,
            "update library_entries for the changed corpus"
        );
    }
}
#[test]
fn s3_p3_scc_matches_every_graph_up_to_three_vertices() {
    let _time = Timing::new("exhaustive small SCCs");
    let h = Harness::new(
        r#"(module test)
(import gneiss.compiler.resolve as r)
(import gneiss.vec as vec)
(define (scc bits)
 (define (row i)
  (vec.filter (fn [j] (int= (str-byte-at (+ (* i 3) j) bits) 49)) [0 1 2]))
 (r.scc (vec.map row [0 1 2])))"#,
    );
    let mut vm = Vm::new(h.program.clone());
    vm.initialize().unwrap();
    let function = vm.global(&DefId("test.scc".into())).unwrap();
    for bits in 0..512 {
        let graph = (0..3)
            .map(|i| {
                (0..3)
                    .filter(|j| bits & (1 << (i * 3 + j)) != 0)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let input = (0..9)
            .map(|i| if bits & (1 << i) != 0 { '1' } else { '0' })
            .collect::<String>();
        let expected = Node::V(
            resolve::scc(&graph)
                .iter()
                .map(|g| Node::V(g.iter().map(|i| Node::I(*i as i64)).collect()))
                .collect(),
        );
        let argument = vm.string(input);
        let result = vm.call(function, argument).unwrap();
        assert_eq!(h.node(&vm, result), expected, "{graph:?}");
    }
}
#[test]
fn s3_p3_bare_entry_filename_and_cli_root_order() {
    let _time = Timing::new("bare entry and root ordering");
    struct Entry(PathBuf);
    impl Drop for Entry {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let entry = Entry(PathBuf::from(format!(
        "stage3-resolve-{}-{}.gneiss",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    let temp = Temp::new();
    fs::write(&entry.0, "(module entry) (import fixture.value [Item])").unwrap();
    temp.write(
        "first/fixture/value.gneiss",
        "(module fixture.value) (define-record Item [first : Int])",
    );
    temp.write(
        "second/fixture/value.gneiss",
        "(module fixture.value) (define-record Item [second : Bool])",
    );
    assert_load(&entry.0, &[temp.0.join("first"), temp.0.join("second")]);
    assert_load(&entry.0, &[temp.0.join("second/"), temp.0.join("first")]);
}

#[test]
fn s3_p3_deep_traversals_keep_bounded_vm_frames() {
    let _time = Timing::new("bounded resolver frames");
    let h = Harness::new(
        r#"(module test)
(import gneiss.compiler.resolve as r)
(import gneiss.compiler.ast as a)
(import gneiss.compiler.core as c)
(define (deep-type n ty)
 (if (int= n 0) ty (deep-type (- n 1) (a.Type (a.TypeFun ty (a.Type (a.TypeName "Int") c.empty-span)) c.empty-span))))
(define (deep-expr n expr)
 (if (int= n 0) expr (deep-expr (- n 1) (a.Expr (a.ExprApp expr (a.Expr (a.ExprLit (c.LitInt 1)) c.empty-span)) c.empty-span))))
(define (type-depth n ty)
 (match ty [(c.TyFun child _) (type-depth (+ n 1) child)] [_ n]))
(define (main args)
 (let [depth 500
       ty (deep-type depth (a.Type (a.TypeName "Int") c.empty-span))
       graph (vec-from-fn depth (fn [i] (if (int= i 0) [] [(- i 1)])))
       expr (deep-expr depth (a.Expr (a.ExprVar "dependency") c.empty-span))
       defs [(a.Definition "user" None expr c.empty-span None)
             (a.Definition "dependency" None (a.Expr (a.ExprLit (c.LitInt 0)) c.empty-span) c.empty-span None)]]
  (match (r.resolve-type ty str-map-empty str-map-empty)
   [(Ok result) (if (int= (type-depth 0 result) depth) () (panic "deep type changed"))]
   [(Err _) (panic "deep type failed")])
  (if (int= (vec-len (r.scc graph)) depth) () (panic "deep SCC changed"))
  (match (r.groups defs)
   [(Ok groups) (if (and (int= (vec-get 0 (vec-get 0 groups)) 1) (int= (vec-get 0 (vec-get 1 groups)) 0)) () (panic "free variables changed"))]
   [(Err _) (panic "deep free variables failed")])
  0))"#,
    );
    let mut vm = Vm::new(h.program);
    assert_eq!(vm.run(&DefId("test.main".into()), &[]).unwrap(), 0);
    assert!(
        vm.max_frames <= 80,
        "resolver used {} frames",
        vm.max_frames
    );
}

#[test]
fn s3_p3_posix_path_helpers_match_entry_root_boundaries() {
    for path in [
        "foo.gneiss",
        "a/foo.gneiss",
        "/a/foo.gneiss",
        "./foo.gneiss",
        "a//foo.gneiss",
        "a/./foo.gneiss",
        "a/b/",
        "a/b/.",
    ] {
        let expected = Path::new(path)
            .parent()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(
            resolver().call("parent", &[path.into()]),
            expected.canon(),
            "{path}"
        );
    }
    for (base, expected) in [
        ("", "a/b.gneiss"),
        ("/", "/a/b.gneiss"),
        ("root", "root/a/b.gneiss"),
        ("root///", "root/a/b.gneiss"),
    ] {
        assert_eq!(
            resolver().call("join", &[base.into(), "a/b.gneiss".into()]),
            expected.to_owned().canon()
        );
    }
}

#[test]
fn s3_n2_qualified_type_only_import_collision() {
    let temp = Temp::new();
    let entry = "(module entry) (import a as same) (import b as same)";
    let a = "(module a) (define-type X MakeA)";
    let b = "(module b) (define-type X MakeB)";
    let path = temp.write("entry.gneiss", entry);
    temp.write("a.gneiss", a);
    temp.write("b.gneiss", b);
    let expected = resolve::load_with_roots(&path, std::slice::from_ref(&temp.0)).unwrap_err();
    let actual = resolver().call(
        "load",
        &[
            path.to_string_lossy().into_owned(),
            temp.0.to_string_lossy().into_owned(),
        ],
    );
    assert_error(
        actual,
        expected,
        "import type collision",
        &[entry.into(), a.into(), b.into()],
    );
}

#[test]
fn builtin_type_shadowing_has_exact_name_spans_in_both_frontends() {
    for name in [
        "Int", "Bool", "Unit", "Char", "String", "Bytes", "Vec", "IntMap", "StrMap",
    ] {
        for declaration in [
            format!("(define-type {name} C)"),
            format!("(define-record ({name} a) [value : a])"),
        ] {
            let source = format!("(module test) {declaration}");
            let expected = resolve::resolve_source(&source).unwrap_err();
            let start = source.find(name).unwrap();
            assert_eq!(
                expected.span,
                gneiss::span::Span::new(0, start, start + name.len())
            );
            assert_error(
                resolver().call("source", std::slice::from_ref(&source)),
                expected,
                &format!("cannot redefine built-in type '{name}'"),
                &[source],
            );
        }
    }
}

#[test]
fn in_memory_project_resolution_matches_seed_order_and_spans() {
    for (first, second) in [
        (
            "(module client) (import dep [answer]) (define x answer)",
            "(module dep) (decl answer : Int) (define answer 42)",
        ),
        (
            "(module z) (define main true)",
            "(module a) (define main false)",
        ),
    ] {
        let sources = BTreeMap::from([
            ("a.gneiss".to_owned(), first.to_owned()),
            ("z.gneiss".to_owned(), second.to_owned()),
        ]);
        let mut seed = resolve::resolve_sources(&sources).unwrap();
        prelude::curate(&mut seed);
        assert_nodes(
            &resolver().call("sources", &[first.into(), second.into()]),
            &c("Ok", vec![seed.canon()]),
            "in-memory project",
        );
    }
}

#[test]
fn in_memory_project_errors_match_seed_reason_and_exact_span() {
    for (first, second, reason) in [
        (
            "(module a) (import absent as x)",
            "(module z)",
            "module not found: absent",
        ),
        (
            "(module a) (import z as z)",
            "(module z) (import a as a)",
            "module import cycle",
        ),
        ("(module a)", "(module a)", "duplicate module"),
        (
            "(module a)",
            "(module z) (define value)",
            "incomplete definition",
        ),
    ] {
        let sources = BTreeMap::from([
            ("a.gneiss".to_owned(), first.to_owned()),
            ("z.gneiss".to_owned(), second.to_owned()),
        ]);
        let error = resolve::resolve_sources(&sources).unwrap_err();
        assert!(error.message.contains(reason), "{error}");
        assert_nodes(
            &resolver().call("sources-error", &[first.into(), second.into()]),
            &c(
                "Diagnostic",
                vec![error.span.canon(), error.message.canon()],
            ),
            "in-memory error",
        );
    }
}

#[test]
fn static_module_file_cycle_preserves_entry_dfs_and_related_origins() {
    let temp = Temp::new();
    let entry_source = "(module z)\n(import a as a)\n(define-struct Z)";
    let dependency_source = "(module a)\n; λ\n(import z as z)";
    let entry = temp.write("z.gneiss", entry_source);
    temp.write("a.gneiss", dependency_source);
    let actual = resolver().call(
        "load-rich",
        &[
            entry.to_str().unwrap().into(),
            temp.0.to_str().unwrap().into(),
        ],
    );
    let Node::C(tag, fields) = actual else {
        panic!("expected rich diagnostic")
    };
    assert_eq!(tag, "RichDiagnostic");
    assert_eq!(fields[1], Node::S("cyclic module dependency".into()));
    let start = dependency_source.find("z as z").unwrap();
    assert_eq!(fields[0], Span::new(1, start, start + 1).canon());
    let Node::V(notes) = &fields[4] else {
        panic!("expected notes")
    };
    for (file, source, header) in [
        (0, entry_source, "(module z)"),
        (1, dependency_source, "(module a)"),
    ] {
        let start = source.find(header).unwrap();
        let expected = Span::new(file, start, start + header.len()).canon();
        assert!(
            notes.iter().any(|note| matches!(note, Node::C(name, fields)
            if name == "SecondarySpan" && fields[0] == expected)),
            "missing {header}: {notes:?}"
        );
    }
}
