//! Phase 1a Pillar 1: interface-hash early cutoff.
//!
//! Every case drives the real self-hosted compiler service through
//! `handle-project-cached`: base project (cold), an edited project (warm, using
//! the base cache), the same edit again (warm cache), and a fresh cold compile.
//! Reuse is asserted structurally from the additive `recheck` response field while
//! warm and cold Core are compared by parsing and verifying both programs.

use gneiss::{
    core::{ir::*, sexp, verify},
    resolve,
    types::infer,
    vm::{bytecode::Program, compile, vm::Vm},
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
            "gneiss-fast-recheck-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, source: &str) -> PathBuf {
        let path = self.0.join(name);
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

const HARNESS: &str = r#"
(module recheck_harness)
(import gneiss.compiler.service as service)
(import gneiss.vec as vec)

(define (emit text)
  (io-println "@@@BEGIN@@@")
  (io-println text)
  (io-println "@@@END@@@"))

(define (run base mid final)
  (let [(Pair r1 c1) (service.handle-project-cached None base)
        (Pair r2 c2) (service.handle-project-cached c1 mid)
        c (match c2 [None c1] [(Some cache) (Some cache)])
        (Pair r3 _) (service.handle-project-cached c final)
        (Pair r4 _) (service.handle-project-cached None final)]
    (emit r1)
    (emit r2)
    (emit r3)
    (emit r4)
    0))

(define (main args)
  (run (vec-get 0 args) (vec-get 1 args) (vec-get 2 args)))
"#;

fn harness() -> &'static Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let temp = Temp::new();
        let path = temp.write("harness.gneiss", HARNESS);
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
        compile::compile(&core).unwrap()
    })
}

/// Run base, then `mid` against the base cache, then `final` against the
/// last-good cache, and finally `final` cold. Returns the four response texts in
/// that order (`cold`, `warm`, `again`, `fresh`).
fn run_sequence(base: &str, mid: &str, final_request: &str) -> Vec<String> {
    let mut vm = Vm::new(harness().clone());
    let exit = vm
        .run(
            &DefId("recheck_harness.main".into()),
            &[base.to_owned(), mid.to_owned(), final_request.to_owned()],
        )
        .unwrap();
    assert_eq!(exit, 0, "{}", vm.stderr);
    let mut results = Vec::new();
    let mut current: Option<String> = None;
    for line in vm.stdout.lines() {
        match line {
            "@@@BEGIN@@@" => current = Some(String::new()),
            "@@@END@@@" => {
                results.push(current.take().unwrap());
            }
            _ => {
                if let Some(text) = current.as_mut() {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(line);
                }
            }
        }
    }
    assert_eq!(results.len(), 4, "{}", vm.stdout);
    results
}

fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn request(entry: &str, sources: &[(&str, &str)]) -> String {
    let mut out = format!("(compile-project (entry {}) (sources (", quote(entry));
    for (index, (path, text)) in sources.iter().enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(&format!("({} {})", quote(path), quote(text)));
    }
    out.push_str(")))");
    out
}

type Node = gneiss::syntax::lexer::Sexp;

fn list(node: &Node) -> &[Node] {
    match &node.kind {
        gneiss::syntax::lexer::SexpKind::List(_, children) => children,
        _ => panic!("expected list: {node:?}"),
    }
}
fn head(node: &Node) -> Option<&str> {
    match &node.kind {
        gneiss::syntax::lexer::SexpKind::List(_, children) => {
            children.first().and_then(|node| node.atom())
        }
        gneiss::syntax::lexer::SexpKind::Atom(text) => Some(text),
        _ => None,
    }
}
fn tag<'a>(node: &'a Node, name: &str) -> &'a Node {
    list(node)
        .iter()
        .find(|item| head(item) == Some(name))
        .unwrap_or_else(|| panic!("missing tag {name}: {node:?}"))
}
fn field<'a>(node: &'a Node, name: &str) -> &'a Node {
    list(node)
        .iter()
        .skip(1)
        .find_map(|item| {
            let children = list(item);
            if children.is_empty() {
                None
            } else {
                (children[0].atom() == Some(name)).then(|| &children[1])
            }
        })
        .unwrap_or_else(|| panic!("missing {name}: {node:?}"))
}
fn parse_response(text: &str) -> Node {
    let forms = gneiss::syntax::lexer::read(0, text).unwrap();
    assert_eq!(forms.len(), 1, "{text}");
    forms.into_iter().next().unwrap()
}
fn ok(text: &str) -> Node {
    let node = parse_response(text);
    assert_eq!(head(&node), Some("ok"), "{text}");
    node
}
fn text(node: &Node) -> String {
    match &node.kind {
        gneiss::syntax::lexer::SexpKind::Atom(text) => text.clone(),
        gneiss::syntax::lexer::SexpKind::Lit(Literal::String(text)) => text.clone(),
        gneiss::syntax::lexer::SexpKind::Lit(Literal::Int(n)) => n.to_string(),
        _ => panic!("expected text: {node:?}"),
    }
}
fn integer(node: &Node) -> usize {
    match &node.kind {
        gneiss::syntax::lexer::SexpKind::Lit(Literal::Int(n)) => *n as usize,
        gneiss::syntax::lexer::SexpKind::Atom(text) => text.parse().unwrap(),
        _ => panic!("expected integer: {node:?}"),
    }
}
fn strings(node: &Node) -> Vec<String> {
    list(node).iter().map(text).collect()
}
fn names(node: &Node, which: &str) -> Vec<String> {
    strings(field(tag(node, "recheck"), which))
}
fn interfaces(node: &Node) -> BTreeMap<String, String> {
    list(field(tag(node, "recheck"), "interfaces"))
        .iter()
        .map(|entry| {
            let pair = list(entry);
            (text(&pair[0]), text(&pair[1]))
        })
        .collect()
}
fn core(text: &str) -> CoreProgram {
    let node = ok(text);
    let core_node = field(&node, "core");
    let raw = &text[core_node.span.start as usize..core_node.span.end as usize];
    let program = sexp::parse_core(0, raw).unwrap();
    verify::verify(&program).unwrap();
    program
}

const A_BASE: &str = "(module app.a) (export double) (decl double : Int -> Int) \
                       (define (double x) (+ x x))";
const A_BODY_EDIT: &str = "(module app.a) (export double) (decl double : Int -> Int) \
                           (define (double x) (+ x (+ x 0)))";
const B: &str = "(module app.b) (import app.a) (export quadruple) \
                 (decl quadruple : Int -> Int) \
                 (define (quadruple x) (app.a.double (app.a.double x)))";

#[test]
fn fr_p1_body_edit_preserves_interface_and_reuses_consumer() {
    let base = request("app.b", &[("app/a.gneiss", A_BASE), ("app/b.gneiss", B)]);
    let edited = request(
        "app.b",
        &[("app/a.gneiss", A_BODY_EDIT), ("app/b.gneiss", B)],
    );
    let results = run_sequence(&base, &edited, &edited);

    let cold = ok(&results[0]);
    assert!(names(&cold, "reused").is_empty());
    assert_eq!(names(&cold, "compiled"), ["app.a", "app.b"]);

    let warm = ok(&results[1]);
    assert_eq!(names(&warm, "compiled"), ["app.a"]);
    assert_eq!(names(&warm, "reused"), ["app.b"]);
    assert_eq!(
        interfaces(&warm).get("app.a"),
        interfaces(&cold).get("app.a"),
        "a body-only edit must leave the exported interface unchanged"
    );
    assert_eq!(
        interfaces(&warm).get("app.b"),
        interfaces(&cold).get("app.b")
    );

    let fresh = ok(&results[3]);
    assert!(names(&fresh, "reused").is_empty());
    assert_eq!(
        core(&results[1]),
        core(&results[3]),
        "warm early-cutoff Core must equal a cold compile"
    );
}

const CHAIN_A_BASE: &str =
    "(module app.a) (export value) (decl value : Int -> Int) (define (value x) (+ x 1))";
const CHAIN_A_BODY_EDIT: &str =
    "(module app.a) (export value) (decl value : Int -> Int) (define (value x) (+ 1 x))";
const CHAIN_B: &str = "(module app.b) (import app.a) (export twice) \
                       (decl twice : Int -> Int) (define (twice x) (app.a.value (app.a.value x)))";
const CHAIN_C: &str = "(module app.c) (import app.b) (export run) \
                       (decl run : Int -> Int) (define (run x) (app.b.twice (app.b.twice x)))";
const CHAIN_D: &str =
    "(module app.d) (export other) (decl other : Int -> Int) (define (other x) (- x 1))";

#[test]
fn fr_p2_chain_and_unrelated_module_skip_recompilation() {
    let sources_base = [
        ("app/a.gneiss", CHAIN_A_BASE),
        ("app/b.gneiss", CHAIN_B),
        ("app/c.gneiss", CHAIN_C),
        ("app/d.gneiss", CHAIN_D),
    ];
    let sources_edit = [
        ("app/a.gneiss", CHAIN_A_BODY_EDIT),
        ("app/b.gneiss", CHAIN_B),
        ("app/c.gneiss", CHAIN_C),
        ("app/d.gneiss", CHAIN_D),
    ];
    let base = request("app.c", &sources_base);
    let edited = request("app.c", &sources_edit);
    let results = run_sequence(&base, &edited, &edited);

    let cold = ok(&results[0]);
    assert_eq!(
        names(&cold, "compiled"),
        ["app.a", "app.b", "app.c", "app.d"]
    );

    let warm = ok(&results[1]);
    assert_eq!(names(&warm, "compiled"), ["app.a"]);
    assert_eq!(names(&warm, "reused"), ["app.b", "app.c", "app.d"]);
    assert_eq!(
        interfaces(&warm).get("app.a"),
        interfaces(&cold).get("app.a")
    );

    assert_eq!(core(&results[1]), core(&results[3]));
}

const ORD_BASE: &str = "(module app.ord) (export Ord IntOrd) \
    (define-sig Ord (type T) (decl compare : T -> T -> Int)) \
    (define-struct IntOrd (type T = Int) (decl compare : T -> T -> Int) \
      (define (compare x y) (- x y)))";
const ORD_BODY_EDIT: &str = "(module app.ord) (export Ord IntOrd) \
    (define-sig Ord (type T) (decl compare : T -> T -> Int)) \
    (define-struct IntOrd (type T = Int) (decl compare : T -> T -> Int) \
      (define (compare x y) (- y x)))";
const MAP: &str = "(module app.map) (import app.ord as ord) (export MakeMap IntMap) \
    (define-functor (MakeMap [K : ord.Ord]) \
      (type Key = K.T) \
      (define-type (Map v) Empty (Entry Key v (Map v))) \
      (decl empty : Map v) \
      (define empty Empty) \
      (decl singleton : Key -> v -> Map v) \
      (define (singleton key value) (Entry key value Empty))) \
    (define-struct IntMap (MakeMap ord.IntOrd))";

#[test]
fn fr_p3_static_functor_consumer_hits_early_cutoff() {
    let base = request(
        "app.map",
        &[("app/ord.gneiss", ORD_BASE), ("app/map.gneiss", MAP)],
    );
    let edited = request(
        "app.map",
        &[("app/ord.gneiss", ORD_BODY_EDIT), ("app/map.gneiss", MAP)],
    );
    let results = run_sequence(&base, &edited, &edited);

    let cold = ok(&results[0]);
    assert_eq!(interfaces(&cold).len(), 2);
    let warm = ok(&results[1]);
    assert_eq!(names(&warm, "compiled"), ["app.ord"]);
    assert_eq!(names(&warm, "reused"), ["app.map"]);
    assert_eq!(
        interfaces(&warm).get("app.ord"),
        interfaces(&cold).get("app.ord")
    );
    assert_eq!(
        interfaces(&warm).get("app.map"),
        interfaces(&cold).get("app.map")
    );

    assert_eq!(core(&results[1]), core(&results[3]));
}

const FLAG_BASE: &str = "(module app.a) (export Flag code) \
    (define-type Flag Off On) (decl code : Flag -> Int) (define (code f) 0)";
const FLAG_LAYOUT_EDIT: &str = "(module app.a) (export Flag code) \
    (define-type Flag Off On Extra) (decl code : Flag -> Int) (define (code f) 0)";
const FLAG_CONSUMER: &str = "(module app.b) (import app.a) (export run) \
    (decl run : Int) (define run (app.a.code app.a.Off))";

#[test]
fn fr_n1_nominal_layout_change_busts_interface_and_recompiles() {
    let base = request(
        "app.b",
        &[("app/a.gneiss", FLAG_BASE), ("app/b.gneiss", FLAG_CONSUMER)],
    );
    let edited = request(
        "app.b",
        &[
            ("app/a.gneiss", FLAG_LAYOUT_EDIT),
            ("app/b.gneiss", FLAG_CONSUMER),
        ],
    );
    let results = run_sequence(&base, &edited, &edited);

    let cold = ok(&results[0]);
    let warm = ok(&results[1]);
    assert_ne!(
        interfaces(&warm).get("app.a"),
        interfaces(&cold).get("app.a"),
        "a nominal layout change must bust the interface hash"
    );
    assert!(names(&warm, "reused").is_empty());
    assert_eq!(names(&warm, "compiled"), ["app.a", "app.b"]);
    assert_eq!(core(&results[1]), core(&results[3]));
}

const MACRO_A_BASE: &str = "(module app.a) (export plus-one) \
    (define-syntax plus-one (syntax-rules [] [(plus-one x) (bump x)])) \
    (define (bump x) (+ x 0))";
const MACRO_A_BODY_EDIT: &str = "(module app.a) (export plus-one) \
    (define-syntax plus-one (syntax-rules [] [(plus-one x) (bump x)])) \
    (define (bump x) (+ x 1))";
const MACRO_CONSUMER: &str = "(module app.b) (import app.a) (export run) \
    (decl run : Int) (define run (app.a.plus-one 1))";

#[test]
fn fr_n1_private_helper_captured_by_exported_macro_busts_interface() {
    let base = request(
        "app.b",
        &[
            ("app/a.gneiss", MACRO_A_BASE),
            ("app/b.gneiss", MACRO_CONSUMER),
        ],
    );
    let edited = request(
        "app.b",
        &[
            ("app/a.gneiss", MACRO_A_BODY_EDIT),
            ("app/b.gneiss", MACRO_CONSUMER),
        ],
    );
    let results = run_sequence(&base, &edited, &edited);

    let cold = ok(&results[0]);
    let warm = ok(&results[1]);
    assert_ne!(
        interfaces(&warm).get("app.a"),
        interfaces(&cold).get("app.a"),
        "a private helper captured by an exported macro must bust the interface"
    );
    assert_eq!(names(&warm, "compiled"), ["app.a", "app.b"]);
    assert_eq!(core(&results[1]), core(&results[3]));
}

const UNANNOTATED_A_BASE: &str = "(module app.a) (export f) \
    (define (h x) x) (define (f x) (h x))";
const UNANNOTATED_A_EDIT: &str = "(module app.a) (export f) \
    (define (h x) (+ x 1)) (define (f x) (h x))";
const UNANNOTATED_CONSUMER: &str = "(module app.b) (import app.a) (export run) \
    (decl run : Int) (define run (app.a.f 1))";

#[test]
fn fr_n3_unannotated_export_private_helper_busts_interface() {
    // B3: `f` is an unannotated export whose inferred scheme depends on the
    // private helper `h`. Changing `h` from `x` to `(+ x 1)` narrows `f` from
    // `a -> a` to `Int -> Int`, so the interface must bust even though `f`'s own
    // source form is unchanged and the module exports no macro or functor.
    let base = request(
        "app.b",
        &[
            ("app/a.gneiss", UNANNOTATED_A_BASE),
            ("app/b.gneiss", UNANNOTATED_CONSUMER),
        ],
    );
    let edited = request(
        "app.b",
        &[
            ("app/a.gneiss", UNANNOTATED_A_EDIT),
            ("app/b.gneiss", UNANNOTATED_CONSUMER),
        ],
    );
    let results = run_sequence(&base, &edited, &edited);

    let cold = ok(&results[0]);
    let warm = ok(&results[1]);
    assert_ne!(
        interfaces(&warm).get("app.a"),
        interfaces(&cold).get("app.a"),
        "a private helper captured by an unannotated export must bust the interface"
    );
    assert_eq!(names(&warm, "compiled"), ["app.a", "app.b"]);
    assert_eq!(core(&results[1]), core(&results[3]));
}

const BAD_BODY: &str = "(module app.a) (export double) (decl double : Int -> Int) \
                        (define (double x) (+ x true))";

#[test]
fn fr_n2_failed_candidate_keeps_last_good_interface_and_cache() {
    let base = request("app.b", &[("app/a.gneiss", A_BASE), ("app/b.gneiss", B)]);
    let bad = request("app.b", &[("app/a.gneiss", BAD_BODY), ("app/b.gneiss", B)]);
    let good = request(
        "app.b",
        &[("app/a.gneiss", A_BODY_EDIT), ("app/b.gneiss", B)],
    );
    let results = run_sequence(&base, &bad, &good);

    let cold = ok(&results[0]);
    let failed = parse_response(&results[1]);
    assert_eq!(head(&failed), Some("err"), "{}", results[1]);
    assert!(
        results[1].contains("TYPE MISMATCH"),
        "expected an inference failure: {}",
        results[1]
    );
    // The failure span still points at the offending literal in the candidate.
    let diagnostic = list(&failed)[1].clone();
    let span = list(tag(&diagnostic, "span"));
    let start = integer(&span[2]);
    let end = integer(&span[3]);
    assert_eq!(&BAD_BODY[start..end], "true");

    // The next valid edit still uses the pre-failure cache: B is an early hit.
    let again = ok(&results[2]);
    assert_eq!(names(&again, "compiled"), ["app.a"]);
    assert_eq!(names(&again, "reused"), ["app.b"]);
    assert_eq!(
        interfaces(&again).get("app.a"),
        interfaces(&cold).get("app.a")
    );
    assert_eq!(core(&results[2]), core(&results[3]));
}
