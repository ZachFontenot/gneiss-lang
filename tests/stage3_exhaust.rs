//! Differential matrix tests: surface clauses are independently encoded as the
//! public Gneiss exhaust API, then compared with Rust inference's decision tree.
use gneiss::{
    core::{ir::*, sexp, verify},
    resolve,
    span::Span,
    syntax::{ast::*, parser},
    types::{infer, lower},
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

struct Timing(&'static str, Instant);
impl Drop for Timing {
    fn drop(&mut self) {
        eprintln!("{} total: {:?}", self.0, self.1.elapsed());
    }
}
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-exhaust-{}-{}",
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
fn inferred(source: &str) -> Result<CoreProgram, gneiss::diag::Diagnostic> {
    let temp = Temp::new();
    let resolved = resolve::load_with_roots(
        &temp.write(source),
        &[PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("lib")],
    )
    .unwrap();
    infer::infer(&resolved)
}
fn vec_code<T>(xs: &[T], encode: impl Fn(&T) -> String) -> String {
    format!("[{}]", xs.iter().map(encode).collect::<Vec<_>>().join(" "))
}
fn span(s: Span) -> String {
    format!("(s.Span {} {} {})", s.file_id, s.start, s.end)
}
fn ty(t: &CoreType) -> String {
    match t {
        CoreType::Prim(p) => format!("(c.TyPrim c.Prim{p:?})"),
        CoreType::Var(v) => format!("(c.TyVar {})", v.0),
        CoreType::Adt(id, args) => format!("(c.TyAdt \"{:016x}\" {})", id.0, vec_code(args, ty)),
        CoreType::Fun(a, b) => format!("(c.TyFun {} {})", ty(a), ty(b)),
        CoreType::Vec(a) => format!("(c.TyVec {})", ty(a)),
        CoreType::IntMap(a) => format!("(c.TyIntMap {})", ty(a)),
        CoreType::StrMap(a) => format!("(c.TyStrMap {})", ty(a)),
    }
}
fn lit(l: &Literal) -> String {
    match l {
        Literal::Int(n) => format!("(c.LitInt {n})"),
        Literal::Bool(b) => format!("(c.LitBool {b})"),
        Literal::Unit => "c.LitUnit".into(),
        Literal::Char(ch) => format!("(c.LitChar #\\u{{{:x}}})", *ch as u32),
        Literal::String(s) => format!("(c.LitString {s:?})"),
    }
}
fn ctor(id: CtorId) -> String {
    format!("(c.CtorId \"{:016x}\" {})", id.ty.0, id.tag)
}
fn expr(e: &CoreExpr) -> String {
    match e {
        CoreExpr::Lit { val, span: s } => format!("(c.Lit {} {})", lit(val), span(*s)),
        CoreExpr::Local {
            id,
            ty_args,
            span: s,
        } => format!("(c.Local {} {} {})", id.0, vec_code(ty_args, ty), span(*s)),
        CoreExpr::Lam {
            param,
            param_ty,
            body,
            span: s,
        } => format!(
            "(c.Lam {} {} {} {})",
            param.0,
            ty(param_ty),
            expr(body),
            span(*s)
        ),
        CoreExpr::Let {
            id,
            ty_params,
            val_ty,
            rhs,
            body,
            span: s,
        } => format!(
            "(c.Let {} {} {} {} {} {})",
            id.0,
            vec_code(ty_params, |v| v.0.to_string()),
            ty(val_ty),
            expr(rhs),
            expr(body),
            span(*s)
        ),
        _ => panic!("unexpected test expression {e:?}"),
    }
}
fn decl(d: &CoreTypeDecl) -> String {
    format!(
        "(c.CoreTypeDecl \"{:016x}\" {:?} {} {} {})",
        d.id.0,
        d.name,
        vec_code(&d.params, |v| v.0.to_string()),
        vec_code(&d.ctors, |c| format!(
            "(c.CoreCtorDecl {} {:?} {})",
            ctor(c.id),
            c.name,
            vec_code(&c.fields, ty)
        )),
        span(d.span)
    )
}
fn pat(
    p: &Pattern,
    t: &CoreType,
    types: &[CoreTypeDecl],
    next: &mut u32,
    bindings: &mut BTreeMap<String, (LocalId, CoreType)>,
) -> String {
    match &p.kind {
        PatternKind::Wild => "e.PatWild".into(),
        PatternKind::Lit(l) => format!("(e.PatLit {})", lit(l)),
        PatternKind::Bind(name, _) => {
            let id = LocalId(*next);
            *next += 1;
            bindings.insert(name.clone(), (id, t.clone()));
            format!("(e.PatBind {} {})", id.0, ty(t))
        }
        PatternKind::Ctor(name, ps) => {
            let CoreType::Adt(id, args) = t else {
                panic!("non-ADT pattern {name}")
            };
            let d = types.iter().find(|d| d.id == *id).unwrap();
            let c = d
                .ctors
                .iter()
                .find(|c| c.name.rsplit('.').next() == Some(name))
                .unwrap();
            let sub = d.params.iter().copied().zip(args.iter().cloned()).collect();
            let fields: Vec<_> = c
                .fields
                .iter()
                .map(|t| lower::substitute(t, &sub))
                .collect();
            let children = ps
                .iter()
                .zip(fields)
                .map(|(p, t)| pat(p, &t, types, next, bindings))
                .collect::<Vec<_>>();
            format!("(e.PatCtor {} [{}])", ctor(c.id), children.join(" "))
        }
    }
}
type ClauseRows = Vec<(Vec<Pattern>, Body, Span)>;
fn clauses(source: &str) -> (ClauseRows, Span, bool) {
    let module = parser::parse(0, source).unwrap();
    let f = module.defs.iter().find(|d| d.name == "f").unwrap();
    match &f.value.kind {
        ExprKind::MatchFn(cs) => (
            cs.iter()
                .map(|c| (c.patterns.clone(), c.body.clone(), c.span))
                .collect(),
            f.value.span,
            false,
        ),
        ExprKind::Fn(_, body) => {
            let e = &body.exprs[0];
            let ExprKind::Match(_, cs) = &e.kind else {
                panic!("expected match")
            };
            (
                cs.iter()
                    .map(|c| (vec![c.pattern.clone()], c.body.clone(), c.span))
                    .collect(),
                e.span,
                true,
            )
        }
        _ => panic!("expected patterned function"),
    }
}
struct Matrix {
    call: String,
    spans: String,
    wrap: String,
}
fn matrix(source: &str, oracle: &CoreProgram) -> Matrix {
    let f = oracle.defs.iter().find(|d| d.id.0 == "test.f").unwrap();
    let (rows, s, is_match) = clauses(source);
    let mut node = &f.body;
    let mut cols = vec![];
    let mut wrap = String::from("TREE");
    let mut shells = vec![];
    while let CoreExpr::Lam {
        param,
        param_ty,
        body,
        span: s,
    } = node
    {
        cols.push((
            CoreExpr::Local {
                id: *param,
                ty_args: vec![],
                span: *s,
            },
            param_ty.clone(),
        ));
        shells.push(format!(
            "(c.Lam {} {} TREE {})",
            param.0,
            ty(param_ty),
            span(*s)
        ));
        node = body;
    }
    if is_match {
        let CoreExpr::Let {
            id,
            val_ty,
            rhs,
            span: s,
            ..
        } = node
        else {
            panic!("match let")
        };
        cols = vec![(
            CoreExpr::Local {
                id: *id,
                ty_args: vec![],
                span: *s,
            },
            val_ty.clone(),
        )];
        shells.push(format!(
            "(c.Let {} [] {} {} TREE {})",
            id.0,
            ty(val_ty),
            expr(rhs),
            span(*s)
        ));
    }
    for shell in shells.into_iter().rev() {
        wrap = shell.replace("TREE", &wrap);
    }
    let mut next = cols
        .iter()
        .map(|(e, _)| match e {
            CoreExpr::Local { id, .. } => id.0 + 1,
            _ => unreachable!(),
        })
        .max()
        .unwrap();
    let encoded_rows = rows
        .iter()
        .enumerate()
        .map(|(index, (patterns, body, _))| {
            let mut bindings = BTreeMap::new();
            let pats = patterns
                .iter()
                .zip(&cols)
                .map(|(p, (_, t))| pat(p, t, &oracle.types, &mut next, &mut bindings))
                .collect::<Vec<_>>();
            let b = &body.exprs[0];
            let body = match &b.kind {
                ExprKind::Lit(val) => CoreExpr::Lit {
                    val: val.clone(),
                    span: b.span,
                },
                ExprKind::Var(name) => CoreExpr::Local {
                    id: bindings[name].0,
                    ty_args: vec![],
                    span: b.span,
                },
                _ => panic!("unsupported row body"),
            };
            format!("(e.Row [{}] {} {index} [])", pats.join(" "), expr(&body))
        })
        .collect::<Vec<_>>();
    let types = vec_code(&oracle.types, decl);
    let columns = vec_code(&cols, |(e, t)| format!("(e.Column {} {})", expr(e), ty(t)));
    Matrix {
        call:format!("(e.compile-checked (vec-fold (fn [m d] (str-map-insert (c.core-type-decl-id d) d m)) str-map-empty {types}) {next} {} (c.TyPrim c.PrimInt) {columns} [{}] SPANS)",span(s),encoded_rows.join(" ")),
        spans:vec_code(&rows,|(_,_,s)|span(*s)), wrap,
    }
}
struct Positive {
    source: String,
    oracle: CoreProgram,
    expected: Vec<i64>,
}
struct Negative {
    source: String,
    baseline: CoreProgram,
    error: gneiss::diag::Diagnostic,
}
struct Harness {
    program: Program,
    positives: Vec<Positive>,
    negatives: Vec<Negative>,
}
const IMPORTS: &str = r#"(module harness)
(import gneiss.compiler.exhaust as e)
(import gneiss.compiler.core as c)
(import gneiss.compiler.sexp as sexp)
(import gneiss.span as s)
(import gneiss.vec as vec)
(define (failure d)
 (let [(s.Diagnostic (s.Span file start end) message) d]
  (str-concat (int->str file) (str-concat ":" (str-concat (int->str start) (str-concat ":" (str-concat (int->str end) (str-concat ":" message))))))))
"#;
fn positive(prefix: &str, definition: &str, inputs: &[(&str, i64)]) -> Positive {
    let mut source = format!("(module test) {prefix} {definition}");
    for (i, (input, _)) in inputs.iter().enumerate() {
        source.push_str(&format!(" (define check{i} (f {input}))"));
    }
    let oracle = inferred(&source).unwrap_or_else(|e| panic!("{source}\n{e}"));
    verify::verify(&oracle).unwrap();
    Positive {
        source,
        oracle,
        expected: inputs.iter().map(|(_, n)| *n).collect(),
    }
}
fn positives() -> Vec<Positive> {
    vec![
        positive("", "(define (f x) (match x [true 11] [false 22]))", &[("true",11),("false",22)]),
        positive("", "(define-fn f [(()) 3])", &[("()",3)]),
        positive("", "(define (f x) (match x [9 1] [-2 2] [-9223372036854775808 3] [_ 4]))", &[("9",1),("-2",2),("-9223372036854775808",3),("100",4)]),
        positive("", "(define-fn f [(#\\λ) 1] [(#\\a) 2] [(#\\😀) 3] [(_) 4])", &[("#\\λ",1),("#\\a",2),("#\\😀",3),("#\\z",4)]),
        positive("", r#"(define (f x) (match x ["λ" 1] ["a" 2] ["😀" 3] ["" 4] [_ 5]))"#, &[(r#""λ""#,1),(r#""a""#,2),(r#""😀""#,3),(r#""""#,4),(r#""other""#,5)]),
        positive("", "(define-fn f [((Some true)) 1] [((Some false)) 2] [(None) 3])", &[("(Some true)",1),("(Some false)",2),("None",3)]),
        positive("", "(define-fn f [((Ok (Some true))) 1] [((Ok (Some false))) 2] [((Ok None)) 3] [((Err _)) 4])", &[("(Ok (Some true))",1),("(Ok (Some false))",2),("(Ok None)",3),("(Err 9)",4)]),
        positive("", "(define-fn f [((Some (Pair true (Some x)))) x] [((Some (Pair true None))) 2] [((Some (Pair false _))) 3] [(None) 4])", &[("(Some (Pair true (Some 17)))",17),("(Some (Pair true None))",2),("(Some (Pair false (Some 1)))",3),("(Some (Pair false None))",3),("None",4)]),
        positive("(define-type Shape Empty (One Int) (Two Bool Int))", "(define-fn f [(Empty) 1] [((One x)) x] [((Two true x)) x] [((Two false _)) 4])", &[("Empty",1),("(One 7)",7),("(Two true 8)",8),("(Two false 9)",4)]),
        positive("", "(define-fn f [(true (Some x)) x] [(false _) 2] [(true None) 3])", &[("true (Some 17)",17),("false (Some 5)",2),("false None",2),("true None",3)]),
        positive("(decl f : Pair Int Int -> Bool -> Int)", "(define-fn f [((Pair x y) false) x] [((Pair x y) true) y])", &[("(Pair 7 8) false",7),("(Pair 7 8) true",8)]),
        positive("", "(define-fn f [(9 true) 1] [(9 false) 2] [(-1 _) 3] [(_ _) 4])", &[("9 true",1),("9 false",2),("-1 true",3),("-1 false",3),("0 true",4),("0 false",4)]),
        positive("", "(define-fn f [(1 true) 7] [(x y) x])", &[("1 true",7),("1 false",1),("9 true",9),("9 false",9)]),
        positive("(decl f : Int -> Bool -> Int)", "(define-fn f [(x false) x] [(y true) y])", &[("7 false",7),("8 true",8)]),
    ]
}
fn negatives() -> Vec<Negative> {
    [
        ("Option Bool", "[((Some _)) 1]"),
        ("Option Bool", "[(None) 1]"),
        ("Bool", "[(true) 1]"),
        ("Bool", "[(false) 1]"),
        ("Int", "[(1) 1]"),
        ("Char", "[(#\\a) 1]"),
        ("String", r#"[("a") 1]"#),
        (
            "Pair (Option Bool) Bool",
            "[((Pair None _)) 1] [((Pair (Some true) true)) 2]",
        ),
        ("Int", "[(1) 1] [(1) 2] [(_) 3]"),
        ("Bool", "[(_) 1] [(true) 2]"),
        (
            "Option Bool",
            "[((Some true)) 1] [((Some false)) 2] [((Some _)) 3] [(None) 4]",
        ),
        ("Bool -> Bool", "[(true _) 1] [(false _) 2] [(_ true) 3]"),
    ]
    .into_iter()
    .map(|(t, rows)| {
        let source = format!("(module test) (decl f : {t} -> Int) (define-fn f {rows})");
        let baseline_source = format!(
            "(module test) (decl f : {t} -> Int) (define-fn f [({}) 0])",
            if t == "Bool -> Bool" { "_ _" } else { "_" }
        );
        let baseline = inferred(&baseline_source).unwrap();
        let error = inferred(&source).unwrap_err();
        assert!(
            error.message.contains("non-exhaustive patterns")
                || error.message.contains("unreachable pattern clause"),
            "{source}: {error}"
        );
        Negative {
            source,
            baseline,
            error,
        }
    })
    .collect()
}
fn harness() -> &'static Harness {
    static HARNESS: OnceLock<Harness> = OnceLock::new();
    HARNESS.get_or_init(|| {
        let positives=positives(); let negatives=negatives();
        let mut source=IMPORTS.to_string();
        for (i,p) in positives.iter().enumerate() {
            let m=matrix(&p.source,&p.oracle);
            let f=p.oracle.defs.iter().find(|d|d.id.0=="test.f").unwrap();
            let deps=vec_code(&f.deps,|d| match d {DepRef::Type{id}=>format!("(c.DepType \"{:016x}\")",id.0),_=>panic!("unexpected dependency")});
            let scheme=format!("(c.TypeScheme {} {})",vec_code(&f.scheme.vars,|v|v.0.to_string()),ty(&f.scheme.body));
            let definition=format!("(c.CoreDef \"test.f\" {scheme} {} {deps} {})",m.wrap.replace("TREE","tree"),span(f.span));
            source.push_str(&format!("\n(define (positive{i} ignored) (match {} [(Err d) (failure d)] [(Ok (Pair tree next)) (sexp.format-core (c.CoreProgram {} [{definition}]))]))",m.call.replace("SPANS",&m.spans),vec_code(&p.oracle.types,decl)));
        }
        for (i,n) in negatives.iter().enumerate() {
            let m=matrix(&n.source,&n.baseline);
            source.push_str(&format!("\n(define (negative{i} ignored) (match {} [(Err d) (failure d)] [(Ok _) \"unexpected success\"]))",m.call.replace("SPANS",&m.spans)));
        }
        source.push_str(DIRECT);
        let core=inferred(&source).unwrap_or_else(|e|panic!("harness: {e}"));
        verify::verify(&core).unwrap();
        Harness{program:compile::compile(&core).unwrap(),positives,negatives}
    })
}
fn call(name: &str) -> (String, usize) {
    let mut vm = Vm::new(harness().program.clone());
    vm.initialize().unwrap();
    let f = vm.global(&DefId(format!("harness.{name}"))).unwrap();
    let value = vm.call(f, Value::Unit).unwrap();
    let Value::Heap(id) = value else {
        panic!("expected string {value:?}")
    };
    let Object::String(text) = vm.heap.get(id) else {
        panic!("expected string")
    };
    (text.clone(), vm.max_frames)
}
#[test]
fn matrices_match_rust_inference_and_execute_every_branch() {
    let _timing = Timing(
        "matrices_match_rust_inference_and_execute_every_branch",
        Instant::now(),
    );
    let h = harness();
    for (i, p) in h.positives.iter().enumerate() {
        let start = Instant::now();
        let (text, _) = call(&format!("positive{i}"));
        let mut generated =
            sexp::parse_core(91, &text).unwrap_or_else(|e| panic!("fixture {i}: {e}\n{text}"));
        verify::verify(&generated).unwrap();
        assert_eq!(sexp::format_core(&generated), text);
        let expected = p.oracle.defs.iter().find(|d| d.id.0 == "test.f").unwrap();
        assert_eq!(
            generated.defs.iter().find(|d| d.id.0 == "test.f").unwrap(),
            expected,
            "fixture {i}: {}",
            p.source
        );
        let expected_program = CoreProgram {
            types: p.oracle.types.clone(),
            defs: vec![expected.clone()],
        };
        assert_eq!(text, sexp::format_core(&expected_program));
        generated
            .defs
            .extend(p.oracle.defs.iter().filter(|d| d.id.0 != "test.f").cloned());
        verify::verify(&generated).unwrap();
        let mut vm = Vm::new(compile::compile(&generated).unwrap());
        vm.initialize().unwrap();
        for (branch, expected) in p.expected.iter().enumerate() {
            assert_eq!(
                vm.global(&DefId(format!("test.check{branch}"))),
                Some(Value::Int(*expected)),
                "fixture {i}, branch {branch}"
            );
        }
        eprintln!("exhaust differential fixture {i}: {:?}", start.elapsed());
    }
}
#[test]
fn s3_n3_and_n5_diagnostics_match_reason_and_exact_span() {
    let _timing = Timing(
        "s3_n3_and_n5_diagnostics_match_reason_and_exact_span",
        Instant::now(),
    );
    for (i, n) in harness().negatives.iter().enumerate() {
        let (actual, _) = call(&format!("negative{i}"));
        let s = n.error.span;
        assert_eq!(
            actual,
            format!("{}:{}:{}:{}", s.file_id, s.start, s.end, n.error.message),
            "{}",
            n.source
        );
    }
}
const DIRECT: &str = r#"
(define test-span (s.Span 7 11 29))
(define int-ty (c.TyPrim c.PrimInt))
(define (number n) (c.Lit (c.LitInt n) test-span))
(define (output tree)
 (sexp.format-core (c.CoreProgram []
  [(c.CoreDef "test.value" (c.TypeScheme [] int-ty) tree [] test-span)])))
(define (direct ignored)
 (match (e.compile str-map-empty 41 test-span int-ty
          [(e.Column (number 9) int-ty)]
          [(e.Row [(e.PatBind 2 (c.TyPrim c.PrimBool))] (c.Local 2 [] test-span) 5
             [(e.Alias 1 int-ty (number 7))])])
  [(Ok (e.CompileOutcome tree 41 reached))
   (match tree
    [(c.Let 1 _ (c.TyPrim c.PrimInt) (c.Lit (c.LitInt 7) _)
      (c.Let 2 _ (c.TyPrim c.PrimInt) (c.Lit (c.LitInt 9) _) (c.Local 2 _ _) _) _)
     (if (and (int= (vec-len (int-map-entries reached)) 1) (match (int-map-get 5 reached) [(Some b) b] [None false])) (output tree) "bad reached")]
    [_ "bad aliases"])]
  [_ "bad outcome"]))
(define (empty ignored)
 (match (e.compile str-map-empty 0 test-span int-ty [] [])
  [(Err d) (failure d)] [(Ok _) "unexpected success"]))
(define (zero ignored)
 (match (e.compile str-map-empty 19 test-span int-ty [] [(e.Row [] (number 42) 0 [])])
  [(Ok (e.CompileOutcome tree 19 reached))
   (if (match (int-map-get 0 reached) [(Some b) b] [None false]) (output tree) "bad reached")]
  [_ "bad zero-column matrix"]))
(define nest-id "0000000000000099")
(define nest-ty (c.TyAdt nest-id []))
(define end-id (c.CtorId nest-id 0))
(define more-id (c.CtorId nest-id 1))
(define nest-decl (c.CoreTypeDecl nest-id "Nest" []
 [(c.CoreCtorDecl end-id "End" []) (c.CoreCtorDecl more-id "More" [nest-ty])] test-span))
(define (deep ignored)
 (define (pattern n p) (if (int= n 0) p (pattern (- n 1) (e.PatCtor more-id [p]))))
 (match (e.compile-checked (str-map-insert nest-id nest-decl str-map-empty) 10 test-span int-ty
  [(e.Column (c.Local 0 [] test-span) nest-ty)]
  [(e.Row [(pattern 200 (e.PatBind 1 nest-ty))] (number 1) 0 []) (e.Row [e.PatWild] (number 2) 1 [])]
  [test-span test-span])
  [(Err d) (failure d)]
  [(Ok (Pair tree next))
   (if (int= next 210)
    (sexp.format-core (c.CoreProgram [nest-decl]
     [(c.CoreDef "test.f" (c.TypeScheme [] (c.TyFun nest-ty int-ty))
       (c.Lam 0 nest-ty tree test-span) [(c.DepType nest-id)] test-span)]))
    "wrong next-local")]))
"#;
#[test]
fn public_api_alias_order_reached_and_empty_matrices() {
    let _timing = Timing(
        "public_api_alias_order_reached_and_empty_matrices",
        Instant::now(),
    );
    for (name, expected) in [("direct", 9), ("zero", 42)] {
        let text = call(name).0;
        let core = sexp::parse_core(91, &text).unwrap();
        verify::verify(&core).unwrap();
        assert_eq!(sexp::format_core(&core), text);
        let mut vm = Vm::new(compile::compile(&core).unwrap());
        vm.initialize().unwrap();
        assert_eq!(
            vm.global(&DefId("test.value".into())),
            Some(Value::Int(expected))
        );
    }
    assert_eq!(call("empty").0, "7:11:29:non-exhaustive patterns");
}
#[test]
fn deeply_nested_patterns_bound_vm_frames_and_execute() {
    let _timing = Timing(
        "deeply_nested_patterns_bound_vm_frames_and_execute",
        Instant::now(),
    );
    let _ = harness();
    let start = Instant::now();
    let (text, frames) = call("deep");
    assert!(frames <= 80, "exhaust used {frames} frames");
    let core = sexp::parse_core(91, &text).unwrap();
    verify::verify(&core).unwrap();
    assert_eq!(sexp::format_core(&core), text);
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    vm.initialize().unwrap();
    let f = vm.global(&DefId("test.f".into())).unwrap();
    for depth in 0..=201 {
        let mut value = vm.heap.alloc(Object::Adt(
            CtorId {
                ty: TypeId(0x99),
                tag: 0,
            },
            vec![],
        ));
        for _ in 0..depth {
            value = vm.heap.alloc(Object::Adt(
                CtorId {
                    ty: TypeId(0x99),
                    tag: 1,
                },
                vec![value],
            ));
        }
        assert_eq!(
            vm.call(f, value).unwrap(),
            Value::Int(if depth >= 200 { 1 } else { 2 })
        );
    }
    eprintln!(
        "depth 200 compile/verify/execute: {:?}; compiler max frames: {frames}",
        start.elapsed()
    );
}
#[test]
fn exhaust_module_crosses_trust_boundary_and_is_formatted() {
    let _timing = Timing(
        "exhaust_module_crosses_trust_boundary_and_is_formatted",
        Instant::now(),
    );
    let start = Instant::now();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = root.join("lib/gneiss/compiler/exhaust.gneiss");
    let resolved = resolve::load_with_roots(&path, &[root.join("lib")]).unwrap();
    let core = infer::infer(&resolved).unwrap();
    verify::verify(&core).unwrap();
    compile::compile(&core).unwrap();
    eprintln!(
        "exhaust module trust-boundary compilation: {:?}",
        start.elapsed()
    );
    let formatter_start = Instant::now();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .args(["run", "--root"])
        .arg(root.join("lib"))
        .arg(root.join("lib/gneiss/fmt-cli.gneiss"))
        .args(["--", "--check"])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    eprintln!("fmt-cli bootstrap/check: {:?}", formatter_start.elapsed());
    eprintln!(
        "module inference/verify/compile and fmt-cli bootstrap/check: {:?}",
        start.elapsed()
    );
}
