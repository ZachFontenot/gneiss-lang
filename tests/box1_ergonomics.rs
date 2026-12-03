//! Box 1 acceptance through the shipped self-hosted CLI and stdio server.
use gneiss::core::{
    ir::{CoreCaseArm, CoreExpr, Literal},
    sexp::parse_core,
};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver},
    },
    time::{Duration, Instant},
};

struct Project(PathBuf);
impl Project {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-box1-{}-{}",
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
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_gneiss"));
        command
            .env("GNEISS_CACHE_DIR", self.0.join("cache"))
            .env("GNEISS_NO_CACHE", "0")
            .env("GNEISS_FRONTEND", "self-hosted")
            .env_remove("GNEISS_HOME")
            .env_remove("GNEISS_LIB");
        command
    }
    fn cli(&self, verb: &str, path: &Path) -> Output {
        self.command()
            .arg(verb)
            .arg("--root")
            .arg(&self.0)
            .arg(path)
            .output()
            .unwrap()
    }
    fn run(&self, source: &str, stdout: &str) {
        let path = self.write("app.gneiss", source);
        let start = Instant::now();
        let output = self.cli("run", &path);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8(output.stdout).unwrap(), stdout);
        assert!(output.stderr.is_empty());
        eprintln!("Box 1 CLI run: {:?}", start.elapsed());
    }
    fn reject(&self, source: &str, reason: &str, offending: &str) -> String {
        let path = self.write("app.gneiss", source);
        let output = self.cli("check", &path);
        assert_eq!(output.status.code(), Some(1));
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(
            error.to_lowercase().contains(&reason.to_lowercase()),
            "{reason:?}: {error}"
        );
        let start = source.rfind(offending).expect("offending source slice");
        let line = source[..start].bytes().filter(|b| *b == b'\n').count() + 1;
        let column = source[..start].rsplit('\n').next().unwrap().chars().count() + 1;
        assert!(
            error.contains(&format!("{}:{line}:{column}", path.display())),
            "{error}"
        );
        let caret_line = format!(
            "  {} | {}{}",
            " ".repeat(line.to_string().len()),
            " ".repeat(column - 1),
            "^".repeat(offending.chars().count())
        );
        assert!(
            error.lines().any(|line| line
                .strip_prefix(&caret_line)
                .is_some_and(|tail| tail.is_empty() || tail.starts_with(' '))),
            "exact source span {offending:?}: {error}"
        );
        error
    }
}
impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const PRELUDE: &str = r#"
(define (main args)
  (when true (io-println "when"))
  (unless false (io-println "unless"))
  (io-println (int->str (cond [false 0] [:else 42])))
  (io-println (int->str ((fn [cond] (cond 4)) (fn [x] (+ x 1)))))
  (io-println (if (and* true true (or* false false true)) "bool" "bad"))
  (io-println (if (and (and*) (not (or*))) "empty" "bad"))
  (io-println (match (let-ok [x (Ok 2) y (Ok 3)] (Ok (+ x y))) [(Ok x) (int->str x)] [(Err _) "bad"]))
  (io-println (match (let-some [x (Some 2) y (Some 3)] (Some (+ x y))) [(Some x) (int->str x)] [None "bad"]))
  (io-println (match (let-ok [x (Err "stop") y (panic "must not run")] (Ok (+ x y))) [(Ok _) "bad"] [(Err e) e]))
  (io-println (match (let-some [x None y (panic "must not run")] (Some (+ x y))) [(Some _) "bad"] [None "none"]))
  0)
"#;
#[test]
fn prelude_macros_implicit_explicit_and_local_shadowing() {
    let project = Project::new();
    for import in [
        "",
        "(import gneiss.macros [cond when unless let-ok let-some and* or*])",
    ] {
        project.run(
            &format!("(module app)\n{import}\n{PRELUDE}"),
            "when\nunless\n42\n5\nbool\nempty\n5\n5\nstop\nnone\n",
        );
    }
}

#[test]
fn values_and_local_macro_definitions_shadow_macros() {
    let project = Project::new();
    project.write("shadow.gneiss", "(module shadow) (export pick) (define-syntax pick (syntax-rules [] [(pick x) 99])) (define (pick x) x)");
    project.run(
        r#"(module app)
(import shadow as s)
(import shadow [pick])
(define (cond x) x)
(define-fn unless [(x) x])
(define (main args)
  (io-println (int->str (cond 1)))
  (io-println (int->str (unless 2)))
  (io-println (int->str (let [when (fn [x] x)] (when 3))))
  (io-println (int->str (match (Some 4) [(Some let-ok) let-ok] [None 0])))
  (io-println (int->str ((fn [let-some] let-some) 5)))
  (io-println (int->str (s.pick 6)))
  (io-println (int->str (pick 7)))
  0)"#,
        "1\n2\n3\n4\n5\n6\n7\n",
    );
    project.run(
        r#"(module app)
(import gneiss.macros [cond])
(define-syntax cond (syntax-rules [] [(cond value) value]))
(define-syntax nest (syntax-rules [] [(nest [x ...] ...) [[x ...] ...]]))
(define-syntax last (syntax-rules [] [(last prefix ... tail) tail]))
(define (main args)
  (io-println (int->str (cond 7)))
  (io-println (int->str (vec-get 1 (vec-get 0 (nest [1 2] [3 4])))))
  (io-println (int->str (last 1 2 3)))
  0)"#,
        "7\n2\n3\n",
    );
}

#[test]
fn cross_module_macros_hygiene_and_reexports() {
    let project = Project::new();
    project.write(
        "support.gneiss",
        "(module support) (export bump) (define (bump x) (+ x 1))",
    );
    project.write("origin.gneiss", r#"(module origin)
(import support as util)
(export hygienic imported lambda sequential pattern local-function private-expansion Point answer)
(define-record Point [x : Int] [y : Int])
(define answer 17)
(define-syntax private-helper (syntax-rules [] [(private-helper value) (+ value 1)]))
(define-syntax private-expansion (syntax-rules [] [(private-expansion value) (private-helper value)]))
(define (helper x) (+ x 1))
(define-syntax hygienic (syntax-rules [] [(hygienic value) (let [temporary 10] (+ temporary (helper value)))]))
(define-syntax imported (syntax-rules [] [(imported value) (util.bump value)]))
(define-syntax lambda (syntax-rules [] [(lambda value) ((fn [x] (+ x value)) 10)]))
(define-syntax sequential (syntax-rules [] [(sequential value) (let [x value y (+ x 1)] (util.bump y))]))
(define-syntax pattern (syntax-rules [] [(pattern value) (match (Some 10) [(Some x) (+ x value)] [None 0])]))
(define-syntax local-function (syntax-rules [] [(local-function value) (let [] (define-fn f [(x) (+ x value)]) (f 10))]))"#);
    project.write(
        "bridge.gneiss",
        "(module bridge) (import origin [hygienic Point answer]) (export hygienic Point answer)",
    );
    project.write(
        "direct.gneiss",
        "(module direct) (import origin as o) (export [:from o hygienic Point answer])",
    );
    project.run(
        r#"(module app)
(import origin as o)
(import bridge [hygienic Point answer])
(import direct as d)
(define-syntax private-helper (syntax-rules [] [(private-helper value) 999]))
(decl same : o.Point -> d.Point)
(define (same p) p)
(define (main args)
  (let [temporary 20 helper (fn [x] 999) x 20 + (fn [a b] 999)]
    (io-println (int->str (hygienic temporary)))
    (io-println (int->str (o.hygienic temporary)))
    (io-println (int->str (d.hygienic temporary)))
    (io-println (int->str (o.imported temporary)))
    (io-println (int->str (o.lambda x)))
    (io-println (int->str (o.sequential x)))
    (io-println (int->str (o.pattern x)))
    (io-println (int->str (o.local-function x))))
  (io-println (int->str (point-x (same (o.Point answer d.answer)))))
  (io-println (int->str (o.private-expansion 4)))
  0)"#,
        "31\n31\n31\n21\n30\n22\n30\n30\n17\n5\n",
    );
}

#[test]
fn parameter_patterns_guards_and_or_patterns() {
    let project = Project::new();
    project.run(
        r#"(module app)
(define-record Point [x : Int] [y : Int])
(define-type Either (Left Int) (Right Int))
(define (dist (Point x1 y1) (Point x2 y2)) (+ (- x2 x1) (- y2 y1)))
(define-fn either
  [((or (Left x) (Right x))) :when (int> x 0) x]
  [(_) 0])
(define-fn guarded
  [((Some x)) :when (int< x 0) 1]
  [((Some x)) :when (int> x 10) 2]
  [((Some x)) x]
  [(None) 0])
(define (main args)
  (io-println (int->str (dist (Point 1 2) (Point 4 6))))
  (io-println (int->str ((fn [(Pair (Pair a b) c)] (+ (+ a b) c)) (Pair (Pair 1 2) 3))))
  (io-println (int->str ((fn [[(Pair a b) : Pair Int Int]] (+ a b)) (Pair 2 3))))
  (io-println (int->str ((fn [(Pair (Point x y) z)] (+ (+ x y) z)) (Pair (Point 1 2) 3))))
  (io-println (int->str (either (Right 12))))
  (io-println (int->str (guarded (Some 5))))
  (io-println (int->str (match (let [] (io-println "once") (Some 5))
    [(Some x) :when (int< x 0) 1]
    [(Some x) :when (int> x 10) 2]
    [(Some x) x]
    [None 0])))
  (io-println (int->str (match (Pair 1 (Some 7))
    [(Pair (or 0 1) (or (Some x) (Some x))) :when (int> x 9) 0]
    [(Pair (or 0 1) (Some x)) x]
    [_ 99])))
  (io-println (int->str (match (Some 8) [(or (Some x) (Some x)) x] [None 0])))
  (io-println (int->str (match (Some 8)
    [(or (Some x) (Some x)) :when (let [] (io-println "guard-once") false) 0]
    [_ 8])))
  0)"#,
        "7\n6\n5\n6\n12\n5\nonce\n5\n7\n8\nguard-once\n8\n",
    );
}

#[test]
fn pattern_and_export_errors_have_exact_spans() {
    let project = Project::new();
    project.write(
        "origin.gneiss",
        "(module origin) (export value) (define value 1)",
    );
    for (source, reason, offending) in [
        (
            "(module app) (define f (fn [(Some x)] x))",
            "refutable pattern",
            "(Some x)",
        ),
        (
            "(module app) (define (f (Some x)) x)",
            "refutable pattern",
            "(Some x)",
        ),
        (
            "(module app) (define-fn f [(x) :when 42 x] [(_) 0])",
            "type mismatch",
            "42",
        ),
        (
            "(module app) (define-fn f [(_) 1] [(x) :when true x])",
            "unreachable",
            "[(x) :when true x]",
        ),
        (
            "(module app) (define x (match true [(or) 1] [_ 0]))",
            "or-pattern requires at least two alternatives",
            "(or)",
        ),
        (
            "(module app) (define x (match true [b :when 42 b] [_ false]))",
            "type mismatch",
            "42",
        ),
        (
            "(module app) (define x (match true [_ true] [b :when true b]))",
            "unreachable",
            "[b :when true b]",
        ),
        (
            "(module app) (define x (match true [(or true) 1] [_ 0]))",
            "or-pattern requires at least two alternatives",
            "(or true)",
        ),
        (
            "(module app) (define x (match (Some 1) [(or (Some x) None) x]))",
            "or-pattern alternatives must bind the same variables",
            "None",
        ),
        (
            "(module app) (define x (match (Pair 1 true) [(or (Pair x _) (Pair _ x)) x]))",
            "type mismatch",
            "(Pair _ x)",
        ),
        (
            "(module app) (import origin [value]) (export missing)",
            "unknown",
            "missing",
        ),
        (
            "(module app) (export [:from absent missing])",
            "import",
            "missing",
        ),
        ("(module app) (define x :foo)", "unexpected keyword", ":foo"),
        ("(module app) (define x ...)", "ellipsis", "..."),
    ] {
        project.reject(source, reason, offending);
    }
    project.reject(
        "(module app) (import origin as o) (export [:from o missing])",
        "unknown",
        "missing",
    );
    project.reject(
        "(module app) (import origin as o) (export [:from o value value])",
        "conflicting",
        "value",
    );
    project.write(
        "a.gneiss",
        "(module a) (export R) (define-record R [x : Int])",
    );
    project.write("b.gneiss", "(module b) (export r-x) (define r-x 17)");
    for (exports, offending) in [
        ("[:from b r-x] [:from a R]", "R"),
        ("[:from a R] [:from b r-x]", "r-x"),
    ] {
        project.reject(
            &format!("(module app) (import a as a) (import b as b) (export {exports})"),
            "conflicting export",
            offending,
        );
    }
    project.write(
        "origin.gneiss",
        "(module origin) (export tick) (define hidden 17) (define-syntax tick (syntax-rules [] [(tick value) (+ value 0)]))",
    );
    project.reject(
        "(module app) (import origin as o) (define expanded (o.tick 1)) (define bad origin.hidden)",
        "unknown value",
        "origin.hidden",
    );
}

#[test]
fn guarded_only_matches_report_missing_witness() {
    let project = Project::new();
    for (source, offending) in [
        (
            "(module app) (define x (match true [true :when true 1] [false 0]))",
            "(match true [true :when true 1] [false 0])",
        ),
        (
            "(module app) (define-fn f [(true) :when true 1] [(false) 0])",
            "(define-fn f [(true) :when true 1] [(false) 0])",
        ),
    ] {
        let error = project.reject(source, "non-exhaustive", offending);
        assert!(
            error.contains("missing `true`"),
            "missing concrete witness: {error}"
        );
    }
}

#[test]
fn keywords_and_macro_errors_have_exact_spans() {
    let project = Project::new();
    for token in [":Foo", ":123", "::", ":a.b", ":a+b"] {
        project.reject(
            &format!("(module app) (define x {token})"),
            "invalid keyword",
            token,
        );
    }
    for source in [
        "(module app) (define f (fn [:foo] 1))",
        "(module app) (decl x : :foo) (define x 1)",
    ] {
        project.reject(source, "unexpected keyword", ":foo");
    }
    for (source, reason, offending) in [
        ("(module app) (define-syntax m (syntax-rules [] [(m x x) 0]))", "duplicate pattern variable in syntax-rules", "x"),
        ("(module app) (define-syntax m (syntax-rules [] [(m x ...) x]))", "pattern variable ellipsis depth mismatch", "x"),
        ("(module app) (define-syntax m (syntax-rules [] [(m x) (let [] 1 ...)]))", "ellipsis template contains no repeated pattern variables", "1"),
        ("(module app) (define-syntax m (syntax-rules [] [(m [x ...] [y ...]) [(Pair x y) ...]])) (define x (m [1 2] [3]))", "mismatched ellipsis repetition lengths", "(m [1 2] [3])"),
        ("(module app) (define-syntax m (syntax-rules [] [(m :yes) 1])) (define x (m :no))", "no matching syntax-rules clause", "(m :no)"),
        ("(module app) (define-syntax loop (syntax-rules [] [(loop) (loop)])) (define x (loop))", "macro expansion depth limit exceeded", "(loop)"),
    ] { project.reject(source, reason, offending); }
}

#[test]
fn macro_expansion_errors_retain_call_site_provenance() {
    let project = Project::new();
    for (template, reason, offending) in [
        ("(+ true 1)", "type mismatch", "true"),
        (":oops", "unexpected keyword", ":oops"),
        ("missing", "unknown value", "missing"),
        (
            "(match true [true 1])",
            "non-exhaustive",
            "(match true [true 1])",
        ),
    ] {
        let source = format!("(module app)\n(define-syntax bad (syntax-rules [] [(bad) {template}]))\n(define value (bad))\n");
        let error = project.reject(&source, reason, offending);
        assert!(error.contains("in expansion of macro `bad`"), "{error}");
        assert!(
            error.contains("  3 | (define value (bad))"),
            "call site note: {error}"
        );
        assert!(
            error.contains(&format!(
                "    | {}^^^^^ in expansion of macro `bad`",
                " ".repeat(14)
            )),
            "exact call-site span: {error}"
        );
    }
    for (source, offending) in [
        (
            "(module app)\n(define-syntax one (syntax-rules [] [(one) 1]))\n(define first (one))\n(decl second : String)\n(define second (one))\n",
            "(define second (one))",
        ),
        (
            "(module app)\n(define-syntax one (syntax-rules [] [(one) 1]))\n(decl f : Int -> String -> Int)\n(define (f a b) a)\n(define value (f (one) (one)))\n",
            "1",
        ),
    ] {
        let error = project.reject(source, "type mismatch", offending);
        let calls: Vec<_> = source.match_indices("(one)").map(|(start, _)| start).collect();
        assert_eq!(calls.len(), 3); // Pattern, successful call, failing call.
        let note = |start| {
            let before = &source[..start];
            let line = before.bytes().filter(|byte| *byte == b'\n').count() + 1;
            let column = before.rsplit('\n').next().unwrap().len();
            let text = source.lines().nth(line - 1).unwrap();
            format!(
                "  {line} | {text}\n  {} | {}^^^^^ in expansion of macro `one`",
                " ".repeat(line.to_string().len()),
                " ".repeat(column),
            )
        };
        assert!(error.contains(&note(calls[2])), "failing invocation note: {error}");
        assert!(!error.contains(&note(calls[1])), "successful invocation leaked into notes: {error}");
        assert_eq!(error.matches("in expansion of macro `one`").count(), 1, "{error}");
    }
}

// Count expressions, not prettyprinter indentation, which grows with nesting.
fn core_nodes(root: &CoreExpr) -> (usize, usize) {
    let mut work = vec![root];
    let mut count = 0;
    let mut clause_bodies = 0;
    while let Some(node) = work.pop() {
        count += 1;
        if matches!(
            node,
            CoreExpr::Lit {
                val: Literal::Int(100),
                ..
            }
        ) {
            clause_bodies += 1;
        }
        match node {
            CoreExpr::Lam { body, .. } => work.push(body),
            CoreExpr::App { func, arg, .. } => work.extend([func.as_ref(), arg.as_ref()]),
            CoreExpr::Let { rhs, body, .. } => work.extend([rhs.as_ref(), body.as_ref()]),
            CoreExpr::LetRec { bindings, body, .. } => {
                work.push(body);
                work.extend(bindings.iter().map(|binding| &binding.rhs));
            }
            CoreExpr::If {
                cond,
                then_br,
                else_br,
                ..
            } => work.extend([cond.as_ref(), then_br.as_ref(), else_br.as_ref()]),
            CoreExpr::Case {
                scrutinee,
                arms,
                default,
                ..
            } => {
                work.push(scrutinee);
                work.extend(arms.iter().map(|arm| match arm {
                    CoreCaseArm::Ctor { body, .. } | CoreCaseArm::Lit { body, .. } => body,
                }));
                if let Some(default) = default {
                    work.push(default);
                }
            }
            CoreExpr::VecLit { elems, .. } => work.extend(elems),
            CoreExpr::Lit { .. }
            | CoreExpr::Local { .. }
            | CoreExpr::Global { .. }
            | CoreExpr::Ctor { .. }
            | CoreExpr::Prim { .. } => (),
        }
    }
    (count, clause_bodies)
}

#[test]
fn guard_and_or_lowering_grows_linearly() {
    let project = Project::new();
    let emit = |count| {
        let mut source = String::from("(module app) (define (f value) (match value ");
        for i in 0..count {
            source.push_str(&format!(
                "[(or (Some x) (Some x)) :when (int= x {i}) (+ x 100)] "
            ));
        }
        source.push_str("[(Some x) x] [None 0]))");
        let path = project.write("app.gneiss", &source);
        let output = project.cli("emit-core", &path);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let core = parse_core(0, &String::from_utf8(output.stdout).unwrap()).unwrap();
        let definition = core
            .defs
            .iter()
            .find(|definition| definition.id.0 == "app.f")
            .unwrap();
        let (nodes, clause_bodies) = core_nodes(&definition.body);
        assert_eq!(
            clause_bodies, count,
            "each clause body must occur exactly once"
        );
        nodes
    };
    let small = emit(8);
    let large = emit(32);
    eprintln!("Guarded or-pattern Core nodes: 8 clauses={small}, 32 clauses={large}");
    assert!(
        large <= small * 5,
        "nonlinear Core size: {small} -> {large}"
    );
}

#[test]
fn box1_formatter_and_library_idempotence() {
    let project = Project::new();
    let path = project.write("format.gneiss", "(define-syntax choose (syntax-rules [:else] [(choose x) x]))\n(cond [true (when true ())] [:else (unless false ())])\n(let-ok [x (Ok 1)] (let-some [y (Some x)] y))\n(match x [(or 0 1) :when true 1] [_ 0])\n(export [:from m x T])\n");
    let output = project
        .command()
        .args(["fmt", "--write"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let first = fs::read(&path).unwrap();
    let output = project
        .command()
        .args(["fmt", "--check"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(fs::read(&path).unwrap(), first);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut command = project.command();
    command.args(["fmt", "--check"]);
    let mut files = Vec::new();
    for directory in ["stdlib/gneiss", "tools/gneiss", "compiler/gneiss/compiler"] {
        files.extend(
            fs::read_dir(root.join(directory))
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|path| {
                    path.extension()
                        .is_some_and(|extension| extension == "gneiss")
                }),
        );
    }
    files.sort();
    assert_eq!(files.len(), 38);
    let output = command.args(files).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

struct Server {
    child: Child,
    responses: Receiver<String>,
    next: usize,
}
impl Server {
    fn new(project: &Project) -> Self {
        let mut child = project
            .command()
            .args(["serve", "--stdio"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (sender, responses) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if sender.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            responses,
            next: 0,
        }
    }
    fn ok(&mut self, body: &str) -> String {
        self.next += 1;
        let input = self.child.stdin.as_mut().unwrap();
        writeln!(input, "(req {} {body})", self.next).unwrap();
        input.flush().unwrap();
        let response = self
            .responses
            .recv_timeout(Duration::from_secs(30))
            .expect("server response");
        assert!(
            response.starts_with(&format!("(res {} (ok ", self.next)),
            "{response}"
        );
        response
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
fn quote(text: &str) -> String {
    format!(
        "\"{}\"",
        text.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
    )
}

#[test]
fn live_load_define_and_eval_box1_syntax() {
    let project = Project::new();
    let mut server = Server::new(&project);
    let source = "(module app) (define-syntax choose (syntax-rules [] [(choose x) (cond [true x] [:else 0])])) (define (sum (Pair a b)) (+ a b)) (define (f (Pair a b)) (match a [(or 0 1) :when true (choose b)] [_ 9]))";
    assert!(server
        .ok(&format!("load-module (source {})", quote(source)))
        .contains("published"));
    let reply = server.ok("eval (module \"app\") (expr \"(choose (sum (Pair 2 3)))\")");
    assert!(reply.contains("(value \"5\")"), "{reply}");
    assert!(server.ok("define-form (module \"app\") (source \"(define-syntax choose (syntax-rules [] [(choose x) (+ x 1)]))\")").contains("published"));
    assert!(server.ok("define-form (module \"app\") (source \"(define (f (Pair a b)) (match a [(or 0 1) :when true (choose b)] [_ 0]))\")").contains("published"));
    let reply = server.ok("eval (module \"app\") (expr \"(f (Pair 1 4))\")");
    assert!(reply.contains("(value \"5\")"), "{reply}");
    server.ok("shutdown");
}
