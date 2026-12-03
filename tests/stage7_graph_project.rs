//! Compile all three policy modules once through the public self-hosted frontend.
//! Only immutable bytecode is shared. Each call starts with a fresh VM heap.
use gneiss::{
    core::{ir::DefId, sexp::parse_core, verify::verify},
    vm::{
        bytecode::Program,
        compile,
        heap::{Object, Value},
        vm::Vm,
    },
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::Instant,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-graph-project-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn program() -> &'static Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let temp = TempDir::new();
        let driver = temp.0.join("acceptance.gneiss");
        fs::write(
            &driver,
            [
                IMPORTS,
                GRAPH_DRIVER,
                JOURNAL_DRIVER,
                SPLICE_DRIVER,
                PROJECT_DRIVER,
            ]
            .join("\n"),
        )
        .unwrap();
        let started = Instant::now();
        let emitted = Command::new(env!("CARGO_BIN_EXE_gneiss"))
            .args(["emit-core", "--frontend", "self-hosted", "--sysroot"])
            .arg(root)
            .arg("--root")
            .arg(root.join("harness"))
            .arg("--root")
            .arg(root.join("tools"))
            .env("GNEISS_CACHE_DIR", temp.0.join("cache"))
            .arg(&driver)
            .output()
            .unwrap();
        assert!(
            emitted.status.success(),
            "{}",
            String::from_utf8_lossy(&emitted.stderr)
        );
        let core = parse_core(0, std::str::from_utf8(&emitted.stdout).unwrap()).unwrap();
        verify(&core).unwrap();
        let program = compile::compile(&core).unwrap();
        eprintln!(
            "shared self-hosted policy compilation and verification {:?}",
            started.elapsed()
        );
        program
    })
}

fn run_string(function: &str, args: &[&str]) -> String {
    let mut vm = Vm::new(program().clone());
    vm.initialize().unwrap();
    let mut result = vm.global(&DefId(format!("acceptance.{function}"))).unwrap();
    for arg in args {
        let value = vm.string(*arg);
        result = vm.call(result, value).unwrap();
    }
    let Value::Heap(id) = result else {
        panic!("{function} returned {result:?}")
    };
    let Object::String(text) = vm.heap.get(id) else {
        panic!("{function} must return a string")
    };
    text.clone()
}

const IMPORTS: &str = r#"(module acceptance)
(import gneiss.harness.graph as graph)
(import gneiss.harness.project as project)
(import gneiss.harness.splice as splice)
(import gneiss.str as str)
(import gneiss.vec as vec)
(import gneiss.span as span)
"#;

const GRAPH_DRIVER: &str = r#"
(define (edge source target) (graph.Fact source "def/depends-on" (graph.VRef target)))
(define about (graph.Fact "note:1" "note/about" (graph.VRef "def:app.main")))
(define note (graph.Fact "note:1" "note/text" (graph.VStr "must remain O(1) stack")))
(define summary (graph.Fact "note:2" "note/summary" (graph.VStr "def:app.main")))
(define metadata (edge "def:app.main" "type:app.User#a1b2"))
(define flagship (graph.store-replace-ephemeral (graph.assert-fact metadata graph.empty-graph)
  (graph.store-assert-durable summary (graph.store-assert-durable note
    (graph.store-assert-durable about graph.empty-store)))))
(define (row-text row)
  (str.join "," (vec-map (fn [(Pair name value)] (str.join "=" [name (graph.value-key value)]))
    (str-map-entries row))))
(define (rows-text rows) (str.join "\n" (vec-map row-text rows)))
(define (pred p) (graph.Const (graph.VStr p)))
(define (ref e) (graph.Const (graph.VRef e)))
(define (flagship-join mode)
  (let [n (graph.Var "n") target (graph.Var "target") t (graph.Var "t") d (graph.Var "d")]
    (rows-text
      (match mode
        ["function" (graph.query graph.LayerAll
          [(graph.Clause n (pred "note/about") target) (graph.Clause n (pred "note/text") t)
           (graph.Clause target (pred "def/depends-on") d)] flagship)]
        ["macro" (graph.graph-query flagship :all
          [("n" "note/about" "target") ("n" "note/text" "t") ("target" "def/depends-on" "d")])]
        ["string" (graph.graph-query flagship :all
          [("n" "note/summary" "target") ("target" "def/depends-on" "d")])]
        [_ (graph.graph-query flagship :durable [("n" (:var "predicate") (:const (graph.VRef "def:app.main")))])]))))

(define (path-text (graph.ReachPath target path)) (str.join "=" [target (str.join "/" path)]))
(define (paths mode)
  (let [g (vec-fold (fn [g f] (graph.assert-fact f g)) graph.empty-graph
            [(edge "A" "C") (edge "C" "D") (edge "A" "B") (edge "B" "D") (edge "D" "A")
             (graph.Fact "A" "def/depends-on" (graph.VStr "string"))
             (graph.Fact "A" "other" (graph.VRef "other"))])
        store (graph.store-replace-ephemeral g graph.empty-store)]
    (str.join "," (vec-map path-text (match mode
      ["forward" (graph.reachable graph.LayerAll "def/depends-on" "A" 20 store)]
      ["reverse" (graph.reachable-rev graph.LayerAll "def/depends-on" "D" 20 store)]
      ["one" (graph.reachable graph.LayerAll "def/depends-on" "A" 1 store)]
      [_ (graph.reachable graph.LayerAll "def/depends-on" "A" 0 store)])))))

(define (facts-text layer store)
  (rows-text (graph.query layer
    [(graph.Clause (graph.Var "e") (graph.Var "p") (graph.Var "v"))] store)))
(define (layer-history mode)
  (let [old (edge "A" "old") fresh (edge "A" "new") saved (graph.Fact "draft" "p" (graph.VInt 1))
        transient (graph.Fact "experimental" "p" (graph.VBool true))
        base (graph.store-replace-ephemeral (graph.assert-fact old graph.empty-graph) graph.empty-store)
        snapshot (graph.store-assert-scratch transient base)
        editing (graph.store-assert-scratch saved (graph.store-retract-scratch transient snapshot))
        (Pair promoted records) (graph.store-promote-scratch editing)
        current (graph.store-replace-ephemeral (graph.assert-fact fresh graph.empty-graph) promoted)
        restored (graph.GraphStore (graph.graph-store-ephemeral current) (graph.graph-store-scratch snapshot)
                    (graph.graph-store-durable current))]
    (match mode
      ["all" (facts-text graph.LayerAll restored)]
      ["scratch" (facts-text graph.LayerScratch promoted)]
      ["durable" (facts-text graph.LayerDurable restored)]
      ["entries" (str.join "\n" records)]
      ["restart"
        (match (graph.replay-journal (str-concat (str.join "\n" records) "\n(ass"))
          [(Ok (Pair replayed _)) (facts-text graph.LayerDurable
            (graph.GraphStore graph.empty-graph graph.empty-graph replayed))]
          [(Err _) "replay failed"])]
      [_ (facts-text graph.LayerAll (graph.store-retract-durable saved
           (graph.store-retract-scratch saved
             (graph.store-assert-scratch saved (graph.store-assert-scratch saved current)))))])))

(define (indexed mode)
  (let [f (graph.Fact "a" "p" (graph.VRef "a"))
        plain (graph.Fact "a" "p" (graph.VStr "a"))
        another (graph.Fact "b" "q" (graph.VRef "a"))
        g (graph.assert-fact another (graph.assert-fact plain (graph.assert-fact f graph.empty-graph)))
        store (graph.store-assert-scratch f (graph.store-assert-durable f
          (graph.store-replace-ephemeral g graph.empty-store)))
        x (graph.Var "x") y (graph.Var "y") z (graph.Var "z")]
    (rows-text (graph.query graph.LayerAll
      [(match mode
        ["osp" (graph.Clause x y (ref "a"))]
        ["pos" (graph.Clause x (pred "p") (ref "a"))]
        ["repeat" (graph.Clause x y x)]
        ["mismatch" (graph.Clause x x z)]
        ["spo" (graph.Clause (ref "a") (pred "p") z)]
        [_ (graph.Clause (graph.Const (graph.VStr "a")) y z)])] store))))

; Return a closure so the caller can measure the query independently of setup.
(define (index-probe size)
  (define (populate i g)
    (if (int= i size) g
      (let [other (int->str i) noise (graph.VInt i)]
        (populate (+ i 1)
          (graph.assert-fact (graph.Fact "subject" other noise)
            (graph.assert-fact (graph.Fact other "predicate" noise) g))))))
  (let [match-fact (graph.Fact "subject" "predicate" (graph.VRef "object"))
        store (graph.store-replace-ephemeral
                (populate 0 (graph.assert-fact match-fact graph.empty-graph)) graph.empty-store)
        var (graph.Var "x")
        subject (ref "subject") predicate (pred "predicate") object (ref "object")
        probes [(graph.Clause subject predicate var)
                (graph.Clause var predicate object)
                (graph.Clause var (graph.Var "y") object)]]
    (fn [_] (vec-fold (fn [n clause]
      (+ n (vec-len (graph.query graph.LayerAll [clause] store)))) 0 probes))))
"#;

#[test]
fn flagship_join_and_exported_macro_bind_exactly_the_four_typed_variables() {
    let expected = "d=rtype:app.User#a1b2,n=rnote:1,t=smust remain O(1) stack,target=rdef:app.main";
    assert_eq!(run_string("flagship-join", &["function"]), expected);
    assert_eq!(run_string("flagship-join", &["macro"]), expected);
    assert_eq!(run_string("flagship-join", &["string"]), "");
    assert_eq!(
        run_string("flagship-join", &["predicate"]),
        "n=rnote:1,predicate=snote/about"
    );
}

#[test]
fn graph_indexes_unify_repeated_variables_and_deduplicate_layer_overlap() {
    for (mode, expected) in [
        ("osp", "x=ra,y=sp\nx=rb,y=sq"),
        ("pos", "x=ra"),
        ("repeat", "x=ra,y=sp"),
        ("mismatch", ""),
        ("spo", "z=ra\nz=sa"),
        ("wrong-entity", ""),
    ] {
        assert_eq!(run_string("indexed", &[mode]), expected, "{mode}");
    }
}

#[test]
fn bound_queries_skip_unrelated_index_entries() {
    let mut vm = Vm::new(program().clone());
    vm.initialize().unwrap();
    let prepare = vm.global(&DefId("acceptance.index-probe".into())).unwrap();
    let mut query_fuel = |size| {
        vm.fuel = None;
        let probe = vm.call(prepare, Value::Int(size)).unwrap();
        let budget = 1_000_000;
        vm.fuel = Some(budget);
        assert_eq!(vm.call(probe, Value::Unit).unwrap(), Value::Int(3));
        budget - vm.fuel.unwrap()
    };
    let small = query_fuel(8);
    let large = query_fuel(256);
    assert!(
        large < small * 2,
        "unrelated facts inflated VM work from {small} to {large}"
    );
}

#[test]
fn bounded_bfs_visits_each_vertex_once_with_its_first_shortest_path() {
    for (mode, expected) in [
        ("forward", "B=A/B,C=A/C,D=A/B/D"),
        ("reverse", "B=D/B,C=D/C,A=D/B/A"),
        ("one", "B=A/B,C=A/C"),
        ("zero", ""),
    ] {
        assert_eq!(run_string("paths", &[mode]), expected, "{mode}");
    }
}

#[test]
fn scratch_rewind_preserves_rebuilt_ephemeral_and_journal_backed_durable_facts() {
    let durable = "e=rdraft,p=sp,v=i1";
    let ephemeral = "e=rA,p=sdef/depends-on,v=rnew";
    assert_eq!(
        run_string("layer-history", &["all"]),
        format!("{ephemeral}\n{durable}\ne=rexperimental,p=sp,v=b1")
    );
    assert_eq!(run_string("layer-history", &["scratch"]), "");
    assert_eq!(run_string("layer-history", &["durable"]), durable);
    assert_eq!(
        run_string("layer-history", &["entries"]),
        r#"(assert "draft" "p" (VInt 1))"#
    );
    assert_eq!(run_string("layer-history", &["restart"]), durable);
    assert_eq!(run_string("layer-history", &["retracted"]), ephemeral);
}
const JOURNAL_DRIVER: &str = r#"
(define (journal-replay-text input)
  (match (graph.replay-journal input)
    [(Ok (Pair facts warnings))
      (str-concat (graph.encode-journal-snapshot facts) (str.join "\n" warnings))]
    [(Err (span.Diagnostic (span.Span file start end) message))
      (str.join ":" [(int->str file) (int->str start) (int->str end) message])]))
(define (journal-encode-retract value)
  (graph.encode-journal-retract (graph.Fact "é" "a\\b" (graph.VStr value))))
"#;

#[test]
fn journal_round_trip_preserves_types_escaping_and_commit_boundaries() {
    let entries = [
        r#"(assert "a" "p" (VRef "def:app.main"))"#,
        r#"(assert "b" "p" (VStr "def:app.main"))"#,
        r#"(assert "c" "p" (VInt -9223372036854775808))"#,
        r#"(assert "d" "p" (VBool false))"#,
        r#"(assert "e" "p" (VSexp "(f \"κ\")"))"#,
    ];
    let escaped = r#"(assert "é" "a\\b" (VStr "a\"b\nc\t\0\\"))"#;
    let retract = run_string("journal-encode-retract", &["a\"b\nc\t\0\\"]);
    assert_eq!(retract, escaped.replacen("assert", "retract", 1));
    let input: String = entries.iter().rev().map(|e| format!("{e}\r\n")).collect();
    let input = format!("{input}{escaped}\n{escaped}\n{retract}\n");
    let snapshot = format!("{}\n", entries.join("\n"));
    assert_eq!(run_string("journal-replay-text", &[&input]), snapshot);
    for torn in ["(ass", entries[0]] {
        assert_eq!(
            run_string("journal-replay-text", &[&format!("{input}{torn}")]),
            format!(
                "{snapshot}truncated trailing journal line at byte {}",
                input.len()
            )
        );
    }
}

#[test]
fn journal_rejects_corrupt_committed_records_at_absolute_byte_offsets() {
    let prefix = "(assert \"é\" \"p\" (VInt 1))\r\n";
    for (line, offending, reason) in [
        (
            "(forget \"s\" \"p\" (VInt 1))",
            "forget",
            "unknown journal operation",
        ),
        (
            "(assert \"s\" \"p\" (VInt true))",
            "true",
            "expected journal integer",
        ),
        (
            "(retract \"s\" \"p\" (VUri \"s\"))",
            "VUri",
            "unknown journal value tag",
        ),
        (
            "(assert \"s\" \"p\" (VBool true)) ()",
            "()",
            "expected one journal entry per line",
        ),
    ] {
        let start = prefix.len() + line.find(offending).unwrap();
        assert_eq!(
            run_string("journal-replay-text", &[&format!("{prefix}{line}\n")]),
            format!("0:{start}:{}:{reason}", start + offending.len())
        );
    }
}
const SPLICE_DRIVER: &str = r#"
(define (splice-report result)
  (match result
    [(Ok text) text]
    [(Err (span.Diagnostic (span.Span file start end) reason))
      (str.join "" [reason "@" (int->str file) ":" (int->str start) ".." (int->str end)])]))
(define (splice-edit source incoming) (splice-report (splice.splice-forms source incoming)))
(define (splice-remove source name) (splice-report (splice.undefine-form source name)))
(define (splice-doc source name)
  (match (splice.docs source)
    [(Err error) (splice-report (Err error))]
    [(Ok table) (match (str-map-get name table) [(Some doc) doc] [None "<missing>"])]))
"#;

#[test]
fn splice_edits_paired_forms_in_place_and_appends_in_batch_order() {
    let source = "(module app)\n; old f docs\n(decl f : Int -> Int)\n(define (f x) x)\n(define sibling 42)\n(decl g : Int -> Int)\n(define (g x) (f x))\n";
    let incoming = "; new g docs\n(decl g : Bool -> Bool)\n(define (g x) (f x))\n(define-type Flag Off On)\n(define-fn f [x (not x)])\n; new f docs\n(decl f : Bool -> Bool)\n;; a box\n; with a value\n(define-record (Box a) [value : a])";
    let edited = run_string("splice-edit", &[source, incoming]);
    assert_eq!(edited, "(module app)\n; new f docs\n(decl f : Bool -> Bool)\n(define-fn f [x (not x)])\n(define sibling 42)\n; new g docs\n(decl g : Bool -> Bool)\n(define (g x) (f x))\n(define-type Flag Off On)\n;; a box\n; with a value\n(define-record (Box a) [value : a])\n");
    assert_eq!(
        run_string("splice-doc", &[&edited, "Box"]),
        "a box\nwith a value"
    );
    assert_eq!(
        run_string("splice-remove", &[&edited, "f"]),
        edited
            .replace("; new f docs\n(decl f : Bool -> Bool)", "")
            .replace("(define-fn f [x (not x)])", "")
    );
}

#[test]
fn splice_preserves_unicode_siblings_doc_boundaries_and_extension_syntax() {
    let old = "(define-syntax choose (syntax-rules [] [(choose x ...) (cond [:else x ...])]))";
    let new = "(define-syntax choose (syntax-rules [] [(choose x ...) (when true x ...)]))";
    let sibling = "(define (f (Pair a b)) (match a [(or 0 1) :when true b] [_ 0]))";
    let source = format!(
        "(module app) ; trailing 雪\n  ; detached\n\n  ;\u{a0}choose 🪨\u{a0}\n{old}\n{sibling}"
    );
    let edited = run_string("splice-edit", &[&source, new]);
    assert_eq!(edited, source.replace(old, new));
    assert_eq!(run_string("splice-doc", &[&edited, "choose"]), "choose 🪨");
    assert_eq!(
        run_string("splice-remove", &[&edited, "choose"]),
        format!("(module app) ; trailing 雪\n  ; detached\n\n\n{sibling}")
    );

    let annotated = "(module app)\n(decl answer : Int) ; keep me\n  ; answer docs\r\n(define [answer : Int] 1)\n(define other 2)";
    let replacement = "(define [answer : Int] 42)";
    let edited = run_string("splice-edit", &[annotated, replacement]);
    assert_eq!(edited, annotated.replace("Int] 1)", "Int] 42)"));
    assert_eq!(
        run_string("splice-remove", &[&edited, "answer"]),
        "(module app)\n ; keep me\n\n(define other 2)"
    );

    let precedence = "; definition\n(define x 1)\n; declaration\n(decl x : Int)\n(decl z : Int) ; trailing\n(define z 1)";
    assert_eq!(run_string("splice-doc", &[precedence, "x"]), "definition");
    assert_eq!(run_string("splice-doc", &[precedence, "z"]), "<missing>");
}

#[test]
fn splice_diagnostics_identify_the_first_offending_form_by_byte_span() {
    let source = "(module app)";
    let edit = |incoming: &str| run_string("splice-edit", &[source, incoming]);
    assert_eq!(
        edit("; only a comment\n"),
        "expected at least one named top-level form@0:0..0"
    );
    let prefix = "(define a \"é\") ";
    for offending in [
        "(+ 1 2)",
        "(module other)",
        "(import other)",
        "(define)",
        "42",
    ] {
        assert_eq!(
            edit(&format!("{prefix}{offending} (define b 2)")),
            format!(
                "expected a named top-level form@0:{}..{}",
                prefix.len(),
                prefix.len() + offending.len()
            )
        );
    }
    for (name, first, duplicate) in [
        ("a", "(define a 1)", "(define a 2)"),
        ("f", "(decl f : Int)", "(decl f : Bool)"),
        (
            "Box",
            "(define-type Box Empty)",
            "(define-record Box [value : Int])",
        ),
        ("f", "(define (f x) x)", "(define-fn f [x x])"),
        (
            "pick",
            "(define-syntax pick old)",
            "(define-syntax pick new)",
        ),
    ] {
        let offset = first.len() + 1;
        assert_eq!(
            edit(&format!("{first} {duplicate} (module later)")),
            format!(
                "duplicate named top-level form for {name} with the same kind@0:{offset}..{}",
                offset + duplicate.len()
            )
        );
    }
    assert_eq!(edit("(define x]"), "mismatched closing delimiter@0:9..10");
    assert_eq!(
        run_string("splice-remove", &["(module bad", "x"]),
        "unclosed delimiter@0:11..11"
    );
}
const PROJECT_DRIVER: &str = r#"
(define (project-error (span.Diagnostic (span.Span file start end) message))
  (str.join "|" [(int->str file) (int->str start) (int->str end) message]))
(define (optional-text field)
  (match field [(Some text) text] [None "-"]))
(define (test-manifest source)
  (match (project.parse-manifest 37 "/app" true source)
    [(Err diag) (project-error diag)]
    [(Ok manifest)
      (str.join "|" [(project.manifest-name manifest)
                     (optional-text (project.manifest-version manifest))
                     (optional-text (project.manifest-entry manifest))
                     (str.join "," (project.manifest-roots manifest))])]))
(define project-packages
  (str-map-insert "harness" "/sys/harness"
    (str-map-insert "compiler" "/sys/compiler"
      (str-map-insert "tools" "/sys/tools" (str-map-insert "stdlib" "/sys/stdlib" str-map-empty)))))
(define (test-project app left right shared)
  (let [dirs (str-map-insert "/app" (project.ManifestDir 1 true app)
               (str-map-insert "/left" (project.ManifestDir 2 false left)
                 (str-map-insert "/right" (project.ManifestDir 3 true right)
                   (str-map-insert "/shared" (project.ManifestDir 4 false shared)
                     (str-map-insert "/vendor" project.PlainDir str-map-empty)))))]
    (match (project.resolve-roots "/app" ["/cli" "/cli/."] dirs project-packages true)
      [(Err diag) (project-error diag)]
      [(Ok roots) (str.join "|" roots)])))
"#;

#[test]
fn project_resolves_diamond_dependencies_and_sysroot_tiers_in_order() {
    let app = r#"(project (name "app") (version "1.2") (source-dirs ["src" "generated"]) (entry "src/main.gneiss") (deps ["h" (sysroot "harness")] ["left" (path "../left")] ["right" (path "../right")]))"#;
    let left = r#"(project (name "left") (deps ["util" (path "../shared")] ["plain" (path "../vendor")]))"#;
    let right = r#"(project (name "right") (deps ["util" (path "../app/../shared")] ["tools" (sysroot "tools")]))"#;
    let shared = r#"(project (name "shared") (roots ["lib" "./lib"]) (deps ["compiler" (sysroot "compiler")]))"#;
    assert_eq!(
        run_string("test-manifest", &[app]),
        "app|1.2|/app/src/main.gneiss|/app/src,/app/generated"
    );
    assert_eq!(
        run_string("test-project", &[app, left, right, shared]),
        "/cli|/app/src|/app/generated|/left|/shared/lib|/vendor|/right/src|/sys/harness|/sys/compiler|/sys/tools|/sys/stdlib"
    );
}

#[test]
fn project_cycle_reports_closing_edge_and_missing_directory_names_its_path() {
    let app = r#"(project (name "app") (deps ["l" (path "../left")]))"#;
    for (path, reason) in [
        ("../app", "project dependency cycle: /app -> /left -> /app"),
        ("../lost", "path dependency directory does not exist: /lost"),
    ] {
        let left = format!(r#"(project (name "left") (deps ["back" (path "{path}")]))"#);
        let start = left.rfind('"').unwrap() - path.len() - 1;
        let end = start + path.len() + 2;
        assert_eq!(
            run_string("test-project", &[app, &left, "", ""]),
            format!("2|{start}|{end}|{reason}")
        );
    }
}

#[test]
fn project_schema_errors_identify_the_exact_offending_bytes() {
    for (source, token, reason) in [
        ("; empty", "; empty", "expected a single (project ...) form"),
        (
            "(project) (extra)",
            "(extra)",
            "expected a single (project ...) form",
        ),
        ("[project]", "[project]", "expected parenthesized form"),
        ("(other)", "(other)", "expected (project ...) form"),
        ("(project ())", "()", "expected project clause"),
        ("(project)", "(project)", "missing required name clause"),
        (
            r#"(project (name ""))"#,
            r#""""#,
            "expected non-empty string",
        ),
        (
            r#"(project (name "x") (root ["a"]))"#,
            "root",
            r#"unknown project clause "root""#,
        ),
        (
            r#"(project (roots []) (source-dirs []))"#,
            "source-dirs",
            r#"duplicate project clause "source-dirs""#,
        ),
        (
            r#"(project (entry "x" "y"))"#,
            r#"(entry "x" "y")"#,
            "entry requires exactly one value",
        ),
        (
            r#"(project (entry "/abs"))"#,
            r#""/abs""#,
            "expected relative path without NUL",
        ),
        (
            r#"(project (entry "x\0y"))"#,
            r#""x\0y""#,
            "expected relative path without NUL",
        ),
        (
            r#"(project (roots ("src")))"#,
            r#"("src")"#,
            "expected bracketed vector",
        ),
        (
            r#"(project (deps ["a"]))"#,
            r#"["a"]"#,
            "dependency requires a name and a spec",
        ),
        (
            r#"(project (deps ["a" (path ".")] ["a" (path "..")]))"#,
            r#""a""#,
            r#"duplicate dependency name "a""#,
        ),
        (
            r#"(project (deps ["a" (path)]))"#,
            "(path)",
            "dependency spec requires exactly two fields",
        ),
        (
            r#"(project (deps ["a" (remote "p")]))"#,
            "remote",
            "expected path or sysroot dependency spec",
        ),
        (
            r#"(project (deps ["a" (sysroot "x")]))"#,
            r#""x""#,
            r#"unknown sysroot package "x"; expected "stdlib", "tools", "compiler" or "harness""#,
        ),
    ] {
        let start = source.rfind(token).expect("offending token");
        let end = start + token.len();
        assert_eq!(
            run_string("test-manifest", &[source]),
            format!("37|{start}|{end}|{reason}"),
            "{source}"
        );
    }
}
