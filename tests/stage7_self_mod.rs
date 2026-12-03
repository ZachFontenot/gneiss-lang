//! Public wire acceptance for the two independently live VMs.
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};

struct Project(PathBuf);
impl Project {
    fn new(source: &str) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-self-mod-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        fs::write(path.join("app.gneiss"), source).unwrap();
        Self(path)
    }
}
impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Server {
    child: Child,
    input: ChildStdin,
    frames: Receiver<String>,
    next: i64,
}
impl Server {
    fn start(project: &Project, frontend: &str, probation: u64) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_gneiss"))
            .args([
                "serve",
                "--stdio",
                "--sysroot",
                env!("CARGO_MANIFEST_DIR"),
                "--frontend",
                frontend,
                "--manifest",
            ])
            .arg(project.0.join(".gneiss"))
            .arg(project.0.join("app.gneiss"))
            .current_dir(&project.0)
            // The allowance covers the graph module's import closure. Compiling
            // the full self-hosted compiler and harness cannot finish within it.
            .env("GNEISS_HARNESS_FUEL", "1000000000")
            .env("GNEISS_PROBATION_FUEL", probation.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let (tx, frames) = mpsc::channel();
        thread::spawn(move || {
            for line in output.lines() {
                if tx.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            input,
            frames,
            next: 1,
        }
    }
    fn send(&mut self, body: &str) -> i64 {
        let id = self.next;
        self.next += 1;
        writeln!(self.input, "(req {id} {body})").unwrap();
        self.input.flush().unwrap();
        id
    }
    fn receive(&mut self, id: i64) -> String {
        let line = self
            .frames
            .recv_timeout(Duration::from_secs(45))
            .expect("harness wire response");
        line.strip_prefix(&format!("(res {id} "))
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or_else(|| panic!("{line}"))
            .into()
    }
    fn request(&mut self, body: &str) -> String {
        let id = self.send(body);
        self.receive(id)
    }
    fn ok(&mut self, body: &str) -> String {
        let frame = self.request(body);
        assert!(frame.starts_with("(ok "), "{body}: {frame}");
        frame
    }
    fn finish(&mut self) {
        self.ok("shutdown");
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert!(status.success(), "serve exited with {status}");
                return;
            }
            assert!(
                Instant::now() < deadline,
                "server did not exit after shutdown"
            );
            thread::sleep(Duration::from_millis(2));
        }
    }
    fn retain(&mut self) {
        let frame =
            self.ok(r#"eval (expr "(let [offset 40] (fn [x] (+ offset x)))") (bind-root "saved")"#);
        assert!(frame.contains("(kind closure)"), "{frame}");
    }
    fn call(&mut self) {
        let frame = self.ok(r#"call-root (root "saved") (args ("2"))"#);
        assert!(frame.contains("(value \"42\")"), "{frame}");
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

const HOOKS: &str = include_str!("../harness/gneiss/harness/tools.gneiss");
fn edit(gen: u64, source: &str) -> String {
    format!(
        "harness-edit (expected-gen {gen}) (module \"gneiss.harness.tools\") (source {source:?})"
    )
}
fn custom() -> String {
    HOOKS
        .replace("(export", "(import gneiss.str as str)\n(export")
        .replace(
            "(tool-descriptions unit) []",
            r#"(tool-descriptions unit)
                [(ToolMeta "label" "Label the input." [(ToolParam "text" "String" "Text to label.")])]"#,
        )
        .replace(
            "(decl invoke",
            r#"(decl label-text : String -> String)
               (define (label-text text) (str.join "" ["edited: " text]))
               (decl invoke"#,
        )
        .replace(
            r#"(Err (str-concat "unknown tool: " name))"#,
            r#"(if (int= (vec-len args) 1)
                 (Ok (label-text (vec-get 0 args)))
                 (Err "label expects one argument"))"#,
        )
}
fn loop_source(signal: Option<&Path>) -> String {
    let announce = signal.map_or_else(String::new, |path| {
        let frame = format!(
            r#"(kreq journal-append {:?} "(entered)")"#,
            path.to_str().unwrap()
        );
        format!("(io-print {frame:?}) (let [reply (io-read-line ())] ()) ")
    });
    HOOKS.replace("(before-request operation) ()", &format!(
        r#"(before-request operation) (define (spin n) (spin n)) (if (str= operation "status") (let [] {announce}(spin 0)) ())"#
    ))
}

#[test]
fn live_tools_and_expansion_preserve_user_roots_on_accepted_and_rejected_edits() {
    let p =
        Project::new("(module app) (define-syntax twice (syntax-rules [] [(twice x) (+ x x)]))");
    let mut s = Server::start(&p, "self-hosted", 10_000_000);
    s.retain();
    assert_eq!(
        s.ok(r#"snapshot-push (label "before-edit")"#),
        "(ok (snapshot 1) (gen 1))"
    );
    assert_eq!(s.ok(&edit(1, &custom())), "(ok (gen 2))");
    assert_eq!(
        s.ok(r#"invoke-tool (name "label") (args ("next request"))"#),
        r#"(ok "edited: next request")"#
    );
    let tools = s.ok("list-tools");
    assert!(tools.contains(r#"(tool (name "label") (doc "Label the input.") (params ((param (name "text") (ty "String") (doc "Text to label.")))))"#), "{tools}");
    assert_eq!(
        s.request(r#"invoke-tool (name "label") (args ())"#),
        r#"(err tool-error "label expects one argument")"#
    );
    s.call();
    for (form, expanded, name) in [
        (
            "(cond [true 3] [:else 4])",
            "(if true (let [] 3) (let [] 4))",
            "cond",
        ),
        ("(twice 2)", "($scope:app.+ 2 2)", "twice"),
    ] {
        let frame = s.ok(&format!("expand-form (module \"app\") (source {form:?})"));
        for field in [
            format!("(source {expanded:?})"),
            format!("(macro-name {name:?})"),
            "(template-span ".into(),
            "(call-span ".into(),
        ] {
            assert!(frame.contains(&field), "{frame}");
        }
    }
    let bad = custom().replace(r#"(str.join "" ["edited: " text])"#, "(+ true 9)");
    let frame = s.request(&edit(2, &bad));
    assert!(
        frame.contains("(err compile-error ")
            && frame.contains("expected `Int`, got `Bool`")
            && frame.contains("(diagnostic "),
        "{frame}"
    );
    let start = bad.find("true").unwrap();
    assert!(
        frame.contains(&format!("(span 1 {start} {})", start + 4)),
        "{frame}"
    );
    s.call();
    s.ok("snapshot-switch (snapshot 1)");
    assert!(!s.ok("list-tools").contains(r#"(name "label")"#));
    s.call();

    // Edit an ordinary handler with imports, then call it on facts retained
    // from the preceding request. Its nominal graph state stays compatible.
    let graph = include_str!("../harness/gneiss/harness/graph.gneiss");
    let forward = "(define reachable (breadth-first false))";
    assert_eq!(graph.matches(forward).count(), 1);
    let reverse = graph.replace(forward, "(define reachable (breadth-first true))");
    s.ok(r#"graph-assert (entity "a") (pred "edge") (val (VRef "b"))"#);
    let reachable = r#"graph-reachable (entity "a") (pred "edge") (depth 1)"#;
    assert!(s.ok(reachable).contains(r#"(path ("a" "b"))"#));
    assert_eq!(
        s.ok(&format!(
            "harness-edit (expected-gen 1) (module \"gneiss.harness.graph\") (source {reverse:?})"
        )),
        "(ok (gen 3))"
    );
    assert_eq!(s.ok(reachable), "(ok ())");
    s.call();
    s.finish();
}

#[test]
fn restored_graph_joins_current_user_dependencies_and_durable_journal_across_restart() {
    let source = "(module app) (define-type User (AsUser Int))";
    let types = gneiss::resolve::resolve_source(source).unwrap().types;
    let user = types.iter().find(|ty| ty.name == "app.User").unwrap().id;
    let target = format!("type:app.User#{:016x}", user.0);
    let p = Project::new(source);
    let mut s = Server::start(&p, "self-hosted", 10_000_000);
    let status = s.ok("status");
    assert!(status.contains("(gen 1)"), "{status}");
    s.ok(r#"snapshot-push (label "A")"#);
    let frame =
        s.ok(r#"define-form (module "app") (source "(define (main x) (match x [(AsUser n) n]))")"#);
    assert!(frame.contains("(gen 2)"), "{frame}");
    s.retain();
    let facts = [
        r#"(entity "note:1") (pred "note/about") (val (VRef "def:app.main"))"#,
        r#"(entity "note:1") (pred "note/text") (val (VStr "preserve tail calls"))"#,
        r#"(entity "note:2") (pred "note/summary") (val (VStr "def:app.main"))"#,
        r#"(entity "note:1") (pred "def/depends-on") (val (VRef "def:app.main"))"#,
    ];
    for fields in facts {
        s.ok(&format!("graph-assert {fields} (layer :durable)"));
    }
    let trial = r#"(entity "trial") (pred "trial") (val (VInt 1))"#;
    s.ok(&format!("graph-assert {trial}"));
    s.ok(&format!("graph-promote {trial}"));
    let promoted = r#"graph-query (clauses ((Clause (Const (VRef "trial")) (Const (VStr "trial")) (Var "value"))))"#;
    assert_eq!(s.ok(promoted), r#"(ok ((("value" (VInt 1)))))"#);
    s.ok(&format!("graph-retract {trial} (layer :durable)"));
    assert_eq!(s.ok(promoted), "(ok ())");
    let scratch = r#"(entity "scratch") (pred "temporary") (val (VInt 9))"#;
    s.ok(&format!("graph-assert {scratch}"));
    let scratch_query =
        r#"graph-query (clauses ((Clause (Var "e") (Const (VStr "temporary")) (Var "v"))))"#;
    assert!(s.ok(scratch_query).contains(r#"(VRef "scratch")"#));
    let join = r#"graph-query (clauses ((Clause (Var "n") (Const (VStr "note/about")) (Var "target")) (Clause (Var "n") (Const (VStr "note/text")) (Var "t")) (Clause (Var "target") (Const (VStr "def/depends-on")) (Var "d"))))"#;
    let reach = r#"graph-reachable (entity "note:1") (pred "def/depends-on") (depth 2)"#;
    let expected = format!(
        r#"(ok ((("d" (VRef "{target}")) ("n" (VRef "note:1")) ("t" (VStr "preserve tail calls")) ("target" (VRef "def:app.main")))))"#
    );
    assert_eq!(s.ok(join), expected);
    let string_reference = r#"graph-query (clauses ((Clause (Var "n") (Const (VStr "note/summary")) (Var "target")) (Clause (Var "target") (Const (VStr "def/depends-on")) (Var "d"))))"#;
    assert_eq!(s.ok(string_reference), "(ok ())");
    let paths = s.ok(reach);
    assert!(
        paths.contains(&format!(r#"(path ("note:1" "def:app.main" "{target}"))"#)),
        "{paths}"
    );
    s.ok(r#"eval (expr "(AsUser 8)") (bind-root "nominal")"#);
    let rejected =
        s.ok(r#"define-form (module "app") (source "(define-type User (AsUser Bool))")"#);
    assert!(
        rejected.contains("needs-repair") && rejected.contains("nominal"),
        "{rejected}"
    );
    let candidate: u64 = rejected
        .split_once("(candidate ")
        .unwrap()
        .1
        .split_once(')')
        .unwrap()
        .0
        .parse()
        .unwrap();
    let query_candidate = format!("candidate-status (candidate {candidate})");
    let active = s.ok(&query_candidate);
    assert!(active.contains("(status open)"), "{active}");
    s.ok("snapshot-switch (snapshot 1)");
    assert!(s.ok("status").contains("(gen 2)"));
    assert_eq!(s.ok(join), expected);
    assert_eq!(s.ok(reach), paths);
    assert_eq!(s.ok(scratch_query), "(ok ())");
    assert_eq!(s.ok(&query_candidate), active);
    s.ok(&format!(
        "repair-shelve (candidate {candidate}) (expected-gen 2)"
    ));
    s.ok("snapshot-pop");
    let shelved = s.ok(&query_candidate);
    assert!(shelved.contains("(status shelved)"), "{shelved}");
    assert_eq!(s.ok(join), expected);
    s.call();
    s.finish();
    let journal = fs::read_to_string(p.0.join(".gneiss/knowledge.sexp")).unwrap();
    assert_eq!(journal.lines().count(), facts.len() + 2);
    assert!(!journal.contains("scratch"));
    let mut again = Server::start(&p, "self-hosted", 10_000_000);
    assert!(again.ok("status").contains("(gen 2)"));
    assert_eq!(again.ok(promoted), "(ok ())");
    assert_eq!(again.ok(join), expected);
    assert_eq!(again.ok(reach), paths);
    assert_eq!(again.ok(scratch_query), "(ok ())");
    again.finish();
}

#[test]
fn explicit_wire_rollback_interrupts_full_harness_and_keeps_live_closure() {
    let p = Project::new("(module app)");
    let mut s = Server::start(&p, "self-hosted", 1_000_000_000);
    s.retain();
    s.ok(r#"snapshot-push (label "safe")"#);
    let marker = p.0.join("entered.sexp");
    s.ok(&edit(1, &loop_source(Some(&marker))));
    let running = s.send("status");
    let before = Instant::now();
    while fs::read(&marker).ok().as_deref() != Some(b"(entered)\n") {
        assert!(
            before.elapsed() < Duration::from_secs(10),
            "handler did not enter loop"
        );
        thread::sleep(Duration::from_millis(2));
    }
    let rollback = s.send("host-rollback");
    assert_eq!(
        s.receive(running),
        r#"(err harness-rolled-back "harness request interrupted by host-rollback")"#
    );
    assert_eq!(
        s.receive(rollback),
        "(ok (rolled-back (gen 1) (snapshot 1)))"
    );
    s.call();
    s.finish();
}

#[test]
fn fuel_watchdog_rolls_back_full_harness_and_keeps_live_closure() {
    let p = Project::new("(module app)");
    let mut s = Server::start(&p, "self-hosted", 1_000_000);
    s.retain();
    s.ok(&edit(1, &loop_source(None)));
    assert_eq!(
        s.request("status"),
        r#"(err harness-rolled-back "harness revision failed or exhausted fuel; rolled back to last known-good generation")"#
    );
    s.call();
    s.finish();
}

#[test]
fn seed_recovers_user_projects_while_box_one_harness_remains_live() {
    let p = Project::new("(module app) (define (inc x) (+ x 1))");
    let mut s = Server::start(&p, "seed", 10_000_000);
    assert!(s.ok(r#"eval (expr "(inc 2)")"#).contains(r#"(value "3")"#));
    let frame = s.request(r#"eval (expr "(cond [true 1])")"#);
    assert!(
        frame.starts_with("(err invalid-request ")
            && frame.contains("unknown value `cond`")
            && frame.contains("(start 1) (end 5)"),
        "{frame}"
    );
    assert!(s.ok("list-tools").contains("expand-form"));
    s.finish();
}
