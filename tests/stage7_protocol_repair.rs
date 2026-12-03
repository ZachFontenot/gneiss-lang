//! Exercise the policy in the verified VM. Only the compiler CLI itself is bootstrapped
//! by the seed. The fixture and both harness modules go through Box 1 expansion.
use gneiss::{
    core::{ir::DefId, sexp, verify},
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
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::Instant,
};

struct FixtureDir(PathBuf);
impl FixtureDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-protocol-repair-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for FixtureDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

const OLD: &str = "(module app)\n(define (f x) (+ x 1))\n(define (g x) (+ (f x) 1))";
const CALLER: &str = "(define (g x) (+ (f x) 1))";
const FIXED: &str = "(module app)\n(define (f x) (+ x 2))\n(define (g x) (+ (f x) 1))";
const SIBLING: &str = "(module other) (define marker 1)";

const DRIVER: &str = r#"
(module probe)
(import gneiss.harness.protocol as wire)
(import gneiss.harness.repair as repair)
(import gneiss.compiler.core as core)
(import gneiss.compiler.diag as diag)
(import gneiss.compiler.infer as infer)
(import gneiss.compiler.resolve as resolve)
(import gneiss.span as span)
(import gneiss.str as str)

(define (decode line)
  (match (wire.decode-request line)
    [(Ok (Pair id req)) (wire.encode-ok id (wire.request-op req))]
    [(Err e) (wire.encode-err (wire.wire-error-id e) e)]))

(define (args line)
  (match (wire.decode-request line)
    [(Ok (Pair _ (wire.ReqCallRoot root args (Some owner) (Some bind))))
      (str.join "|" [root (str.join "|" args) owner bind])]
    [(Ok (Pair _ (wire.ReqWhyLive (wire.LargeUnsigned id)))) id]
    [(Ok (Pair _ (wire.ReqEval value None None))) (wire.encode-string value)]
    [_ "wrong arguments"]))

(define (unpack result)
  (match result [(Ok v) v] [(Err _) (panic "fixture setup failed")]))
(define (source-map app other)
  (str-map-insert "other.gneiss" other (str-map-insert "z.gneiss" app str-map-empty)))
(define (context generation app other)
  (let [sources (source-map app other)
        (Pair _ parsed) (resolve.resolve-sources sources)
        project (unpack (infer.infer (unpack parsed)))
        roots (str-map-insert "callback" (core.scheme-mono (core.TyPrim core.PrimInt)) str-map-empty)]
    (repair.RepairContext generation (repair.active-project sources project) "app" roots
      (fn [_ changed]
        (if (and* (int> (vec-len changed) 0) (str= "app.f" (vec-get 0 changed)))
          [(repair.RetainedObstacleCondition "callback" (Some 7) [(repair.RootStep "callback")]
             (repair.RetainedClosure "99" None (repair.TargetDef "app.f") "callee changed"))] []))
      (fn [_ _ _] (panic "unexpected splice")))))
(define (sources text) (source-map text sibling))
(define (new-context _) (context 1 old sibling))
(define (opened ctx text) (unpack (repair.open-candidate 1 (sources text) ctx repair.empty-store)))
(define (snapshot store) (unpack (repair.lookup-candidate 1 store)))
; Retired candidates expose their terminal status without retaining old
; sources, pending replacement roots, or diagnostics in the harness heap.
(define (terminal-status store)
  (let [c (snapshot store)]
    (if (and* (int= 0 (str-map-len (repair.candidate-sources c)))
              (int= 0 (str-map-len (repair.root-plan-actions (repair.candidate-root-plan c))))
              (int= 0 (vec-len (repair.candidate-conditions c))))
      (wire.encode-candidate-status c)
      (panic "terminal candidate retained staged data"))))
(define (check-source text)
  (wire.encode-needs-repair (snapshot (opened (new-context ()) text))))
(define (without-roots text)
  (let [ctx (repair.repair-context-with-scan (fn [_ _] []) (new-context ()))
        proposal (str-map-insert "a.gneiss" "(module alpha)" (sources text))
        store (unpack (repair.open-candidate 1 proposal ctx repair.empty-store))]
    (wire.encode-ok 5 (wire.encode-needs-repair (snapshot store)))))
(define (retry-error text)
  (let [ctx (new-context ())]
    (match (repair.repair-retry 1 1 ctx (opened ctx text))
      [(Err e) (wire.encode-repair-error 19 e)]
      [(Ok _) "unexpected success"])))
(define (edit-retry text)
  (let [ctx (new-context ())
        edits (str-map-insert "app" fixed str-map-empty)
        edited (unpack (repair.repair-edit 1 1 edits ctx (opened ctx text)))
        (Pair retired _) (unpack (repair.repair-commit 1 1 ctx (fn [expected _] (Ok (+ expected 1))) edited))]
    (terminal-status retired)))
(define (stage-root mode)
  (let [ctx (new-context ())
        opened (opened ctx "(module app) (define (f x) (str-byte-len x))")
        staged (match mode
                 ["release" (repair.repair-release-root 1 1 "callback" ctx opened)]
                 [_ (repair.repair-replace-root 1 1 "callback" None mode ctx opened)])]
    (match staged
      [(Err e) (wire.encode-repair-error 23 e)]
      [(Ok store)
        (let [ready (unpack (repair.repair-retry 1 1 ctx store))
              actions (repair.root-plan-actions (repair.candidate-root-plan (snapshot store)))]
          (match (str-map-get "callback" actions)
            [(Some repair.ReleaseRoot) "release"]
            [(Some (repair.ReplaceRoot _ expr))
              (match (str-map-get "callback" (repair.ready-to-commit-replacements ready))
                [(Some _) expr] [None "missing compiled replacement"])]
            [None "missing action"]))])))
(define (lifecycle operation)
  (let [ctx (new-context ())
        new (context 2 old "(module other) (define marker 2)")
        opened (opened ctx fixed)
        shelved (unpack (repair.repair-shelve 1 1 ctx opened))]
    (match operation
      ["stale-request" (match (repair.repair-release-root 1 1 "callback" new opened)
                           [(Err e) (wire.encode-repair-error 12 e)] [_ "unexpected success"])]
      ["stale-base" (match (repair.repair-discard 2 1 new opened)
                        [(Err e) (wire.encode-repair-error 12 e)] [_ "unexpected success"])]
      ["unknown" (match (repair.repair-shelve 1 9 ctx opened)
                     [(Err e) (wire.encode-repair-error 12 e)] [_ "unexpected success"])]
      ["shelved" (wire.encode-candidate-status (snapshot shelved))]
      [_ (let [rebased (unpack (repair.repair-rebase 2 1 new shelved))
               candidate (snapshot rebased)
               table (repair.candidate-sources candidate)]
           (if (str= operation "rebase")
             (match (Pair (str-map-get "other.gneiss" table) (str-map-get "z.gneiss" table))
               [(Pair (Some other) (Some app)) (str.join "|" [other app (int->str (repair.candidate-base-gen candidate))])]
               [_ "lost sources"])
             (terminal-status (unpack (repair.repair-discard 2 1 new rebased)))))])))

(define (payload operation)
  (let [at (span.Span 7 91 100)
        gc (Some 12)]
    (match operation
      ["published" (wire.encode-published 8 ["app.g"] ["app.f"])]
      ["eval" (wire.encode-eval-result
                (wire.EvalResult "42" wire.IntValue "Int" None "hello\n" "" 8 (wire.unsigned-decimal -1)))]
      ["symbol" (wire.encode-describe-symbol
        (wire.WireSymbol wire.SymbolDef "app.g" None
          (Some (core.TypeScheme [8] (core.TyAdt "ffffffffffffffff" [(core.TyVar 8)])))
          None (Some (wire.WireLocation None at 3 4)) None None
          [(core.DepDef "app.f" (core.scheme-mono (core.TyPrim core.PrimInt)))] []))]
      ["completion" (wire.encode-completions
        [(wire.WireCompletion wire.SymbolCtor "Box" None (Some "make one"))])]
      ["bytes" (wire.encode-inspect (wire.InspectedValue (wire.WirePreview wire.BytesValue "<bytes len 512>" gc)
        (Some "Bytes") [] (wire.BytesDetails 512 4096)))]
      ["inspect" (wire.encode-inspect (wire.InspectedValue (wire.WirePreview wire.ClosureValue "closure" gc)
        None [[(repair.RootStep "callback")]] (wire.ClosureDetails 9 "999" (Some "app.f") at None
          [(wire.WireCapture 0 "x" "Int" "3" None)])))]
      ["gc" (wire.encode-reclaim-report (wire.ReclaimReport 1 2 3 4 5 6 7))]
      ["notes" (wire.encode-condition
        (repair.CompileErrorCondition
          (diag.RichDiagnostic at "bad" (Some "title") (Some "label")
            [(diag.SecondarySpan at "expanded here")] (Some "hint"))
          None [(Some (repair.Location "mac" 7 at 3 4))]))]
      ["graph" (wire.encode-graph-query
        [(str-map-insert "target" (wire.FactReference "def:x")
          (str-map-insert "label" (wire.FactString "def:x") str-map-empty))])]
      ["snapshots" (wire.encode-snapshot-list [(wire.WireSnapshot 4 8 "A" wire.CheckpointConfirmed)])]
      ["tools" (wire.encode-list-tools [(wire.WireTool "expand" "Expand a form"
        [(wire.WireParam "source" "String" "Input")])])]
      ["expand" (wire.encode-expand-form "(if true 1 2)" [])]
      [_ (wire.encode-rolled-back 1 0)])))

(define (alpha-check _)
  (let [scheme (fn [id nominal]
                 (core.TypeScheme [id] (core.TyFun (core.TyVar id) (core.TyAdt nominal [(core.TyVar id)]))))
        initial (scheme 1 "0123456789abcdef")]
    (if (and* (repair.compatible-schemes? initial (scheme 37 "0123456789abcdef"))
              (not (repair.compatible-schemes? initial (scheme 1 "0123456789abcdee"))))
      "alpha equivalent; nominal change rejected" "bad comparison")))
(define (rollback msg)
  (wire.encode-err -5 (wire.WireError -5 "harness-rolled-back" msg [])))
"#;

fn program() -> &'static Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let start = Instant::now();
        let dir = FixtureDir::new();
        let entry = dir.0.join("probe.gneiss");
        let source = format!("{DRIVER}\n(define old {OLD:?})\n(define fixed {FIXED:?})\n(define sibling {SIBLING:?})");
        fs::write(&entry, source).unwrap();
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let roots = ["harness", "compiler", "tools", "stdlib"].map(|p| root.join(p));
        let compiler = resolve::load_with_roots(&root.join("compiler/gneiss/compiler/cli.gneiss"), &roots).unwrap();
        let seed = infer::infer(&compiler).unwrap();
        let mut vm = Vm::new(compile::compile(&seed).unwrap());
        let mut args = vec!["emit-core".into()];
        for r in &roots { args.extend(["--root".into(), r.display().to_string()]); }
        args.push(entry.display().to_string());
        assert_eq!(vm.run(&DefId("gneiss.compiler.cli.main".into()), &args).unwrap(), 0, "{}", vm.stderr);
        let core = sexp::parse_core(0, &vm.stdout).unwrap();
        verify::verify(&core).unwrap();
        let program = compile::compile(&core).unwrap();
        eprintln!("One-time self-hosted compiler + verified harness build: {:?}", start.elapsed());
        program
    })
}

fn vm() -> Vm {
    let mut vm = Vm::new(program().clone());
    vm.initialize().unwrap();
    vm
}
fn invoke(vm: &mut Vm, function: &str, arg: &str) -> String {
    let f = vm.global(&DefId(format!("probe.{function}"))).unwrap();
    let arg = vm.string(arg);
    let value = vm.call(f, arg).unwrap();
    let Value::Heap(id) = value else {
        panic!("expected string")
    };
    let Object::String(text) = vm.heap.get(id) else {
        panic!("expected string")
    };
    text.clone()
}

#[test]
fn every_wire_operation_decodes_and_preserves_arguments() {
    let mut vm = vm();
    let examples = [
        "status",
        r#"eval (expr "1")"#,
        r#"call-root (root "f")"#,
        "list-roots",
        r#"release-root (root "r")"#,
        "shutdown",
        r#"format-source (source "x")"#,
        r#"define-form (module "a") (source "(define x 1)")"#,
        r#"undefine (module "a") (name "x")"#,
        r#"load-module (source "(module a)")"#,
        r#"load-project (sources (("a" "(module a)")))"#,
        "apply-edits (edits ())",
        "candidate-status (candidate 1)",
        r#"repair-define-form (candidate 1) (expected-gen 2) (module "a") (source "form")"#,
        "repair-edit (candidate 1) (expected-gen 2) (edits ())",
        r#"repair-replace-root (candidate 1) (expected-gen 2) (root "r") (expr "2")"#,
        r#"repair-release-root (candidate 1) (expected-gen 2) (root "r")"#,
        "repair-retry (candidate 1) (expected-gen 2)",
        "repair-rebase (candidate 1)",
        "repair-shelve (candidate 1) (expected-gen 2)",
        "repair-discard (candidate 1) (expected-gen 2)",
        r#"describe-symbol (module "a") (name "x")"#,
        r#"type-at (offset 0) (module "a")"#,
        r#"find-references (def "a.x")"#,
        r#"find-references (type-id "18446744073709551615")"#,
        "list-modules",
        r#"list-module (module "a")"#,
        r#"completions (module "a") (prefix "")"#,
        r#"inspect-root (root "r")"#,
        "inspect-gc (gc-id 4294967295)",
        "why-live (revision 16)",
        "gc-revisions",
        r#"expand-form (module "a") (source "(cond [:else 1])")"#,
        r#"graph-assert (entity "n") (pred "p") (val (VRef "d")) (layer :durable)"#,
        r#"graph-retract (entity "n") (pred "p") (val (VStr "s"))"#,
        r#"graph-promote (entity "n") (pred "p") (val (VInt 42))"#,
        r#"graph-query (clauses ((Clause (Var "n") (Const (VStr "p")) (Var "d"))))"#,
        r#"graph-reachable (entity "n") (pred "p") (depth 3)"#,
        r#"snapshot-push (label "A")"#,
        "snapshot-list",
        "snapshot-switch (snapshot 1)",
        "snapshot-pop",
        "harness-confirm",
        "list-tools",
        r#"invoke-tool (name "test") (args ("x" "4"))"#,
        r#"harness-edit (expected-gen 1) (core "core") (metadata "()") (root-plan "()")"#,
        "host-rollback",
        r#"snapshot-push "A""#,
        "snapshot-switch 1",
        r#"harness-edit 1 "core" "()" "()""#,
    ];
    for (id, body) in examples.iter().enumerate() {
        let op = body.split_whitespace().next().unwrap();
        assert_eq!(
            invoke(&mut vm, "decode", &format!("(req {id} {body})\n")),
            format!("(res {id} (ok {op}))\n"),
            "{body}"
        );
    }
    assert_eq!(
        invoke(
            &mut vm,
            "args",
            r#"(req 1 call-root (root "f") (args ("x" "y")) (arg "z") (expr "w") (module "a") (bind-root "out"))"#
        ),
        "f|x|y|z|w|a|out"
    );
    assert_eq!(
        invoke(
            &mut vm,
            "args",
            r#"(req 1 why-live (revision "18446744073709551615"))"#
        ),
        "18446744073709551615"
    );
}

#[test]
fn malformed_frames_report_canonical_errors_and_locations() {
    let mut vm = vm();
    let cases = [
        (
            r#"(req 3 status (extra :x))"#,
            r#"(res 0 (err parse-error "invalid identifier" (span ((file-id 0) (start 21) (end 23))) (location ((path nil) (file-id 0) (span ((file-id 0) (start 21) (end 23))) (line 1) (col 22)))))"#,
        ),
        (
            r#"(req 1 repair-unknown)"#,
            r#"(res 1 (err invalid-request "missing field candidate"))"#,
        ),
        (
            r#"(req 1 repair-unknown (candidate 1))"#,
            r#"(res 1 (err invalid-request "missing field expected-gen"))"#,
        ),
        (
            r#""#,
            r#"(res 0 (err invalid-request "expected one request"))"#,
        ),
        (
            r#"(req 8 status) ()"#,
            r#"(res 8 (err invalid-request "expected one request"))"#,
        ),
        (
            r#"[req 9 status]"#,
            r#"(res 0 (err invalid-request "expected parenthesized list"))"#,
        ),
        (
            r#"(req x status)"#,
            r#"(res 0 (err invalid-request "request id must be Int"))"#,
        ),
        (
            r#"(req 9 1)"#,
            r#"(res 9 (err invalid-request "operation must be atom"))"#,
        ),
        (
            r#"(req 8 eval (expr))"#,
            r#"(res 8 (err invalid-request "field must contain key and value"))"#,
        ),
        (
            r#"(req 8 eval ("expr" "42"))"#,
            r#"(res 8 (err invalid-request "field key must be atom"))"#,
        ),
        (
            r#"(req 8 eval (expr "1") (expr "2"))"#,
            r#"(res 8 (err invalid-request "duplicate field expr"))"#,
        ),
        (
            r#"(req -2 eval)"#,
            r#"(res -2 (err invalid-request "missing field expr"))"#,
        ),
        (
            r#"(req -2 eval (expr 1))"#,
            r#"(res -2 (err invalid-request "expected string"))"#,
        ),
        (
            r#"(req 1 unknown)"#,
            r#"(res 1 (err invalid-request "unknown operation unknown"))"#,
        ),
        (
            r#"(req 1 find-references)"#,
            r#"(res 1 (err invalid-request "supply exactly one of def or type-id"))"#,
        ),
        (
            r#"(req 8 apply-edits (edits (("a" "a") ("a" "b"))))"#,
            r#"(res 8 (err invalid-request "duplicate source key"))"#,
        ),
        (
            r#"(req 4 why-live (revision -1))"#,
            r#"(res 4 (err invalid-request "expected non-negative integer or decimal string"))"#,
        ),
        (
            r#"(req 4 why-live (revision "18446744073709551616"))"#,
            r#"(res 4 (err invalid-request "expected unsigned decimal integer"))"#,
        ),
        (
            r#"(req 8 status]"#,
            r#"(res 0 (err parse-error "mismatched closing delimiter" (span ((file-id 0) (start 13) (end 14))) (location ((path nil) (file-id 0) (span ((file-id 0) (start 13) (end 14))) (line 1) (col 14))) (title "SYNTAX ERROR") (notes ((note (location ((path nil) (file-id 0) (span ((file-id 0) (start 0) (end 1))) (line 1) (col 1))) (label "opened here"))))))"#,
        ),
        (
            r#"(req 8 status"#,
            r#"(res 0 (err parse-error "unclosed delimiter" (span ((file-id 0) (start 13) (end 13))) (location ((path nil) (file-id 0) (span ((file-id 0) (start 13) (end 13))) (line 1) (col 14))) (title "SYNTAX ERROR") (notes ((note (location ((path nil) (file-id 0) (span ((file-id 0) (start 0) (end 1))) (line 1) (col 1))) (label "opened here"))))))"#,
        ),
    ];
    for (input, expected) in cases {
        assert_eq!(
            invoke(&mut vm, "decode", input),
            format!("{expected}\n"),
            "{input}"
        );
    }
    let deep = "(".repeat(129);
    assert_eq!(
        invoke(&mut vm, "decode", &deep),
        "(res 0 (err parse-error \"request nesting exceeds 128\"))\n"
    );
}

#[test]
fn canonical_string_round_trip_and_rollback_frame() {
    let mut vm = vm();
    let text = "a\0\n\r\t\\\"\u{1b}🪨";
    let encoded = "\"a\\0\\n\\r\\t\\\\\\\"\u{1b}🪨\"";
    assert_eq!(
        invoke(&mut vm, "args", &format!("(req -5 eval (expr {encoded}))")),
        encoded
    );
    assert_eq!(
        invoke(&mut vm, "rollback", text),
        format!("(res -5 (err harness-rolled-back {encoded}))\n")
    );
}

fn location_in(file_id: u32, text: &str, offending: &str) -> (String, String) {
    let start = text.rfind(offending).unwrap();
    let end = start + offending.len();
    let line = text[..start].bytes().filter(|b| *b == b'\n').count() + 1;
    let col = text[..start].rsplit('\n').next().unwrap().chars().count() + 1;
    let span = format!("((file-id {file_id}) (start {start}) (end {end}))");
    let location = format!(
        "((path \"z.gneiss\") (file-id {file_id}) (span {span}) (line {line}) (col {col}))"
    );
    (span, location)
}

#[test]
fn compile_condition_uses_sorted_candidate_file_id_and_unicode_column() {
    let mut vm = vm();
    let text = "(module app)\n(define x (let [s \"λ\"] missing))";
    let (_, loc) = location_in(1, text, "missing");
    let needs = invoke(&mut vm, "check-source", text);
    assert!(
        needs.starts_with("(needs-repair (candidate 1) (base-gen 1) (conditions ((compile-error "),
        "{needs}"
    );
    assert!(
        needs.contains("unknown")
            && needs.contains("missing")
            && needs.contains(&format!("(location {loc})")),
        "{needs}"
    );
    let error = invoke(&mut vm, "retry-error", text);
    assert!(
        error.starts_with("(res 19 (err conditions-remain "),
        "{error}"
    );
    assert!(error.contains(&format!("(location {loc})")), "{error}");
    assert_eq!(
        invoke(&mut vm, "edit-retry", text),
        "((candidate 1) (base-gen 1) (status committed) (conditions ()))"
    );
}

#[test]
fn incompatible_caller_keeps_both_schemes_and_the_failing_call_site() {
    let mut vm = vm();
    let func = "((vars ()) (body (fun Int Int)))";
    for (body, offending, actual, scheme) in [
        (
            "(define (f x) (if (int= x 0) \"zero\" \"other\"))",
            "(f x)",
            "\"Int -> String\"",
            "((vars ()) (body (fun Int String)))",
        ),
        ("", "f", "nil", "nil"),
    ] {
        let text = format!("(module app)\n{body}\n{CALLER}");
        let (span, loc) = location_in(1, &text, offending);
        let result = invoke(&mut vm, "check-source", &text);
        let expected=format!("(incompatible-caller (def \"app.g\") (changed-target \"app.f\") (expected-scheme {func}) (actual-scheme {scheme}) (span {span}) (location {loc}) (expected-ty \"Int -> Int\") (actual-ty {actual}))");
        assert!(result.contains(&expected), "{expected}\n{result}");
        assert!(!result.contains("(compile-error"), "{result}");
        assert_eq!(
            invoke(&mut vm, "edit-retry", &text),
            "((candidate 1) (base-gen 1) (status committed) (conditions ()))"
        );
    }
}

#[test]
fn retained_obstacles_stage_checked_replacements_or_release() {
    let mut vm = vm();
    let needs = invoke(
        &mut vm,
        "check-source",
        "(module app) (define (f x) (str-byte-len x))",
    );
    let obstacle = r#"(live-closure-obstacle (root "callback") (path ((root "callback"))) (gc-id 7) (revision "99") (def nil) (changed-target (def "app.f")) (reason "callee changed"))"#;
    assert!(needs.contains(obstacle), "{needs}");
    assert_eq!(invoke(&mut vm, "stage-root", "release"), "release");
    assert_eq!(invoke(&mut vm, "stage-root", "(f \"ok\")"), "(f \"ok\")");
    let error = invoke(&mut vm, "stage-root", "missing");
    assert!(
        error.contains("err invalid-replacement")
            && error.contains("missing")
            && error.contains("((file-id 2) (start 0) (end 7))"),
        "{error}"
    );
}

#[test]
fn stale_generation_guards_and_rebase_of_shelved_candidate() {
    let mut vm = vm();
    let stale="(res 12 (err stale-generation \"stale generation: expected 1, active is 2 (rebase candidate first)\" (expected-gen 1) (gen 2)))\n";
    for case in ["stale-request", "stale-base"] {
        assert_eq!(invoke(&mut vm, "lifecycle", case), stale);
    }
    assert_eq!(
        invoke(&mut vm, "lifecycle", "unknown"),
        "(res 12 (err unknown-candidate \"unknown candidate #9\"))\n"
    );
    assert_eq!(
        invoke(&mut vm, "lifecycle", "shelved"),
        "((candidate 1) (base-gen 1) (status shelved) (conditions ()))"
    );
    assert_eq!(
        invoke(&mut vm, "lifecycle", "rebase"),
        format!("(module other) (define marker 2)|{FIXED}|2")
    );
    assert_eq!(
        invoke(&mut vm, "lifecycle", "discard"),
        "((candidate 1) (base-gen 2) (status discarded) (conditions ()))"
    );
}

#[test]
fn typed_payloads_preserve_wire_shape_and_nominal_identity() {
    let mut vm = vm();
    let cases = [
        ("published", r#"(published (gen 8) (updated-defs ("app.g")) (unchanged-defs ("app.f")))"#),
        ("eval", r#"((value "42") (kind int) (ty "Int") (gc-id nil) (stdout "hello\n") (stderr "") (gen 8) (revision "18446744073709551615"))"#),
        ("symbol", r#"((kind def) (canonical-name "app.g") (ty nil) (scheme ((vars (8)) (body (adt "18446744073709551615" ((var 8)))))) (type-decl nil) (location ((path nil) (file-id 7) (span ((file-id 7) (start 91) (end 100))) (line 3) (col 4))) (doc nil) (revision nil) (deps ((def "app.f" (expected-scheme ((vars ()) (body Int)))))) (dependents ()))"#),
        ("completion", r#"((completion (kind ctor) (label "Box") (detail nil) (doc "make one")))"#),
        ("bytes", r#"((kind bytes) (summary "<bytes len 512>") (ty "Bytes") (gc-id 12) (retaining-paths ()) (length 512) (backing-length 4096))"#),
        ("inspect", r#"((kind closure) (summary "closure") (ty nil) (gc-id 12) (retaining-paths (((root "callback")))) (code-id 9) (revision "999") (def "app.f") (span ((file-id 7) (start 91) (end 100))) (source-excerpt nil) (captures (((index 0) (name "x") (ty "Int") (summary "3") (gc-id nil)))))"#),
        ("gc", "((heap-freed 1) (revisions-freed 2) (code-chunks-freed 3) (snapshots-freed 4) (live-revisions 5) (live-code-chunks 6) (live-snapshots 7))"),
        ("notes", r#"(compile-error (message "bad") (span ((file-id 7) (start 91) (end 100))) (location nil) (title "title") (label "label") (hint "hint") (notes ((note (location ((path "mac") (file-id 7) (span ((file-id 7) (start 91) (end 100))) (line 3) (col 4))) (label "expanded here")))))"#),
        ("graph", r#"((("label" (VStr "def:x")) ("target" (VRef "def:x"))))"#),
        ("snapshots", r#"(snapshots ((4 8 "A" confirmed)))"#),
        ("tools", r#"((tool (name "expand") (doc "Expand a form") (params ((param (name "source") (ty "String") (doc "Input"))))))"#),
        ("expand", r#"(expanded (source "(if true 1 2)") (origins ()))"#),
        ("rollback", "(rolled-back (gen 1) (snapshot 0))"),
    ];
    for (operation, expected) in cases {
        assert_eq!(
            invoke(&mut vm, "payload", operation),
            expected,
            "{operation}"
        );
    }
}

#[test]
fn candidate_analysis_checks_nominal_identity_and_effectful_dependencies() {
    let mut vm = vm();
    assert_eq!(
        invoke(&mut vm, "alpha-check", ""),
        "alpha equivalent; nominal change rejected"
    );
    let source = "(module app) (define (write x) (io-println x)) (define side (write \"s\"))";
    let (span, location) = location_in(1, source, "write");
    let result = invoke(&mut vm, "retry-error", source);
    assert!(result.contains("(err conditions-remain "), "{result}");
    assert!(result.contains(&format!(r#"(message "live purity: app.side contains effectful dependency app.write") (span {span}) (location {location})"#)), "{result}");
}

#[test]
fn inserted_module_shifts_source_ids_in_byte_exact_repair_responses() {
    let mut vm = vm();
    let cases = [
        (
            "(module app)\n(define x (let [s \"λ\"] missing))",
            "missing",
            r#"(compile-error (message "unknown value `missing`") (span SPAN) (location LOCATION) (title "UNKNOWN VALUE"))"#,
        ),
        (
            "(module app)\n(define (f x) (if (int= x 0) \"a\" \"b\"))\n(define (g x) (+ (f x) 1))",
            "(f x)",
            r#"(incompatible-caller (def "app.g") (changed-target "app.f") (expected-scheme ((vars ()) (body (fun Int Int)))) (actual-scheme ((vars ()) (body (fun Int String)))) (span SPAN) (location LOCATION) (expected-ty "Int -> Int") (actual-ty "Int -> String"))"#,
        ),
        (
            "(module app)\n(define (g x) (+ (f x) 1))",
            "f",
            r#"(incompatible-caller (def "app.g") (changed-target "app.f") (expected-scheme ((vars ()) (body (fun Int Int)))) (actual-scheme nil) (span SPAN) (location LOCATION) (expected-ty "Int -> Int") (actual-ty nil))"#,
        ),
    ];
    for (text, offending, template) in cases {
        let (span, location) = location_in(2, text, offending);
        let condition = template
            .replace("SPAN", &span)
            .replace("LOCATION", &location);
        let expected = format!(
            "(res 5 (ok (needs-repair (candidate 1) (base-gen 1) (conditions ({condition})))))\n"
        );
        assert_eq!(invoke(&mut vm, "without-roots", text), expected);
    }
}
