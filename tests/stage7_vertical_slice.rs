//! Exercise both live heaps through the per-request Box-1 handler.
use gneiss::{
    core::{ir::CoreProgram, sexp::format_core},
    live::{
        kernel::{HarnessKernel, KernelConfig},
        CompiledProject, Frontend, LiveSession, ManifestStore, SeedFrontend, SelfHostedFrontend,
        ValueDetails,
    },
    project::discover_sysroot,
    resolve::resolve_source,
    types::infer::infer,
};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        OnceLock,
    },
};

const USER_PROGRAM: &str = "(module app) (define (f x) (+ x 1))";

fn boot_project() -> &'static CompiledProject {
    static PROJECT: OnceLock<CompiledProject> = OnceLock::new();
    PROJECT.get_or_init(|| {
        let root = discover_sysroot(Some(Path::new(env!("CARGO_MANIFEST_DIR")))).unwrap();
        let sources = [
            (
                "gneiss/harness/main.gneiss",
                include_str!("fixtures/stage7/vertical/main.gneiss"),
            ),
            (
                "gneiss/harness/channel.gneiss",
                include_str!("../harness/gneiss/harness/channel.gneiss"),
            ),
            (
                "gneiss/str-map.gneiss",
                include_str!("../stdlib/gneiss/str-map.gneiss"),
            ),
            (
                "gneiss/option.gneiss",
                include_str!("../stdlib/gneiss/option.gneiss"),
            ),
        ]
        .into_iter()
        .map(|(path, text)| (path.into(), text.into()))
        .collect();
        SelfHostedFrontend::new(&root, false)
            .unwrap()
            .compile_entry(&sources, "gneiss.harness.main")
            .unwrap()
    })
}

fn kernel(config: KernelConfig) -> HarnessKernel {
    let user =
        LiveSession::from_sources(BTreeMap::from([("app.gneiss".into(), USER_PROGRAM.into())]))
            .unwrap();
    HarnessKernel::new(user, boot_project().clone(), config).unwrap()
}

fn core(source: &str) -> CoreProgram {
    infer(&resolve_source(source).unwrap()).unwrap()
}

fn quote(text: &str) -> String {
    format!("{text:?}")
}

fn request(kernel: &mut HarnessKernel, frame: &str) -> String {
    let mut replies = kernel.handle_wire_request(frame);
    assert_eq!(replies.len(), 1, "{replies:?}");
    replies.pop().unwrap()
}

fn expect_payload(kernel: &mut HarnessKernel, frame: &str, field: &str) {
    let reply = request(kernel, frame);
    assert!(reply.contains(" (ok "), "{reply}");
    assert!(reply.contains(field), "expected {field:?} in {reply}");
}

fn eval_frame(id: i64, generation: u64, program: &CoreProgram, inputs: &str, bind: &str) -> String {
    format!(
        "(req {id} eval {generation} {} \"app.entry\" {inputs} {bind} 20000)",
        quote(&format_core(program))
    )
}

fn retain_closure(kernel: &mut HarnessKernel) {
    let program = core(&format!(
        "{USER_PROGRAM} (define entry (let [local 10] (fn [n] (f (+ n local)))))"
    ));
    expect_payload(
        kernel,
        &eval_frame(1, 1, &program, "()", "\"callback\""),
        "(root \"callback\")",
    );
}

fn call_closure(id: i64, generation: u64) -> String {
    let arg = core("(module app) (define arg 2)");
    format!(
        "(req {id} call-root {generation} \"callback\" {} \"app.arg\" nil 20000)",
        quote(&format_core(&arg))
    )
}

enum Handler {
    VersionB,
    Loop,
    LoopWithSignal(String),
}

fn stage_harness(id: i64, expected: u64, handler: Handler) -> String {
    let mut program = boot_project().core.clone();
    let text = match handler {
        Handler::VersionB => {
            let text = format_core(&program);
            assert_eq!(text.matches("pong-A").count(), 1);
            text.replace("pong-A", "pong-B")
        }
        Handler::Loop | Handler::LoopWithSignal(_) => {
            let announce = match handler {
                Handler::LoopWithSignal(path) => {
                    let rpc = format!("(kreq journal-append {} \"(entered)\")", quote(&path));
                    format!(
                        "(io-print {}) (let [reply (io-read-line ())] ())",
                        quote(&rpc)
                    )
                }
                _ => String::new(),
            };
            let replacement = core(&format!(
                "(module gneiss.harness.main)
                 (decl handle-payload : String -> String -> String -> Pair String [String])
                 (define (handle-payload state channel request)
                   (define (spin n) (spin n))
                   {announce}
                   (spin 0))"
            ));
            let def = replacement
                .defs
                .into_iter()
                .find(|def| def.id.0 == "gneiss.harness.main.handle-payload")
                .unwrap();
            let entry = program
                .defs
                .iter_mut()
                .find(|item| item.id == def.id)
                .unwrap();
            *entry = def;
            format_core(&program)
        }
    };
    format!(
        "(req {id} stage-harness {expected} {} \"()\" \"()\")",
        quote(&text)
    )
}

struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-stage7-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn compatible_user_edit_keeps_capture_and_release_reclaims_its_code() {
    let dir = TempDir::new();
    let manifest = ManifestStore::new(&dir.0);
    let mut kernel = kernel(KernelConfig {
        manifest: Some(manifest.clone()),
        ..KernelConfig::default()
    });
    retain_closure(&mut kernel);
    let (revision, code_id) = kernel.with_user(|user| {
        let details = user.inspect_root("callback").unwrap().details;
        let ValueDetails::Closure {
            revision,
            code_id,
            captures,
            ..
        } = details
        else {
            panic!("root must carry compiled closure code")
        };
        assert_eq!(captures.len(), 1);
        assert_eq!(captures[0].summary, "10");
        (revision, code_id)
    });
    expect_payload(
        &mut kernel,
        r#"(req 11 inspect-root "user" "callback" 1 4)"#,
        r#"(captures ("10"))"#,
    );
    expect_payload(
        &mut kernel,
        r#"(req 12 scan-obstacles "user" () ("app.f"))"#,
        "closure depends on removed or incompatible definition app.f",
    );
    let updated = USER_PROGRAM.replace("(+ x 1)", "(+ x 5)");
    let metadata = format!("(sources ((\"app.gneiss\" {})))", quote(&updated));
    expect_payload(
        &mut kernel,
        &format!(
            "(req 2 stage-user 1 {} {} \"()\")",
            quote(&format_core(&core(&updated))),
            quote(&metadata)
        ),
        "(gen 2)",
    );
    let restored = manifest
        .load(std::rc::Rc::new(SeedFrontend))
        .unwrap()
        .unwrap();
    assert_eq!(restored.active_gen.id.0, 2);
    kernel.with_user(|user| assert_eq!(restored.active_gen.revisions, user.active_gen.revisions));
    expect_payload(&mut kernel, &call_closure(3, 2), "(value \"17\")");
    // Supply the exact same closure as a typed synthetic input to a second eval.
    let mut use_callback =
        core("(module app) (define (placeholder n) (+ n 0)) (define entry (placeholder 2))");
    use_callback.defs.retain(|d| d.id.0 == "app.entry");
    let text = format_core(&use_callback).replace("app.placeholder", "$root.callback");
    expect_payload(
        &mut kernel,
        &format!(
            "(req 4 eval 2 {} \"app.entry\" ((\"callback\" \"$root.callback\")) nil 20000)",
            quote(&text)
        ),
        "(value \"17\")",
    );
    expect_payload(
        &mut kernel,
        "(req 5 gc-revisions \"user\")",
        "code-chunks-freed",
    );
    kernel.with_user(|user| {
        assert!(user.revisions.contains_key(&revision));
        assert!(user.vm.code_store.contains(code_id));
    });
    expect_payload(
        &mut kernel,
        "(req 6 release-root 2 \"callback\")",
        "callback",
    );
    expect_payload(
        &mut kernel,
        "(req 7 gc-revisions \"user\")",
        "(revisions-freed 1)",
    );
    kernel.with_user(|user| {
        assert!(!user.revisions.contains_key(&revision));
        assert!(!user.vm.code_store.contains(code_id));
    });
    expect_payload(&mut kernel, "(req 8 list-roots)", "(roots ())");
}

#[test]
fn next_request_uses_replaced_handler_and_preserves_user_closure() {
    let mut kernel = kernel(KernelConfig::default());
    retain_closure(&mut kernel);
    assert_eq!(
        request(&mut kernel, "(req 2 ping)"),
        "(res 2 (ok \"pong-A\"))"
    );
    expect_payload(
        &mut kernel,
        &stage_harness(3, 1, Handler::VersionB),
        "(gen 2)",
    );
    assert_eq!(
        request(&mut kernel, "(req 4 ping)"),
        "(res 4 (ok \"pong-B\"))"
    );
    expect_payload(&mut kernel, &call_closure(5, 1), "(value \"13\")");
}

#[test]
fn generation_guards_sandbox_and_durable_journal() {
    let mut kernel = kernel(KernelConfig::default());
    retain_closure(&mut kernel);
    let before = request(&mut kernel, "(req 9 status)");
    let entry = core("(module app) (define entry 9)");
    let stale = [
        format!(
            "(req 2 stage-user 0 {} \"()\" \"()\")",
            quote(&format_core(&core(USER_PROGRAM)))
        ),
        eval_frame(2, 0, &entry, "()", "\"callback\""),
        "(req 2 release-root 0 \"callback\")".into(),
    ];
    for frame in stale {
        assert_eq!(
            request(&mut kernel, &frame),
            "(res 2 (err stale-generation \"expected generation 0, active generation 1\"))"
        );
        assert_eq!(request(&mut kernel, "(req 9 status)"), before);
    }
    let sandbox = |source: &str| {
        format!(
            "(req 3 eval-sandbox {} \"app.run\" (()) 20000)",
            quote(&format_core(&core(source)))
        )
    };
    let output = request(&mut kernel, &sandbox(
        "(module app) (decl run : Unit -> Int) (define (run unit) (io-println \"out\") (io-eprintln \"err\") 42)"
    ));
    for field in [
        "(value \"42\")",
        "(stdout \"out\\n\")",
        "(stderr \"err\\n\")",
    ] {
        assert!(output.contains(field), "{output}");
    }
    for expr in ["(io-read-file \"forbidden\")", "(io-read-line ())"] {
        let src = format!(
            "(module app) (decl run : Unit -> Int) (define (run unit) (let [x {expr}] 42))"
        );
        let start = src.find(expr).unwrap();
        let end = start + expr.len();
        let reply = request(&mut kernel, &sandbox(&src));
        assert!(reply.contains(" (err runtime-trap "), "{reply}");
        assert!(
            reply.contains("host I/O is disabled in sandboxed evaluation"),
            "{reply}"
        );
        assert!(reply.contains(&format!("file 0:{start}..{end}")), "{reply}");
        assert_eq!(request(&mut kernel, "(req 9 status)"), before);
    }
    let edited = USER_PROGRAM.replace("(+ x 1)", "(+ x 20)");
    let published = format_core(&core(&edited));
    let replacement = format_core(&core(&format!("{edited} (define entry (f 2))")));
    let replace_callback = |input: &str, entry: &str| {
        let plan = format!(
            "((replace \"callback\" {} {} () 20000))",
            quote(input),
            quote(entry)
        );
        format!(
            "(req 10 stage-user 1 {} \"()\" {})",
            quote(&published),
            quote(&plan)
        )
    };
    assert_eq!(
        request(&mut kernel, &replace_callback(&published, "app.missing")),
        "(res 10 (err unknown-entry \"missing eval entry app.missing\"))"
    );
    assert_eq!(request(&mut kernel, "(req 9 status)"), before);
    expect_payload(&mut kernel, &call_closure(4, 1), "(value \"13\")");
    expect_payload(
        &mut kernel,
        &replace_callback(&replacement, "app.entry"),
        "(gen 2)",
    );
    expect_payload(
        &mut kernel,
        "(req 11 call-root 2 \"callback\" nil nil nil 20000)",
        "(value \"22\")",
    );

    let dir = TempDir::new();
    let journal = dir.0.join("knowledge.sexp");
    let path = quote(journal.to_str().unwrap());
    expect_payload(
        &mut kernel,
        &format!("(req 5 journal-append {path} \"(assert   1)\")"),
        "journal-written",
    );
    // A crash may cut a record between writes. Replay keeps the last committed
    // prefix and the following append repairs the tail.
    use std::io::Write;
    fs::OpenOptions::new()
        .append(true)
        .open(&journal)
        .unwrap()
        .write_all(b"(torn")
        .unwrap();
    assert_eq!(
        request(&mut kernel, &format!("(req 6 journal-read {path})")),
        "(res 6 (ok (entries ((assert 1)))))"
    );
    expect_payload(
        &mut kernel,
        &format!("(req 7 journal-append {path} \"(retract 1)\")"),
        "journal-written",
    );
    assert_eq!(
        request(&mut kernel, &format!("(req 6 journal-read {path})")),
        "(res 6 (ok (entries ((assert 1) (retract 1)))))"
    );
    expect_payload(
        &mut kernel,
        &format!("(req 7 journal-compact {path} \"((assert 2))\")"),
        "journal-written",
    );
    assert_eq!(
        request(&mut kernel, &format!("(req 8 journal-read {path})")),
        "(res 8 (ok (entries ((assert 2)))))"
    );
    assert_eq!(fs::read_to_string(journal).unwrap(), "(assert 2)\n");
}

#[test]
fn wire_rollback_interrupts_running_handler_ahead_of_queued_requests() {
    use std::{
        io::{pipe, BufRead, BufReader, Write},
        thread,
        time::{Duration, Instant},
    };

    let mut kernel = kernel(KernelConfig {
        harness_fuel: 100_000_000,
        probation_fuel: 100_000_000,
        ..KernelConfig::default()
    });
    retain_closure(&mut kernel);
    let dir = TempDir::new();
    let signal = dir.0.join("entered.sexp");
    let edit = stage_harness(
        40,
        1,
        Handler::LoopWithSignal(signal.to_string_lossy().into_owned()),
    );
    assert_eq!(request(&mut kernel, &edit), "(res 40 (ok (gen 2)))");
    let (incoming, mut client) = pipe().unwrap();
    let (outgoing, server) = pipe().unwrap();
    let caller = thread::spawn(move || {
        let mut replies = BufReader::new(outgoing).lines();
        writeln!(client, "(req 41 ping)").unwrap();
        // The handler durably appended this marker from inside the VM. This
        // distinguishes interrupting its loop from merely canceling a queue item.
        let until = Instant::now() + Duration::from_secs(5);
        while std::fs::read(&signal).as_deref().ok() != Some(b"(entered)\n")
            && Instant::now() < until
        {
            thread::sleep(Duration::from_millis(1));
        }
        writeln!(client, "(req 43 ping)\n(req 42 host-rollback)").unwrap();
        writeln!(client, "{}", call_closure(44, 1)).unwrap();
        drop(client); // EOF lets the worker close the reply pipe even on a failed assertion.
        assert_eq!(std::fs::read(&signal).unwrap(), b"(entered)\n");
        assert_eq!(
            replies.next().unwrap().unwrap(),
            "(res 41 (err harness-rolled-back \"harness request interrupted by host-rollback\"))"
        );
        assert_eq!(
            replies.next().unwrap().unwrap(),
            "(res 42 (ok (rolled-back (gen 1) (snapshot 0))))"
        );
        assert_eq!(replies.next().unwrap().unwrap(), "(res 43 (ok \"pong-A\"))");
        assert_eq!(
            replies.next().unwrap().unwrap(),
            "(res 44 (ok (value \"13\") (ty \"Int\") (stdout \"\") (stderr \"\") (root nil)))"
        );
    });
    kernel
        .serve_stream(BufReader::new(incoming), server)
        .unwrap();
    caller.join().unwrap();
}

#[test]
fn probation_watchdog_restores_confirmed_handler_across_successive_self_edits() {
    let mut kernel = kernel(KernelConfig {
        probation_fuel: 100_000,
        ..KernelConfig::default()
    });
    assert_eq!(
        request(&mut kernel, &stage_harness(45, 1, Handler::VersionB)),
        "(res 45 (ok (gen 2)))"
    );
    let stale = request(&mut kernel, &stage_harness(145, 1, Handler::Loop));
    assert!(
        stale.starts_with("(res 145 (err stale-generation "),
        "{stale}"
    );
    assert!(stale.contains("active generation 2"), "{stale}");
    assert_eq!(kernel.with_harness(|s| s.active_gen.id.0), 2);
    assert_eq!(
        request(&mut kernel, &stage_harness(46, 2, Handler::Loop)),
        "(res 46 (ok (gen 3)))"
    );
    assert_eq!(request(&mut kernel, "(req 47 ping)"), "(res 47 (err harness-rolled-back \"harness revision failed or exhausted fuel; rolled back to last known-good generation\"))");
    assert_eq!(kernel.with_harness(|session| session.active_gen.id.0), 1);
    assert_eq!(
        request(&mut kernel, "(req 48 ping)"),
        "(res 48 (ok \"pong-A\"))"
    );
}

#[test]
fn checkpoints_trace_old_handler_until_last_pin_is_removed() {
    use gneiss::vm::heap::{Object, Value};
    let mut kernel = kernel(KernelConfig::default());
    expect_payload(&mut kernel, "(req 49 status)", "(gen 1)");
    let (old_state, epoch) = kernel.with_harness(|s| {
        let Value::Heap(id) = s.roots["state"].value else {
            panic!("expected User VM summary")
        };
        (id, s.vm.heap.alloc_generation(id).unwrap())
    });
    let (a, chunks) = kernel.with_harness(|s| {
        let def = gneiss::core::ir::DefId("gneiss.harness.main.handle-request".into());
        let revision = s.active_gen.revisions[&def];
        (revision, s.revisions[&revision].code_ids.clone())
    });
    assert!(!chunks.is_empty());
    assert_eq!(
        request(&mut kernel, "(req 50 snapshot-push \"A\")"),
        "(res 50 (ok (snapshot 1) (gen 1)))"
    );
    expect_payload(
        &mut kernel,
        &format!(
            "(req 150 stage-user 1 {} \"()\" \"()\")",
            quote(&format_core(&core(USER_PROGRAM)))
        ),
        "(gen 2)",
    );
    assert_eq!(
        request(&mut kernel, &stage_harness(51, 1, Handler::VersionB)),
        "(res 51 (ok (gen 2)))"
    );
    expect_payload(&mut kernel, "(req 151 status)", "(gen 2)");
    assert_eq!(
        request(&mut kernel, "(req 52 ping)"),
        "(res 52 (ok \"pong-B\"))"
    );
    expect_payload(
        &mut kernel,
        "(req 152 snapshot-list)",
        r#"(1 1 "A" confirmed)"#,
    );
    expect_payload(
        &mut kernel,
        &format!(r#"(req 153 why-live "harness" "{}")"#, a.0),
        "(pinned-generation (gen 1)",
    );
    expect_payload(
        &mut kernel,
        &format!(
            r#"(req 154 inspect-gc "harness" ({} "{}") 1 32)"#,
            old_state.0, epoch
        ),
        "(kok (gen 1)",
    );
    let gc = request(&mut kernel, "(req 53 gc-revisions \"harness\")");
    assert!(gc.starts_with("(res 53 (ok "), "{gc}");
    kernel.with_harness(|s| {
        assert!(s.revisions.contains_key(&a));
        assert!(chunks.iter().all(|id| s.vm.code_store.contains(*id)));
        assert_ne!(s.roots["state"].value, Value::Heap(old_state));
        assert!(matches!(s.vm.heap.get_with_gen(old_state, epoch), Some(Object::String(summary)) if summary.starts_with("(kok (gen 1)")));
    });
    assert_eq!(
        request(&mut kernel, "(req 54 snapshot-switch 1)"),
        "(res 54 (ok (snapshot 1) (gen 1)))"
    );
    kernel.with_harness(|s| {
        let Value::Heap(id) = s.roots["state"].value else { panic!("expected refreshed summary") };
        assert!(matches!(s.vm.heap.get(id), Object::String(summary) if summary.starts_with("(kok (gen 2)")));
    });
    assert_eq!(
        request(&mut kernel, "(req 55 ping)"),
        "(res 55 (ok \"pong-A\"))"
    );
    assert_eq!(
        request(&mut kernel, "(req 56 snapshot-pop)"),
        "(res 56 (ok (snapshot 1) (gen 1)))"
    );
    // pop restores its removed checkpoint. Once B is active and confirmed,
    // A is neither active, last-known-good, nor in the snapshot stack.
    assert_eq!(
        request(&mut kernel, &stage_harness(57, 1, Handler::VersionB)),
        "(res 57 (ok (gen 3)))"
    );
    assert_eq!(
        request(&mut kernel, "(req 155 harness-confirm)"),
        "(res 155 (ok (gen 3)))"
    );
    assert_eq!(
        request(&mut kernel, "(req 58 ping)"),
        "(res 58 (ok \"pong-B\"))"
    );
    let gc = request(&mut kernel, "(req 59 gc-revisions \"harness\")");
    assert!(gc.starts_with("(res 59 (ok "), "{gc}");
    kernel.with_harness(|s| {
        assert!(!s.revisions.contains_key(&a));
        assert!(chunks.iter().all(|id| !s.vm.code_store.contains(*id)));
        assert!(s.vm.heap.get_with_gen(old_state, epoch).is_none());
        assert_eq!(s.vm.stdout, "");
        assert!(s.vm.stack.is_empty());
        assert!(s.vm.active_frame_codes().is_empty());
    });
}
