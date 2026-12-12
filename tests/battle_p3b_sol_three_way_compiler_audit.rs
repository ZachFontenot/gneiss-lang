//! VM, native AOT and ES2022 differential tests at the Phase 3 backend boundary.
use gneiss::{
    backend::{cranelift, js, link, lower::lower_program, perceus::perceus_pass},
    core::{
        ir::DefId,
        sexp::{format_core, parse_core},
    },
    resolve,
    span::Span,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

struct Fixture {
    dir: PathBuf,
    source: PathBuf,
    started: Instant,
}

impl Fixture {
    fn new(text: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gneiss-p3b-sol2-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let fixture = Self {
            source: dir.join("audit.gneiss"),
            dir,
            started: Instant::now(),
        };
        fs::write(&fixture.source, text).unwrap();
        fixture
    }

    fn build(&self, target: &str, name: &str) -> PathBuf {
        let path = self.dir.join(name);
        let result = output(
            cli("build")
                .args(["--target", target, "-o"])
                .arg(&path)
                .arg(&self.source),
        );
        assert_eq!(
            result.status.code(),
            Some(0),
            "{target} build: {}",
            describe(&result)
        );
        assert!(
            result.stdout.is_empty() && result.stderr.is_empty(),
            "{target} build: {}",
            describe(&result)
        );
        path
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
        eprintln!(
            "{}: {:?}",
            std::thread::current().name().unwrap_or("audit"),
            self.started.elapsed()
        );
    }
}

fn cli(subcommand: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    command
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .env_remove("GNEISS_FUEL")
        .args([
            subcommand,
            "--frontend",
            "seed",
            "--no-stdlib",
            "--no-cache",
        ]);
    command
}

fn bun() -> Command {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".bun/bin/bun");
    Command::new(if home.is_file() { home } else { "bun".into() })
}

fn output(command: &mut Command) -> Output {
    command
        .output()
        .unwrap_or_else(|error| panic!("{command:?}: {error}"))
}

fn stderr(result: &Output) -> &str {
    std::str::from_utf8(&result.stderr).unwrap()
}

fn describe(result: &Output) -> String {
    format!(
        "{}; stdout={:?}; stderr={:?}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        stderr(result)
    )
}

#[derive(Clone, Copy)]
struct TrapSite<'a> {
    reason: &'a str,
    slice: &'a str,
}

fn trap_span(text: &str, trap: TrapSite<'_>, args: &[&str]) -> Span {
    let (start, _) = text
        .match_indices(trap.slice)
        .next()
        .expect("missing trap site");
    assert_eq!(
        text.match_indices(trap.slice).count(),
        1,
        "ambiguous trap site"
    );
    let span = Span::new(0, start, start + trap.slice.len());
    let resolved = resolve::resolve_source(text).unwrap();
    let core = infer::infer(&resolved).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    let actual = vm
        .run(
            &DefId("audit.main".into()),
            &args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>(),
        )
        .unwrap_err();
    assert!(actual.message.contains(trap.reason), "{actual:?}");
    assert_eq!(actual.span, span);
    span
}

struct Run<'a> {
    args: &'a [&'a str],
    code: i32,
    stdout: &'a str,
    trap: Option<TrapSite<'a>>,
    min_reuse: u64,
}

fn check(text: &str, runs: &[Run<'_>], with_js: bool, workers: &[&str]) {
    let fixture = Fixture::new(text);
    let mut failures = Vec::new();
    // Run the VM first so a fixture/type error cannot be mistaken for a backend bug.
    let oracles: Vec<_> = runs
        .iter()
        .map(|run| {
            let vm = output(
                cli("run")
                    .args(["--workers", "1"])
                    .arg(&fixture.source)
                    .arg("--")
                    .args(run.args),
            );
            assert_eq!(
                (vm.status.code(), vm.stdout.as_slice()),
                (Some(run.code), run.stdout.as_bytes()),
                "VM: {}",
                describe(&vm)
            );
            let span = run.trap.map(|trap| {
                assert!(
                    stderr(&vm).contains("RUNTIME TRAP") && stderr(&vm).contains(trap.reason),
                    "VM: {}",
                    describe(&vm)
                );
                trap_span(text, trap, run.args)
            });
            if span.is_none() {
                assert!(vm.stderr.is_empty(), "VM: {}", describe(&vm));
            }
            (vm, span)
        })
        .collect();

    let js = with_js.then(|| fixture.build("js", "audit.mjs"));
    if let Some(script) = &js {
        for (run, (vm, span)) in runs.iter().zip(&oracles) {
            let result = output(bun().arg(script).arg("--").args(run.args));
            if (result.status.code(), &result.stdout, &result.stderr)
                != (vm.status.code(), &vm.stdout, &vm.stderr)
            {
                failures.push(format!(
                    "JS {:?}: expected {}; got {}",
                    run.args,
                    describe(vm),
                    describe(&result)
                ));
            }
            if let Some(span) = span {
                let probe = js_trap_probe(&fixture, script, run.args);
                let expected = format!("{}:{}:{}\n", span.file_id, span.start, span.end);
                let expected_stdout = format!("{}{expected}", run.stdout);
                if !probe.status.success()
                    || !probe.stderr.is_empty()
                    || probe.stdout != expected_stdout.as_bytes()
                {
                    failures.push(format!(
                        "JS {:?}: expected trap span {expected:?}; probe {}",
                        run.args,
                        describe(&probe)
                    ));
                }
            }
        }
    }

    let exe = fixture.build("native", "audit");
    for (run, (vm, span)) in runs.iter().zip(&oracles) {
        for worker_count in workers {
            let result = output(
                Command::new(&exe)
                    .env("GNEISS_WORKERS", worker_count)
                    .env("GNEISS_RT_STATS", "1")
                    .env_remove("GNEISS_FUEL")
                    .args(run.args),
            );
            let err = stderr(&result);
            let (diagnostic, stats) = err.rsplit_once("reuse_hits=").unwrap_or((err, ""));
            let hits = stats
                .strip_suffix(" live_allocs=0\n")
                .and_then(|n| n.parse::<u64>().ok());
            let (diagnostic, native_span) =
                if let Some((before, site)) = diagnostic.rsplit_once("trap_span=") {
                    (before, Some(site))
                } else {
                    (diagnostic, None)
                };
            let expected_span =
                span.map(|site| format!("{}:{}..{}\n", site.file_id, site.start, site.end));
            // Scheduler instrumentation appears before the language diagnostic.
            let active_workers = diagnostic
                .strip_prefix("active_workers=")
                .and_then(|active| active.split_once('\n'))
                .and_then(|(count, rest)| Some((count.parse::<u32>().ok()?, rest)));
            let diagnostic = active_workers.map_or(diagnostic, |(_, rest)| rest);
            // Each concurrency fixture has a single child, seeded on a peer
            // in the four-worker configuration.
            let ran_on_peer = active_workers.is_some_and(|(count, _)| count >= 2);
            if (
                result.status.code(),
                &result.stdout,
                diagnostic.as_bytes(),
                native_span,
            ) != (
                vm.status.code(),
                &vm.stdout,
                vm.stderr.as_slice(),
                expected_span.as_deref(),
            ) || hits.is_none_or(|hits| hits < run.min_reuse)
                || (*worker_count == "4" && !ran_on_peer)
            {
                failures.push(format!(
                    "native ({worker_count} workers) {:?}: expected {}, trap span {expected_span:?}, live_allocs=0, reuse_hits>={}, peer required={}; got {}",
                    run.args, describe(vm), run.min_reuse, *worker_count == "4", describe(&result)
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn js_trap_probe(fixture: &Fixture, script: &Path, args: &[&str]) -> Output {
    // The generated CLI installs this I/O adapter before calling main. In
    // import mode install the same adapter, then inspect the exported trap.
    let mut instrumented = fs::read_to_string(script).unwrap();
    instrumented.push_str("\n$fs = await import('node:fs');\n");
    fs::write(fixture.dir.join("span-app.mjs"), instrumented).unwrap();
    let probe = fixture.dir.join("probe.mjs");
    fs::write(
        &probe,
        r#"
import { main, GneissTrap } from "./span-app.mjs";
try {
  main(process.argv.slice(2));
  throw Error("expected GneissTrap");
} catch (e) {
  if (!(e instanceof GneissTrap)) throw e;
  process.stdout.write(e.span.join(":") + "\n");
}
"#,
    )
    .unwrap();
    output(bun().arg(probe).args(args))
}

fn main_source(body: &str) -> String {
    format!("(module audit)\n(decl main : [String] -> Int)\n(define (main args) {body})")
}

#[test]
fn wide_indirect_tail_calls_in_forked_coroutine() {
    // With the context, enter and step put 12 and 16 words on the stack
    // respectively on ARM64 and x86-64. Both saturate through Tail adapters.
    let text = r#"(module audit)
      (decl step : Int -> Int -> Int -> Int -> Int -> Int -> Int -> Int ->
                   Int -> Int -> Int -> Int -> Int -> Int -> Int -> Int ->
                   Int -> Int -> Int -> Int -> Int -> Int)
      (define (step n a b c d e f g h i j k l m o p q r t lo hi)
        (if (int= n 0)
          (if (and (int= lo -9223372036854775808) (int= hi 9223372036854775807))
            (vec-fold (fn [acc x] (+ (* acc 3) x)) 0 [a b c d e f g h i j k l m o p q r t])
            0)
          (let [next (step (- n 1) a b c d e f g h i j k l m o p q r t lo)]
            (next hi))))
      (decl enter : Int -> Int -> Int -> Int -> Int -> Int -> Int -> Int ->
                    Int -> Int -> Int -> Int -> Int -> Int -> Int -> Int -> Int -> Int)
      (define (enter n a b c d e f g h i j k l m o lo hi)
        (step n a b c d e f g h i j k l m o 15 16 17 18 lo hi))
      (decl main : [String] -> Int)
      (define (main args)
        (match (with-switch (fn [s]
          (let [h (fiber-fork s (fn [_]
                    (fiber-yield ())
                    (let [start (enter 8192 1 2 3 4 5 6 7 8 9 10 11 12 13 14
                                   -9223372036854775808)]
                      (start 9223372036854775807))))]
            (fiber-await h))))
          [(Ok (Ok n)) (io-println (int->str n)) 42]
          [_ 0]))"#;
    check(
        text,
        &[Run {
            args: &[],
            code: 42,
            stdout: "290565357\n",
            trap: None,
            min_reuse: 0,
        }],
        false,
        &["1", "4", "auto"],
    );
}

#[test]
fn map_callback_tail_applies_primitive_pap() {
    let text = main_source(
        r#"
      (let [run (fn [f x] (f x))
            quot (/ 84)]
        (vec-len (vec-map (fn [x]
          (io-print (int->str x))
          (int->str (run quot x))) [2 0 4])))"#,
    );
    check(
        &text,
        &[Run {
            args: &[],
            code: 1,
            stdout: "20",
            trap: Some(TrapSite {
                reason: "division by zero",
                slice: "(f x)",
            }),
            min_reuse: 0,
        }],
        true,
        &["1"],
    );
}

#[test]
fn fold_overapplies_returned_primitive_pap() {
    let text = main_source(
        r#"
      (let [division (fn [acc] (/ acc))
            choose (fn [acc] (io-println (int->str acc)) (division acc))]
        (vec-fold choose 9223372036854775807 [1 0 -9223372036854775808]))"#,
    );
    check(
        &text,
        &[Run {
            args: &[],
            code: 1,
            stdout: "9223372036854775807\n9223372036854775807\n",
            trap: Some(TrapSite {
                reason: "division by zero",
                slice: "(vec-fold choose 9223372036854775807 [1 0 -9223372036854775808])",
            }),
            min_reuse: 0,
        }],
        true,
        &["1"],
    );
}

#[test]
fn nested_joins_reuse_case_shell_and_unwind_boxed_roots() {
    let text = r#"(module audit)
      (define-type Box Empty (Boxed Int String))
      (decl rewrite : Bool -> Box -> Box)
      (define (rewrite fail box)
        (match box
          [Empty Empty]
          [(Boxed lo label)
            (let [next (if (int= lo -9223372036854775808)
                         (let [hi (if fail (+ 9223372036854775807 1) 9223372036854775807)]
                           (Boxed hi label))
                         Empty)]
              next)]))
      (decl main : [String] -> Int)
      (define (main args)
        (let [first (rewrite false (Boxed -9223372036854775808 "first"))
              second (rewrite (int= (vec-len args) 1) (Boxed -9223372036854775808 "é😀"))]
          (match (Pair first second)
            [(Pair (Boxed 9223372036854775807 "first") (Boxed 9223372036854775807 label))
              (io-println label) 42]
            [_ 0])))"#;
    check(
        text,
        &[
            Run {
                args: &[],
                code: 42,
                stdout: "é😀\n",
                trap: None,
                min_reuse: 1,
            },
            Run {
                args: &["trap"],
                code: 1,
                stdout: "",
                trap: Some(TrapSite {
                    reason: "Int overflow",
                    slice: "(+ 9223372036854775807 1)",
                }),
                min_reuse: 1,
            },
        ],
        true,
        &["1"],
    );
}

#[test]
fn nested_unique_case_fields_keep_both_shells_reusable() {
    let text = r#"(module audit)
      (define-type Child (Inner Int))
      (define-type Parent (Outer Child String))
      (decl rewrite : Parent -> Parent)
      (define (rewrite parent)
        (match parent
          [(Outer child label)
            (let [updated (match child [(Inner x) (Inner (bit-not x))])]
              (Outer updated label))]))
      (decl main : [String] -> Int)
      (define (main args)
        (match (rewrite (Outer (Inner -9223372036854775808) "updated"))
          [(Outer (Inner 9223372036854775807) label) (io-println label) 42]
          [_ 0]))"#;
    // Parent and child are uniquely owned. Moving the projected child out of
    // its parent's reserved shell lets the inner Reset reuse it too.
    check(
        text,
        &[Run {
            args: &[],
            code: 42,
            stdout: "updated\n",
            trap: None,
            min_reuse: 2,
        }],
        true,
        &["1"],
    );
}

#[test]
fn pass_two_initializes_switch_and_channel_before_main() {
    let text = r#"(module audit)
      (decl inbox : Chan Int)
      (define inbox (let [_ (io-print "channel:")] (chan-make 1)))
      (decl prepared : Result FiberError (Result FiberError (Result ChanError Unit)))
      (define prepared (prepare inbox))
      (decl prepare : Chan Int -> Result FiberError (Result FiberError (Result ChanError Unit)))
      (define (prepare c)
        (with-switch (fn [s]
          (switch-on-release s (fn [_] (io-print "release:")))
          (let [h (fiber-fork s (fn [_]
                    (fiber-yield ()) (io-print "send:") (chan-send c 42)))]
            (fiber-await h)))))
      (decl main : [String] -> Int)
      (define (main args)
        (match prepared
          [(Ok (Ok (Ok ())))
            (match (chan-try-recv inbox)
              [(Some (Ok n)) (io-print "main") n]
              [_ 0])]
          [_ 0]))"#;
    check(
        text,
        &[Run {
            args: &[],
            code: 42,
            stdout: "channel:send:release:main",
            trap: None,
            min_reuse: 0,
        }],
        false,
        &["1", "4", "auto"],
    );
}

#[test]
fn pass_two_trap_stops_initialization_and_drops_prior_globals() {
    let text = r#"(module audit)
      (decl ready : [String])
      (define ready (let [_ (io-print "é:ready:")] ["root"]))
      (decl broken : Int)
      (define broken (prepare ready))
      (decl later : Int)
      (define later (let [_ (io-print "later:")] broken))
      (decl prepare : [String] -> Int)
      (define (prepare roots)
        (io-print (vec-get 0 roots))
        (let [big -9223372036854775808]
          (+ (/ (vec-len roots) 0) big)))
      (decl main : [String] -> Int)
      (define (main args) (io-print "main") later)"#;
    check(
        text,
        &[Run {
            args: &[],
            code: 1,
            stdout: "é:ready:root",
            trap: Some(TrapSite {
                reason: "division by zero",
                slice: "(/ (vec-len roots) 0)",
            }),
            min_reuse: 0,
        }],
        true,
        &["1"],
    );
}

#[test]
fn literal_case_escapes_and_exact_wide_values() {
    let text = main_source(
        r#"
      (let [strings (vec-map (fn [s] (match s
                      ["\n" "newline"] ["\"" "quote"] ["\\" "slash"] ["\0" "nul"]
                      ["\0x" "nul-x"] ["é😀\u{2028}\u{2029}" "unicode"] [_ "miss"]))
                    ["\n" "\"" "\\" "\0" "\0x" "é😀\u{2028}\u{2029}" "é😀"])
            chars (vec-map (fn [c] (match c
                      [#\u{0} "zero"] [#\newline "line"] [#\u{22} "dblquote"]
                      [#\u{5c} "backslash"] [#\u{10ffff} "maxchar"] [#\😀 "astral"]
                      [_ "miss"]))
                    [#\u{0} #\newline #\u{22} #\u{5c} #\u{10ffff} #\😀 #\λ])
            ints (vec-map (fn [n] (match n
                     [-9223372036854775808 "min"] [9223372036854775807 "max"]
                     [9223372036854775806 "max-1"] [2305843009213693952 "boxed"]
                     [2305843009213693951 "immediate"] [_ "miss"]))
                   [-9223372036854775808 9223372036854775807 9223372036854775806
                    2305843009213693952 2305843009213693951 -9223372036854775807])]
        (vec-fold (fn [_ line] (io-println line)) ()
          (vec-concat strings (vec-concat chars ints)))
        42)"#,
    );
    check(&text, &[Run {
        args: &[], code: 42,
        stdout: "newline\nquote\nslash\nnul\nnul-x\nunicode\nmiss\nzero\nline\ndblquote\nbackslash\nmaxchar\nastral\nmiss\nmin\nmax\nmax-1\nboxed\nimmediate\nmiss\n",
        trap: None, min_reuse: 0
    }], true, &["1"]);
}

#[test]
fn js_reserved_names_survive_globals_shadowing_and_capture() {
    let text = r#"(module audit)
      (decl class : Int -> Int) (define (class default) (+ default 1))
      (decl default : Int) (define default (class 1))
      (decl function : Int -> Int) (define (function eval) (+ eval default))
      (decl eval : Int -> Int) (define (eval arguments) (function arguments))
      (decl arguments : Int) (define arguments (eval 3))
      (decl constructor : Int -> Int) (define (constructor proto) (+ proto arguments))
      (decl proto : Int) (define proto (constructor 2))
      (decl foo-bar? : Int -> Int) (define (foo-bar? a->b) (+ a->b proto))
      (decl a->b : Int -> Int) (define (a->b x+1) (foo-bar? x+1))
      (decl x+1 : Int) (define x+1 (a->b 4))
      (decl main : [String] -> Int)
      (define (main args)
        (let [class class default default function function eval eval arguments arguments
              constructor constructor proto proto foo-bar? foo-bar? a->b a->b x+1 x+1
              closure (fn [x+1]
                (match (Pair (class x+1) default)
                  [(Pair default class)
                    (+ (function default)
                       (+ (eval class)
                          (+ arguments (+ (constructor proto) (+ (foo-bar? 1) (a->b 2))))))]))]
          (io-println (int->str (closure x+1)))
          42))"#;
    check(
        text,
        &[Run {
            args: &[],
            code: 42,
            stdout: "52\n",
            trap: None,
            min_reuse: 0,
        }],
        true,
        &["1"],
    );
}

#[test]
fn js_proto_name_survives_verified_core_global_load() {
    // The seed lexer reserves leading underscores. Core DefIds are strings;
    // rename the definition, exact dependencies and references together.
    let text = r#"(module audit)
      (decl prototype : Int)
      (define prototype 42)
      (decl main : [String] -> Int)
      (define (main args) prototype)"#;
    let fixture = Fixture::new(text);
    let resolved = resolve::resolve_source(text).unwrap();
    let core = infer::infer(&resolved).unwrap();
    let renamed = format_core(&core).replace(r#""audit.prototype""#, r#""audit.__proto__""#);
    let core = parse_core(0, &renamed).unwrap();
    let proto = DefId("audit.__proto__".into());
    assert!(core.defs.iter().any(|def| def.id == proto));
    let entry = DefId("audit.main".into());
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&entry, &[]).unwrap(), 42);
    let lir = lower_program(&core).unwrap();
    let script = fixture.dir.join("audit.mjs");
    fs::write(&script, js::emit(&lir, &entry, &resolved.sources).unwrap()).unwrap();
    let object = cranelift::emit(&perceus_pass(&lir).unwrap(), &entry, &resolved.sources).unwrap();
    let executable = fixture.dir.join("audit");
    link::link(&object, &executable).unwrap();
    for (backend, result, expected_stderr) in [
        ("JS", output(bun().arg(script)), ""),
        (
            "native",
            output(
                Command::new(executable)
                    .env("GNEISS_WORKERS", "1")
                    .env("GNEISS_RT_STATS", "1")
                    .env_remove("GNEISS_FUEL"),
            ),
            "reuse_hits=0 live_allocs=0\n",
        ),
    ] {
        assert_eq!(
            (
                result.status.code(),
                result.stdout.as_slice(),
                stderr(&result)
            ),
            (Some(42), vm.stdout.as_bytes(), expected_stderr),
            "{backend}: {}",
            describe(&result)
        );
    }
}
