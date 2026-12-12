//! L10 and LN7: real CLI transports, canonical framing, and transactional wire behavior.
use gneiss::{
    core::ir::Literal,
    syntax::lexer::{read, Sexp, SexpKind},
    vm::heap::GcId,
};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver},
    },
    time::{Duration, Instant},
};

// Each test thread owns its compiler cache and removes it on thread teardown.
struct TestCache(PathBuf);
impl TestCache {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-server-cache-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for TestCache {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
thread_local! {
    static CACHE: TestCache = TestCache::new();
}

struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = Self(std::env::temp_dir().join(format!(
            "gneiss-server-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )));
        fs::create_dir_all(&dir.0).unwrap();
        dir
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
struct Process(Child);
impl Process {
    fn spawn(args: &[&str]) -> Self {
        Self(
            Command::new(env!("CARGO_BIN_EXE_gneiss"))
                .arg("serve")
                .env("GNEISS_NO_CACHE", "0")
                .env("GNEISS_CACHE_DIR", CACHE.with(|cache| cache.0.clone()))
                .env_remove("GNEISS_FRONTEND")
                .env_remove("GNEISS_HOME")
                .env_remove("GNEISS_LIB")
                .args(args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        )
    }
    fn wire(&mut self) -> Wire {
        Wire::new(self.0.stdout.take().unwrap(), self.0.stdin.take().unwrap())
    }
    fn finish(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if let Some(status) = self.0.try_wait().unwrap() {
                let mut stderr = String::new();
                self.0
                    .stderr
                    .take()
                    .unwrap()
                    .read_to_string(&mut stderr)
                    .unwrap();
                assert_eq!(status.code(), Some(0), "{stderr}");
                assert!(stderr.is_empty(), "{stderr}");
                return;
            }
            assert!(
                Instant::now() < deadline,
                "server failed to exit after shutdown"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
fn lines(reader: impl Read + Send + 'static) -> Receiver<String> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(reader).lines() {
            match line {
                Ok(line) => match tx.send(format!("{line}\n")) {
                    Ok(()) => (),
                    Err(_) => break,
                },
                Err(_) => break,
            }
        }
    });
    rx
}
struct Wire {
    writer: Box<dyn Write>,
    responses: Receiver<String>,
    next: i64,
    socket: Option<TcpStream>,
}
impl Wire {
    fn new(reader: impl Read + Send + 'static, writer: impl Write + 'static) -> Self {
        Self {
            writer: Box::new(writer),
            responses: lines(reader),
            next: 1,
            socket: None,
        }
    }
    fn tcp(port: u64) -> Self {
        let socket = TcpStream::connect(("127.0.0.1", port as u16)).unwrap();
        socket.set_nodelay(true).unwrap();
        let mut wire = Self::new(socket.try_clone().unwrap(), socket.try_clone().unwrap());
        wire.socket = Some(socket);
        wire
    }
    fn raw(&mut self, request: &str) -> Response {
        writeln!(self.writer, "{request}").unwrap();
        self.writer.flush().unwrap();
        Response::parse(
            self.responses
                .recv_timeout(Duration::from_secs(20))
                .expect("server response before timeout"),
        )
    }
    fn request(&mut self, body: &str) -> Response {
        let id = self.next;
        self.next += 1;
        let response = self.raw(&format!("(req {id} {body})"));
        assert_eq!(
            number(&list(&response.tree)[1]),
            id as u64,
            "{}",
            response.text
        );
        response
    }
    fn ok(&mut self, body: &str) -> Response {
        let response = self.request(body);
        assert_eq!(
            list(&list(&response.tree)[2]).len(),
            2,
            "one success payload: {}",
            response.text
        );
        assert_eq!(
            list(&list(&response.tree)[2])[0].atom(),
            Some("ok"),
            "{}",
            response.text
        );
        response
    }
    fn error(&mut self, body: &str, code: &str) {
        self.request(body).error(code);
    }
    fn eval(&mut self, expr: &str, expected: &str) {
        let response = self.ok(&format!("eval (expr {})", quote(expr)));
        assert_eq!(
            string(response.field("value")),
            expected,
            "{}",
            response.text
        );
    }
}
impl Drop for Wire {
    fn drop(&mut self) {
        if let Some(socket) = &self.socket {
            let _ = socket.shutdown(std::net::Shutdown::Both);
        }
    }
}
struct Response {
    text: String,
    tree: Sexp,
}
impl Response {
    fn parse(text: String) -> Self {
        assert!(text.ends_with('\n'));
        assert_eq!(text.bytes().filter(|b| *b == b'\n').count(), 1, "{text}");
        let mut forms = read(0, &text)
            .unwrap_or_else(|error| panic!("noncanonical response {text:?}: {error}"));
        assert_eq!(forms.len(), 1, "{text}");
        Self {
            text,
            tree: forms.remove(0),
        }
    }
    fn field(&self, name: &str) -> &Sexp {
        find(&self.tree, name).unwrap_or_else(|| panic!("missing {name}: {}", self.text))
    }
    fn number(&self, name: &str) -> u64 {
        number(self.field(name))
    }
    fn contains(&self, expected: &str) {
        assert!(
            self.text.contains(expected),
            "expected {expected:?}: {}",
            self.text
        );
    }
    fn error(&self, code: &str) -> &str {
        let body = list(&list(&self.tree)[2]);
        assert_eq!(body[0].atom(), Some("err"), "{}", self.text);
        assert_eq!(body[1].atom(), Some(code), "{}", self.text);
        let message = string(&body[2]);
        assert!(!message.is_empty());
        message
    }
}
fn list(sexp: &Sexp) -> &[Sexp] {
    match &sexp.kind {
        SexpKind::List(_, xs) => xs,
        _ => panic!("expected list: {sexp:?}"),
    }
}
fn find<'a>(sexp: &'a Sexp, name: &str) -> Option<&'a Sexp> {
    if let SexpKind::List(_, xs) = &sexp.kind {
        if xs.first().and_then(Sexp::atom) == Some(name) {
            return xs.get(1);
        }
        xs.iter().find_map(|x| find(x, name))
    } else {
        None
    }
}
fn number(sexp: &Sexp) -> u64 {
    match &sexp.kind {
        SexpKind::Lit(Literal::Int(n)) => u64::try_from(*n).unwrap(),
        SexpKind::Lit(Literal::String(n)) => n.parse().unwrap(),
        _ => panic!("expected number: {sexp:?}"),
    }
}
fn string(sexp: &Sexp) -> &str {
    match &sexp.kind {
        SexpKind::Lit(Literal::String(s)) => s,
        _ => panic!("expected string: {sexp:?}"),
    }
}
fn quote(text: &str) -> String {
    format!(
        "\"{}\"",
        text.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
            .replace('\r', "\\r")
            .replace('\t', "\\t")
    )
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

#[test]
fn l10_stdio_updates_info_inspection_and_output_isolation() {
    let _timing = Timing::new("stdio updates/info");
    let dir = TempDir::new();
    fs::create_dir(dir.0.join("libs")).unwrap();
    fs::write(
        dir.0.join("libs/math.gneiss"),
        "(module math) (export delta) (define delta 1)",
    )
    .unwrap();
    let source = "(module app) (import math [delta]) (import gneiss.int-map as im) (define (inc x) (+ x delta))";
    let entry = dir.0.join("entry.gneiss");
    fs::write(&entry, source).unwrap();
    let mut process = Process::spawn(&[
        "--stdio",
        "--root",
        dir.0.join("libs").to_str().unwrap(),
        entry.to_str().unwrap(),
    ]);
    let mut wire = process.wire();
    wire.ok("status").contains("(gen 1)");
    wire.eval("None", "None");
    wire.eval(r"#\a", r"#\a");
    wire.eval(r#"(im.insert 1 "a" im.empty)"#, r#"{1 => "a"}"#);
    let expression = "(+\n \"x\" 1)";
    let err = wire.request(&format!("eval (expr {})", quote(expression)));
    assert_eq!(
        err.error("invalid-request"),
        "The 1st argument to `+` has the wrong type: expected `Int`, got `String`"
    );
    assert_eq!(string(err.field("title")), "TYPE MISMATCH");
    assert_eq!(string(err.field("label")), "expected `Int`, got `String`");
    assert_eq!(
        string(err.field("hint")),
        "Parse a `String` as an `Int` with `str->int` (returns `Option Int`)."
    );
    let location = err.field("location");
    assert_eq!(number(find(location, "line").unwrap()), 2);
    assert_eq!(number(find(location, "col").unwrap()), 2);
    assert_eq!((err.number("start"), err.number("end")), (4, 7));

    let output = wire.ok(&format!(
        "eval (module \"app\") (expr {})",
        quote("(let [] (io-println \"hi\") (io-eprintln \"diagnostic\") 7)")
    ));
    assert_eq!(string(output.field("stdout")), "hi\n");
    assert_eq!(string(output.field("stderr")), "diagnostic\n");
    assert_eq!(string(output.field("value")), "7");
    wire.ok("eval (module \"app\") (expr \"inc\") (bind-root \"cb\")");
    assert_eq!(
        string(
            wire.ok("call-root (module \"app\") (root \"cb\") (args (\"1\"))")
                .field("value")
        ),
        "2"
    );
    assert_eq!(
        string(
            wire.ok(&format!(
                "call-root (root \"cb\") (args ({}))",
                quote("1 ; trailing comment")
            ))
            .field("value")
        ),
        "2"
    );
    wire.ok("list-roots").contains("(name \"cb\")");
    wire.ok("define-form (module \"app\") (source \"(define (inc x) (+ x 10))\")")
        .contains("published");
    assert_eq!(
        string(
            wire.ok("call-root (root \"cb\") (arg \"1\")")
                .field("value")
        ),
        "11"
    );
    wire.ok("describe-symbol (module \"app\") (name \"inc\")")
        .contains("app.inc");
    wire.ok(&format!(
        "type-at (module \"app\") (offset {})",
        source.find("(+").unwrap()
    ))
    .contains("Int");
    wire.ok("find-references (def \"math.delta\")");
    wire.ok("list-modules").contains("app");
    wire.ok("list-module (module \"app\")").contains("inc");
    wire.ok("completions (module \"app\") (prefix \"in\")")
        .contains("inc");
    let closure = wire
        .ok("eval (module \"app\") (expr \"(let [k 3] (fn [x] (+ k x)))\") (bind-root \"saved\")");
    let gc = closure.number("gc-id");
    let revision = string(closure.field("revision")).to_owned();
    wire.ok("inspect-root (root \"saved\")").contains("k");
    wire.ok(&format!("inspect-gc (gc-id \"{gc}\")"))
        .contains("k");
    wire.ok(&format!("why-live (revision {})", quote(&revision)))
        .contains("saved");
    wire.ok("load-module (source \"(module extra) (define answer 9)\")")
        .contains("published");
    wire.ok("apply-edits (edits ((\"extra\" \"(module extra) (define answer 10)\")))")
        .contains("published");
    wire.ok("release-root (root \"saved\")")
        .contains("released");
    wire.ok("release-root (root \"cb\")");
    wire.ok("gc-revisions");
    wire.ok("load-project (sources ((\"fresh\" \"(module fresh) (define answer 42)\")))")
        .contains("published");
    wire.eval("answer", "42");
    wire.ok("undefine (module \"fresh\") (name \"answer\")")
        .contains("published");
    wire.ok("shutdown").contains("(shutdown true)");
    process.finish();
}

#[test]
fn l10_wire_atomic_repairs_stale_generation_and_rebase() {
    let _timing = Timing::new("wire repairs");
    let mut process = Process::spawn(&["--stdio"]);
    let mut wire = process.wire();
    wire.ok("load-project (sources ((\"app\" \"(module app) (define (f x) (+ x 1)) (define (g x) (+ (f x) 1)) (define-type Box (Box Int))\")))");
    let candidate =
        wire.ok("define-form (module \"app\") (source \"(define (f x) (int->str x))\")");
    candidate.contains("needs-repair");
    candidate.contains("app.g");
    let id = candidate.number("candidate");
    let base = candidate.number("base-gen");
    wire.eval("(g 1)", "3");
    wire.ok(&format!("candidate-status (candidate \"{id}\")"))
        .contains("app.g");
    wire.error(
        &format!("repair-retry (candidate {id}) (expected-gen {base})"),
        "conditions-remain",
    );
    let stale = wire.request(&format!("repair-retry (candidate {id}) (expected-gen 0)"));
    assert_eq!(
        stale.error("stale-generation"),
        format!("stale generation: expected 0, active is {base} (rebase candidate first)")
    );
    assert_eq!(stale.number("expected-gen"), 0);
    assert_eq!(stale.number("gen"), base);
    wire.ok(&format!("repair-define-form (candidate {id}) (expected-gen \"{base}\") (module \"app\") (source \"(define (g x) (match (str->int (f x)) [(Some n) n] [None 0]))\")"));
    wire.ok("define-form (module \"app\") (source \"(define sibling 99)\")");
    wire.error(
        &format!("repair-retry (candidate {id}) (expected-gen {base})"),
        "stale-generation",
    );
    wire.ok(&format!("repair-rebase (candidate {id})"));
    let current = wire.ok("status").number("gen");
    wire.ok(&format!(
        "repair-retry (candidate {id}) (expected-gen {current})"
    ));
    wire.eval("(g 123)", "123");
    wire.eval("sibling", "99");
    wire.ok("eval (expr \"(Box 42)\") (bind-root \"b\")");
    let candidate =
        wire.ok("define-form (module \"app\") (source \"(define-type Box (Box Int String))\")");
    candidate.contains("needs-repair");
    candidate.contains("\"b\"");
    let id = candidate.number("candidate");
    let base = candidate.number("base-gen");
    wire.ok(&format!("repair-replace-root (candidate {id}) (expected-gen {base}) (root \"b\") (module \"app\") (expr {})", quote("(Box 42 \"ok\")")));
    wire.ok(&format!(
        "repair-retry (candidate {id}) (expected-gen {base})"
    ));
    wire.eval("(match b [(Box n text) n])", "42");
    wire.ok("inspect-root (root \"b\")").contains("Box");
    wire.ok("shutdown");
    process.finish();
}

#[test]
fn repair_conditions_resolve_candidate_files_and_readable_types() {
    let _timing = Timing::new("wire repair locations");
    let dir = TempDir::new();
    let entry = dir.0.join("z-app.gneiss");
    let path = entry.to_str().unwrap();
    let source = "(module app)\n(define (f x) (+ x 1))\n(define (g x) (+ (f x) 1))";
    fs::write(&entry, source).unwrap();
    let mut process = Process::spawn(&["--stdio", path]);
    let mut wire = process.wire();
    let edited = source.replace("(+ x 1)", "(int->str x)");
    // The new file sorts before app: resolving against the active generation
    // would select the wrong file id and the old byte offsets.
    let earlier = dir.0.join("a-extra.gneiss");
    let candidate = wire.ok(&format!(
        "apply-edits (edits (({} {}) ({} {})))",
        quote(path),
        quote(&edited),
        quote(earlier.to_str().unwrap()),
        quote("(module extra) (define marker 0)")
    ));
    let id = candidate.number("candidate");
    let base = candidate.number("base-gen");
    let assert_caller = |response: &Response| {
        response.contains("incompatible-caller");
        response.contains("(expected-ty \"Int -> Int\")");
        response.contains("(actual-ty \"Int -> String\")");
        response.contains("expected-scheme");
        response.contains("actual-scheme");
        let location = response.field("location");
        assert_eq!(string(find(location, "path").unwrap()), path);
        assert_eq!(number(find(location, "file-id").unwrap()), 1);
        assert_eq!(number(find(location, "line").unwrap()), 3);
        let start = number(find(location, "start").unwrap()) as usize;
        let end = number(find(location, "end").unwrap()) as usize;
        assert_eq!(&edited[start..end], "(f x)");
        assert_eq!(number(find(location, "col").unwrap()), 18);
    };
    assert_caller(&candidate);
    assert_caller(&wire.ok(&format!("candidate-status (candidate {id})")));
    let remaining = wire.request(&format!(
        "repair-retry (candidate {id}) (expected-gen {base})"
    ));
    let count = list(remaining.field("conditions")).len();
    let message = remaining.error("conditions-remain");
    assert_eq!(
        message,
        format!("candidate #{id} still has {count} unresolved condition(s)")
    );
    assert!(!message.contains("CompileError {") && !message.contains("Diagnostic {"));
    assert_caller(&remaining);
    assert_caller(&wire.ok(&format!("repair-rebase (candidate {id})")));
    assert_caller(&wire.ok(&format!(
        "repair-define-form (candidate {id}) (expected-gen {base}) (module \"app\") (source \"(define helper 2)\")"
    )));
    wire.ok(&format!(
        "repair-discard (candidate {id}) (expected-gen {base})"
    ));

    let broken =
        "(module app)\n; λ ensures offsets count bytes\n(define (bad x) (if true 7 false))";
    let candidate = wire.ok(&format!(
        "load-module (path {}) (source {})",
        quote(path),
        quote(broken)
    ));
    candidate.contains("compile-error");
    assert_eq!(string(candidate.field("title")), "TYPE MISMATCH");
    assert_eq!(
        string(candidate.field("message")),
        "The branches of `if` disagree: `then` has type `Int`, `else` has type `Bool`"
    );
    assert_eq!(
        string(candidate.field("label")),
        "expected `Int`, got `Bool`"
    );
    let location = candidate.field("location");
    assert_eq!(string(find(location, "path").unwrap()), path);
    assert_eq!(number(find(location, "line").unwrap()), 3);
    assert_eq!(number(find(location, "col").unwrap()), 28);
    let start = number(find(location, "start").unwrap()) as usize;
    let end = number(find(location, "end").unwrap()) as usize;
    assert_eq!(&broken[start..end], "false");
    let notes = list(candidate.field("notes"));
    assert_eq!(notes.len(), 1);
    assert_eq!(list(&notes[0])[0].atom(), Some("note"));
    assert_eq!(
        string(find(&notes[0], "label").unwrap()),
        "The `then` branch has type `Int`"
    );
    let related = find(&notes[0], "location").unwrap();
    assert_eq!(string(find(related, "path").unwrap()), path);
    assert_eq!(number(find(related, "line").unwrap()), 3);
    assert_eq!(number(find(related, "col").unwrap()), 26);
    let start = number(find(related, "start").unwrap()) as usize;
    let end = number(find(related, "end").unwrap()) as usize;
    assert_eq!(&broken[start..end], "7");
    wire.ok(&format!(
        "repair-discard (candidate {}) (expected-gen {base})",
        candidate.number("candidate")
    ));
    let nominal = "(module app)\n(define-type Box (Box Int))\n(define (f x) (Box x))\n(define (g x) (+ (f x) 1))";
    let candidate = wire.ok(&format!(
        "load-module (path {}) (source {})",
        quote(path),
        quote(nominal)
    ));
    candidate.contains("(actual-ty \"Int -> Box\")");
    candidate.contains("(expected-ty \"Int -> Int\")");
    wire.ok(&format!(
        "repair-discard (candidate {}) (expected-gen {base})",
        candidate.number("candidate")
    ));
    let removed = wire.ok("undefine (module \"app\") (name \"f\")");
    removed.contains("incompatible-caller");
    removed.contains("(actual-ty nil)");
    removed.contains("(actual-scheme nil)");
    assert_eq!(
        string(find(removed.field("location"), "path").unwrap()),
        path
    );
    wire.ok("shutdown");
    process.finish();
}

#[test]
fn wire_inspect_gc_rejects_reclaimed_handle_after_slot_reuse() {
    let _timing = Timing::new("wire heap slot reuse");
    let mut process = Process::spawn(&["--stdio", "--frontend", "seed", "--no-stdlib"]);
    let mut wire = process.wire();
    let old = wire.ok(r#"eval (expr "(fn [x] (+ x 1))") (bind-root "r")"#);
    let old_id = GcId(old.number("gc-id"));
    let rebound = wire.ok(r#"eval (expr "(fn [x] (+ x 2))") (bind-root "r")"#);
    assert_ne!(GcId(rebound.number("gc-id")).slot(), old_id.slot());
    assert!(wire.ok("gc-revisions").number("heap-freed") > 0);

    let closure = "(fn [x] (* x k))";
    let source = format!("(decl scale : Int -> Int) (define scale (let [k 3] {closure}))");
    wire.ok(&format!(
        "define-form (module \"user\") (source {})",
        quote(&source)
    ))
    .contains("published");
    let new = wire.ok(r#"eval (expr "scale") (bind-root "scale_root")"#);
    let new_id = GcId(new.number("gc-id"));
    assert_eq!(new_id.slot(), old_id.slot());
    assert_ne!(new_id, old_id);
    let stale = wire.request(&format!("inspect-gc (gc-id {})", old_id.0));
    assert_eq!(
        stale.error("unknown-gc-id"),
        format!("unknown gc-id {}", old_id.0)
    );
    let inspected = wire.ok(&format!("inspect-gc (gc-id {})", new_id.0));
    assert_eq!(inspected.number("gc-id"), new_id.0);
    assert_eq!(inspected.field("kind").atom(), Some("closure"));
    assert_eq!(string(inspected.field("source-excerpt")), closure);
    wire.ok("shutdown");
    process.finish();
}

#[test]
fn ln7_invalid_requests_preserve_session_and_return_exact_codes() {
    let _timing = Timing::new("invalid wire requests");
    let mut process = Process::spawn(&["--stdio"]);
    let mut wire = process.wire();
    for (request, code) in [
        ("(req 1", "parse-error"),
        (")", "parse-error"),
        ("(foo 1)", "invalid-request"),
    ] {
        wire.raw(request).error(code);
        wire.eval("(+ 20 22)", "42");
    }
    for (body, code) in [
        ("nope", "invalid-request"),
        ("eval", "invalid-request"),
        ("eval (expr 12)", "invalid-request"),
        ("eval (module \"missing\") (expr \"1\")", "unknown-module"),
        (
            "describe-symbol (module \"user\") (name \"missing\")",
            "unknown-symbol",
        ),
        ("inspect-root (root \"missing\")", "unknown-root"),
        ("call-root (root \"missing\")", "unknown-root"),
        ("candidate-status (candidate 999)", "unknown-candidate"),
        ("inspect-gc (gc-id 4294967295)", "unknown-gc-id"),
        (
            "type-at (module \"user\") (offset 999999)",
            "offset-out-of-range",
        ),
        (
            "repair-retry (candidate 999) (expected-gen 0)",
            "stale-generation",
        ),
    ] {
        wire.error(body, code);
        wire.eval("(+ 20 22)", "42");
    }
    for prefix in ["", "#\\\" "] {
        wire.raw(&format!("{prefix}{}", "(".repeat(256)))
            .error("parse-error");
        wire.eval("42", "42");
    }
    wire.error(
        &format!("eval (expr {})", quote(&"(".repeat(256))),
        "invalid-request",
    );
    for (body, code) in [
        ("eval (expr \"1\") (expr \"2\")", "invalid-request"),
        ("eval (expr)", "invalid-request"),
        ("type-at (module \"user\") (offset 0)", "no-expression"),
    ] {
        wire.error(body, code);
        wire.eval("42", "42");
    }
    let trapped = wire.request(&format!("eval (expr {})", quote("(panic \"boom\")")));
    trapped.error("runtime-trap");
    trapped.contains("boom");
    assert_eq!(trapped.number("start"), 0);
    assert_eq!(trapped.number("end"), 14);
    wire.eval("42", "42");
    wire.ok("find-references (type-id \"18446744073709551615\")");
    wire.ok("why-live (revision \"18446744073709551615\")");
    assert_eq!(
        wire.request("inspect-gc (gc-id \"18446744073709551615\")")
            .error("unknown-gc-id"),
        "unknown gc-id 18446744073709551615"
    );
    wire.ok("status").contains("(gen 1)");
    wire.ok("shutdown");
    process.finish();
}

#[test]
fn l10_tcp_ready_handshake_and_session_survives_reconnect() {
    let _timing = Timing::new("TCP reconnect");
    let mut process = Process::spawn(&["--listen", "127.0.0.1:0"]);
    let ready = Response::parse(
        lines(process.0.stdout.take().unwrap())
            .recv_timeout(Duration::from_secs(20))
            .unwrap(),
    );
    assert_eq!(list(&ready.tree)[0].atom(), Some("server-ready"));
    let port = ready.number("port");
    {
        let mut wire = Wire::tcp(port);
        wire.writer.write_all(b"\xff\n").unwrap();
        wire.writer.flush().unwrap();
        Response::parse(
            wire.responses
                .recv_timeout(Duration::from_secs(20))
                .unwrap(),
        )
        .error("parse-error");
        wire.eval("(+ 2 3)", "5");
        wire.ok("define-form (module \"user\") (source \"(define answer 42)\")");
        wire.ok("describe-symbol (module \"user\") (name \"answer\")")
            .contains("Int");
    }
    let mut wire = Wire::tcp(port);
    wire.eval("answer", "42");
    wire.ok("status").contains("(gen 2)");
    wire.ok("shutdown");
    process.finish();
}

#[test]
fn serve_rejects_invalid_flags_and_non_loopback_listeners() {
    let _timing = Timing::new("serve flags");
    for (args, reason) in [
        (vec![], "exactly one"),
        (vec!["--stdio", "--listen", "127.0.0.1:0"], "exactly one"),
        (vec!["--listen"], "--listen"),
        (vec!["--stdio", "--root"], "--root"),
        (vec!["--listen", "0.0.0.0:0"], "loopback"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
            .arg("serve")
            .env_remove("GNEISS_FRONTEND")
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty());
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn manifest_persists_publications_and_atomic_repair_commits_across_restart() {
    let _timing = Timing::new("manifest restart");
    let dir = TempDir::new();
    let manifest = dir.0.join("manifest");
    let entry = dir.0.join("entry.gneiss");
    fs::write(
        &entry,
        "(module app) (define (f x) (+ x 1)) (define (g x) (+ (f x) 1))",
    )
    .unwrap();
    let args = [
        "--stdio",
        "--manifest",
        manifest.to_str().unwrap(),
        entry.to_str().unwrap(),
    ];
    let mut first = Process::spawn(&args);
    let mut wire = first.wire();
    wire.ok("define-form (module \"app\") (source \"(define saved 73)\")");
    let candidate =
        wire.ok("define-form (module \"app\") (source \"(define (f x) (int->str x))\")");
    let id = candidate.number("candidate");
    let base = candidate.number("base-gen");
    wire.ok(&format!("repair-define-form (candidate {id}) (expected-gen {base}) (module \"app\") (source \"(define (g x) (match (str->int (f x)) [(Some n) n] [None 0]))\")"));
    wire.ok(&format!(
        "repair-retry (candidate {id}) (expected-gen {base})"
    ));
    let generation = wire.ok("status").number("gen");
    let committed = fs::read_to_string(manifest.join("manifest.gneiss-gen")).unwrap();
    assert!(committed.contains("str->int"));
    wire.ok("shutdown");
    first.finish();
    drop(wire);
    // Existing manifest takes precedence even if the original entry has disappeared.
    fs::remove_file(&entry).unwrap();
    let mut second = Process::spawn(&args);
    let mut wire = second.wire();
    assert_eq!(wire.ok("status").number("gen"), generation);
    wire.eval("saved", "73");
    wire.eval("(g 1234)", "1234");
    wire.ok("shutdown");
    second.finish();
}

#[test]
fn wire_repair_edit_release_shelve_and_discard_dispatch() {
    let _timing = Timing::new("repair lifecycle");
    let mut process = Process::spawn(&["--stdio"]);
    let mut wire = process.wire();
    wire.ok("define-form (module \"user\") (source \"(define (f x) (+ x 1))\")");
    wire.ok("eval (expr \"f\") (bind-root \"cb\")");
    let candidate = wire.ok("define-form (module \"user\") (source \"(define (f x) (not x))\")");
    let id = candidate.number("candidate");
    let base = candidate.number("base-gen");
    wire.ok(&format!(
        "repair-shelve (candidate {id}) (expected-gen {base})"
    ));
    wire.ok(&format!("candidate-status (candidate {id})"))
        .contains("shelved");
    wire.ok(&format!("repair-rebase (candidate {id})"));
    wire.ok(&format!(
        "repair-discard (candidate {id}) (expected-gen {base})"
    ));
    wire.ok(&format!("candidate-status (candidate {id})"))
        .contains("discarded");
    wire.eval("(cb 1)", "2");
    let candidate = wire.ok("define-form (module \"user\") (source \"(define (f x) (not x))\")");
    let id = candidate.number("candidate");
    wire.ok(&format!("repair-edit (candidate {id}) (expected-gen {base}) (edits ((\"user\" \"(module user) (define (f x) (not x)) (define answer 42)\")))"));
    wire.ok(&format!(
        "repair-release-root (candidate {id}) (expected-gen {base}) (root \"cb\")"
    ));
    wire.ok(&format!(
        "repair-retry (candidate {id}) (expected-gen {base})"
    ));
    wire.error("inspect-root (root \"cb\")", "unknown-root");
    wire.eval("(f false)", "true");
    wire.eval("answer", "42");
    wire.ok("shutdown");
    process.finish();
}

#[test]
fn no_entry_load_module_discovers_search_root_imports() {
    let _timing = Timing::new("no-entry root imports");
    let dir = TempDir::new();
    fs::create_dir(dir.0.join("helpers")).unwrap();
    fs::write(
        dir.0.join("helpers/math.gneiss"),
        "(module helpers.math) (export answer) (define answer 42)",
    )
    .unwrap();
    let mut process = Process::spawn(&["--stdio", "--root", dir.0.to_str().unwrap()]);
    let mut wire = process.wire();
    let status = wire.ok("status");
    status.contains("(gen 1)");
    status.contains("(modules 1)");
    status.contains("(open-candidates ())");
    wire.ok(&format!(
        "load-module (source {})",
        quote("(module app) (import helpers.math [answer]) (define result (+ answer 1))")
    ))
    .contains("published");
    assert_eq!(
        string(
            wire.ok("eval (module \"app\") (expr \"result\")")
                .field("value")
        ),
        "43"
    );
    wire.ok("shutdown");
    process.finish();
}

#[test]
fn broken_entry_opens_located_candidate_and_repairs_into_generation_two() {
    let _timing = Timing::new("broken entry startup");
    let dir = TempDir::new();
    let entry = dir.0.join("broken.gneiss");
    let path = entry.to_str().unwrap();
    for (broken, reason, offending, line, col) in [
        (
            "(module app)\n(define answer (+ 1 true))",
            "2nd argument to `+` has the wrong type",
            "true",
            2,
            21,
        ),
        (
            "(module app)\n(import missing [answer])",
            "module not found: missing",
            "(import missing [answer])",
            2,
            1,
        ),
        (
            "(module app)\n(define)",
            "incomplete definition",
            "(define)",
            2,
            1,
        ),
    ] {
        fs::write(&entry, broken).unwrap();
        let mut process = Process::spawn(&["--stdio", path]);
        let mut wire = process.wire();
        let status = wire.ok("status");
        status.contains("(gen 1)");
        status.contains("(candidates 1) (open-candidates (1))");
        wire.eval("(+ 1 2)", "3");
        let candidate = wire.ok("candidate-status (candidate 1)");
        candidate.contains("compile-error");
        candidate.contains(reason);
        let location = candidate.field("location");
        assert_eq!(string(find(location, "path").unwrap()), path);
        assert_eq!(number(find(location, "line").unwrap()), line);
        assert_eq!(number(find(location, "col").unwrap()), col);
        let start = number(find(location, "start").unwrap()) as usize;
        let end = number(find(location, "end").unwrap()) as usize;
        assert_eq!(&broken[start..end], offending);
        wire.ok(&format!(
            "repair-edit (candidate 1) (expected-gen 1) (edits (({} {})))",
            quote(path),
            quote("(module app) (define answer 42)")
        ));
        wire.ok("repair-retry (candidate 1) (expected-gen 1)")
            .contains("committed");
        let status = wire.ok("status");
        status.contains("(gen 2)");
        status.contains("(candidates 0) (open-candidates ())");
        wire.eval("answer", "42");
        wire.ok("shutdown");
        process.finish();
    }
}

#[test]
fn nonexistent_entry_is_a_startup_error() {
    let _timing = Timing::new("missing entry startup");
    let dir = TempDir::new();
    let entry = dir.0.join("nonexistent.gneiss");
    let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .args(["serve", "--stdio", entry.to_str().unwrap()])
        .env_remove("GNEISS_FRONTEND")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains(entry.to_str().unwrap()), "{stderr}");
    assert!(stderr.contains("No such file"), "{stderr}");
}

#[test]
fn p2_2_stdio_read_line_traps_without_consuming_protocol() {
    let _timing = Timing::new("P2-2");
    let mut process = Process::spawn(&["--stdio"]);
    let mut wire = process.wire();
    writeln!(
        wire.writer,
        "(req 1 eval (expr \"(io-read-line ())\"))\n(req 2 status)"
    )
    .unwrap();
    wire.writer.flush().unwrap();
    let response = Response::parse(
        wire.responses
            .recv_timeout(Duration::from_secs(20))
            .unwrap(),
    );
    assert!(response
        .error("runtime-trap")
        .contains("io-read-line is unavailable in non-interactive live eval"));
    assert_eq!(response.number("line"), 1);
    assert_eq!(response.number("col"), 1);
    assert_eq!(response.number("start"), 0);
    assert_eq!(response.number("end"), "(io-read-line ())".len() as u64);
    let status = Response::parse(
        wire.responses
            .recv_timeout(Duration::from_secs(20))
            .unwrap(),
    );
    assert_eq!(number(&list(&status.tree)[1]), 2);
    assert_eq!(status.number("roots"), 0);
    wire.next = 3;
    wire.ok("shutdown");
    process.finish();
}

#[test]
fn p2_5_live_format_source_preserves_session_after_diagnostic() {
    let _timing = Timing::new("P2-5");
    let mut process = Process::spawn(&["--stdio", "--no-cache"]);
    let mut wire = process.wire();
    let formatted = wire.ok(&format!(
        "format-source (source {})",
        quote("(define   x  1)")
    ));
    assert_eq!(string(formatted.field("source")), "(define x 1)\n");
    let malformed = "(define x\n";
    let response = wire.request(&format!("format-source (source {})", quote(malformed)));
    assert!(response
        .error("invalid-request")
        .contains("unclosed delimiter"));
    assert_eq!(response.number("line"), 2);
    assert_eq!(response.number("col"), 1);
    response.contains(&format!("(start {})", malformed.len()));
    response.contains(&format!("(end {})", malformed.len()));
    let again = wire.ok(&format!(
        "format-source (source {})",
        quote("(define   y  2)")
    ));
    assert_eq!(string(again.field("source")), "(define y 2)\n");
    wire.eval("(+ 1 2)", "3");
    wire.ok("shutdown");
    process.finish();
}

// One workflow runs through both the direct kernel protocol and the real stdio
// transport. Existing suites own the individual transaction edge cases.
fn frontend_workflow(mut request: impl FnMut(&str) -> Response, curated: bool) {
    let source = "(module app)\n(define (f x) (+ x 1))\n(define (g x) (+ (f x) 1))\n(define (unwrap value) (match value [None 0] [(Some item) (+ item 1)]))";
    let mut ok = |body: &str| {
        let response = request(body);
        assert_eq!(
            list(&list(&response.tree)[2])[0].atom(),
            Some("ok"),
            "{}",
            response.text
        );
        response
    };
    if curated {
        // Reuse this server startup to cover aliases at every live composition boundary.
        let aliases = "(module user)\n(define (items x) (map (+ x) [1 2]))";
        ok(&format!(
            "load-module (module \"user\") (source {})",
            quote(aliases)
        ))
        .contains("published");
        for (name, canonical, ty) in [
            ("map", "vec-map", "(a -> b) -> [a] -> [b]"),
            ("len", "vec-len", "[a] -> Int"),
            ("fold", "vec-fold", "(a -> b -> a) -> a -> [b] -> a"),
            ("get", "vec-get", "Int -> [a] -> a"),
        ] {
            let response = ok(&format!(
                "describe-symbol (module \"user\") (name {})",
                quote(name)
            ));
            assert_eq!(string(response.field("canonical-name")), canonical);
            assert_eq!(string(response.field("ty")), ty);
        }
        let completions = ok("completions (module \"user\") (prefix \"\")");
        completions.contains("(label \"map\")");
        for hidden in ["vec-map", "int-map-empty"] {
            assert!(!completions.text.contains(hidden), "{}", completions.text);
        }
        let offset = aliases.find("map").unwrap();
        let response = ok(&format!("type-at (module \"user\") (offset {offset})"));
        assert_eq!(
            string(response.field("ty")),
            "(Int -> Int) -> [Int] -> [Int]"
        );
        assert_eq!(response.number("start"), offset as u64);
        assert_eq!(response.number("end"), (offset + 3) as u64);
        assert_eq!(
            string(
                ok("eval (expr \"(fold + (len [0]) (map (+ (get 0 [10])) [1 2]))\")")
                    .field("value")
            ),
            "24"
        );
        ok("define-form (module \"user\") (source \"(define (total x) (len (items x)))\")")
            .contains("published");
        assert_eq!(string(ok("eval (expr \"(total 10)\")").field("value")), "2");
        let candidate = ok("define-form (module \"user\") (source \"(define (items x) (fold + 0 (map (+ x) [1 2])))\")");
        candidate.contains("incompatible-caller");
        let id = candidate.number("candidate");
        let base = candidate.number("base-gen");
        // The old generation remains callable until the caller is repaired.
        assert_eq!(string(ok("eval (expr \"(total 10)\")").field("value")), "2");
        ok(&format!(
            "repair-define-form (candidate {id}) (expected-gen {base}) (module \"user\") (source \"(define (total x) (+ (items x) (get 0 (map (+ x) [3]))))\")"
        ));
        ok(&format!(
            "repair-retry (candidate {id}) (expected-gen {base})"
        ))
        .contains("committed");
        assert_eq!(
            string(ok("eval (expr \"(total 10)\")").field("value")),
            "36"
        );
    }
    ok(&format!(
        "load-project (sources ((\"app\" {})))",
        quote(source)
    ))
    .contains("published");
    for (offset, name) in [
        (source.find("x)").unwrap(), "x"),
        (source.find("item)").unwrap(), "item"),
    ] {
        let response = ok(&format!("type-at (module \"app\") (offset {offset})"));
        assert_eq!(
            string(response.field("ty")),
            "Int",
            "{name}: {}",
            response.text
        );
        assert_eq!(response.number("start"), offset as u64);
        assert_eq!(response.number("end"), (offset + name.len()) as u64);
    }
    ok("completions (module \"app\") (prefix \"un\")").contains("unwrap");
    ok("describe-symbol (module \"app\") (name \"g\")").contains("Int -> Int");
    ok("find-references (def \"app.f\")").contains("app.g");
    ok("eval (module \"app\") (expr \"40\") (bind-root \"saved\")");
    assert_eq!(
        string(ok("eval (module \"app\") (expr \"(f saved)\")").field("value")),
        "41"
    );
    ok("define-form (module \"app\") (source \"(define spare 9)\")").contains("published");
    ok("undefine (module \"app\") (name \"spare\")").contains("published");
    let candidate = ok("define-form (module \"app\") (source \"(define (f x) (int->str x))\")");
    candidate.contains("incompatible-caller");
    candidate.contains("Int -> String");
    let id = candidate.number("candidate");
    let base = candidate.number("base-gen");
    assert_eq!(
        string(ok("eval (module \"app\") (expr \"(g saved)\")").field("value")),
        "42"
    );
    ok(&format!("repair-define-form (candidate {id}) (expected-gen {base}) (module \"app\") (source \"(define (g x) (match (str->int (f x)) [(Some n) n] [None 0]))\")"));
    ok(&format!(
        "repair-retry (candidate {id}) (expected-gen {base})"
    ))
    .contains("committed");
    assert_eq!(
        string(ok("eval (module \"app\") (expr \"(g saved)\")").field("value")),
        "40"
    );
    ok("shutdown");
}

#[test]
fn p2_8_self_hosted_in_process_and_stdio_workflow() {
    use gneiss::{
        live::{frontend::SelfHostedFrontend, protocol, LiveSession},
        project::Sysroot,
    };
    use std::{collections::BTreeMap, rc::Rc};
    let _timing = Timing::new("P2-8 direct and stdio");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let frontend = SelfHostedFrontend::new(
        &Sysroot {
            stdlib: root.join("stdlib"),
            tools: Some(root.join("tools")),
            compiler: Some(root.join("compiler")),
        },
        true,
    )
    .unwrap();
    let mut session = LiveSession::from_sources_with_frontend(
        BTreeMap::from([("user".into(), "(module user)".into())]),
        Rc::new(frontend),
    )
    .unwrap();
    let mut id = 0;
    frontend_workflow(
        |body| {
            id += 1;
            Response::parse(protocol::handle(&mut session, &format!("(req {id} {body})")).0)
        },
        true,
    );
    // Explicit seed also exercises the same public service boundary.
    for args in [&["--stdio"][..], &["--stdio", "--frontend", "seed"][..]] {
        let mut process = Process::spawn(args);
        let mut wire = process.wire();
        frontend_workflow(|body| wire.request(body), args.len() == 1);
        process.finish();
    }
}

#[test]
fn repl_eval_fuel_defaults_to_unlimited_and_honors_config_cap() {
    use gneiss::live::{frontend::SeedFrontend, protocol, LiveSession};
    use std::{collections::BTreeMap, rc::Rc};

    let module_src = "(module user)\n\
                      (define (spin n acc)\n\
                        (if (int= n 0) acc (spin (- n 1) (+ acc 1))))\n";
    let mut session = LiveSession::from_sources_with_frontend(
        BTreeMap::from([("user".into(), module_src.into())]),
        Rc::new(SeedFrontend),
    )
    .unwrap();

    // Default fuel is unlimited: 2_000_000 iterations completes cleanly.
    let ok = Response::parse(
        protocol::handle(&mut session, r#"(req 1 eval (expr "(spin 2000000 0)"))"#).0,
    );
    assert_eq!(string(ok.field("value")), "2000000");

    // Explicit fuel cap traps cleanly with a span and leaves the session usable.
    session.vm.fuel = Some(1_000);
    let trapped = Response::parse(
        protocol::handle(&mut session, r#"(req 2 eval (expr "(spin 2000000 0)"))"#).0,
    );
    let message = trapped.error("runtime-trap");
    assert!(
        message.contains("execution fuel exhausted"),
        "unexpected error: {message}"
    );
    let span = trapped.field("span");
    assert!(
        number(find(span, "end").expect("span end"))
            > number(find(span, "start").expect("span start")),
        "expected non-empty trap span: {}",
        trapped.text
    );
    session.vm.fuel = Some(10_000);
    let recovered =
        Response::parse(protocol::handle(&mut session, r#"(req 3 eval (expr "(spin 10 0)"))"#).0);
    assert_eq!(string(recovered.field("value")), "10");
}

#[test]
fn cached_self_hosted_eval_preserves_macros_root_shadowing_and_invalidation() {
    use gneiss::{
        live::{frontend::SelfHostedFrontend, protocol, LiveSession},
        project::Sysroot,
    };
    use std::{collections::BTreeMap, rc::Rc};

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let frontend = SelfHostedFrontend::new(
        &Sysroot {
            stdlib: root.join("stdlib"),
            tools: Some(root.join("tools")),
            compiler: Some(root.join("compiler")),
        },
        false,
    )
    .unwrap();
    let helpers = "(module helpers)\n\
                   (export bump add-via-macro)\n\
                   (define (secret x) (+ x 100))\n\
                   (define (bump x) (+ x 1))\n\
                   (define-syntax add-via-macro\n\
                     (syntax-rules []\n\
                       [(_ x) (secret x)]))\n";
    let user = "(module user)\n\
                (import helpers as h)\n\
                (define (f x) (h.bump x))\n";
    let mut session = LiveSession::from_sources_with_frontend(
        BTreeMap::from([
            ("helpers.gneiss".into(), helpers.into()),
            ("user.gneiss".into(), user.into()),
        ]),
        Rc::new(frontend),
    )
    .unwrap();
    session.set_entry_module("user").unwrap();

    // First eval warms PreparedEval; subsequent evals hit cache including hygienic macro expansion.
    let r1 = Response::parse(protocol::handle(&mut session, r#"(req 1 eval (expr "(f 5)"))"#).0);
    assert_eq!(string(r1.field("value")), "6");
    let r2 = Response::parse(
        protocol::handle(&mut session, r#"(req 2 eval (expr "(h.add-via-macro 7)"))"#).0,
    );
    assert_eq!(string(r2.field("value")), "107");

    // Root binding is visible on cached evals without invalidating the base prepared context.
    let r3 = Response::parse(
        protocol::handle(
            &mut session,
            r#"(req 3 eval (expr "(f 10)") (bind-root "r"))"#,
        )
        .0,
    );
    assert_eq!(string(r3.field("value")), "11");
    let r4 = Response::parse(protocol::handle(&mut session, r#"(req 4 eval (expr "(+ r 2)"))"#).0);
    assert_eq!(string(r4.field("value")), "13");

    // Redefining a form invalidates the cached context so the new definition is observed.
    let pub_res = Response::parse(
        protocol::handle(
            &mut session,
            r#"(req 5 define-form (module "user") (source "(define (f x) (+ x 20))"))"#,
        )
        .0,
    );
    pub_res.contains("(published");
    assert_eq!(pub_res.number("gen"), 2);
    let r5 = Response::parse(protocol::handle(&mut session, r#"(req 6 eval (expr "(f 5)"))"#).0);
    assert_eq!(string(r5.field("value")), "25");
}

#[test]
fn l11_wire_inspects_pinned_closure_wrapper_and_global_across_edits() {
    let mut process = Process::spawn(&["--stdio", "--frontend", "seed"]);
    let mut wire = process.wire();
    wire.ok(r#"define-form (module "user") (source "(define (correct offset x) (+ offset x))")"#);
    for (name, expr) in [
        ("pinned", "(correct 102)"),
        ("wrapper", "(fn [x] (correct 102 x))"),
        ("fn_ref", "correct"),
    ] {
        wire.ok(&format!(
            "eval (expr {}) (bind-root {})",
            quote(expr),
            quote(name)
        ));
    }
    let mut original = None;
    for status in ["current", "pinned-older"] {
        let reference = wire.ok(r#"inspect-root (root "fn_ref")"#);
        assert_eq!(reference.field("kind").atom(), Some("global"));
        assert_eq!(string(reference.field("def")), "user.correct");
        let active_revision = string(reference.field("revision"));
        let original_revision = original.get_or_insert_with(|| active_revision.to_owned());
        assert_eq!(original_revision == active_revision, status == "current");

        let pinned = wire.ok(r#"inspect-root (root "pinned")"#);
        assert_eq!(pinned.field("kind").atom(), Some("closure"));
        assert_eq!(string(pinned.field("revision")), original_revision);
        assert_eq!(pinned.field("code-status").atom(), Some(status));
        assert_eq!(string(pinned.field("active-revision")), active_revision);
        assert!(list(pinned.field("calls-globals")).is_empty());

        let wrapper = wire.ok(r#"inspect-root (root "wrapper")"#);
        assert_eq!(wrapper.field("code-status").atom(), Some("anonymous"));
        assert_eq!(wrapper.field("active-revision").atom(), Some("nil"));
        assert_eq!(
            list(wrapper.field("calls-globals"))
                .iter()
                .map(string)
                .collect::<Vec<_>>(),
            ["user.correct"]
        );
        if status == "current" {
            wire.ok(r#"define-form (module "user") (source "(define (correct offset x) (- offset x))")"#)
                .contains("published");
        }
    }
    wire.ok(r#"release-root (root "fn_ref")"#);
    wire.ok(r#"release-root (root "wrapper")"#);
    wire.ok(r#"undefine (module "user") (name "correct")"#)
        .contains("published");
    let removed = wire.ok(r#"inspect-root (root "pinned")"#);
    assert_eq!(removed.field("code-status").atom(), Some("pinned-removed"));
    assert_eq!(removed.field("active-revision").atom(), Some("nil"));
    assert_eq!(string(removed.field("revision")), original.unwrap());
    assert!(list(removed.field("calls-globals")).is_empty());
    wire.ok("shutdown");
    process.finish();
}

#[test]
fn l12_wire_migrates_record_with_explicit_extract_module_and_binding() {
    let mut process = Process::spawn(&["--stdio", "--frontend", "seed"]);
    let mut wire = process.wire();
    // The projection is private to its module. The construct expression can
    // only use the record constructor in app and the explicitly chosen binding.
    let app = "(module app) (export box-n) (define-record Box [n : Int])";
    let project = "(module project) (import app as a) (define (project b) (a.box-n b))";
    wire.ok(&format!(
        "load-project (sources ((\"app\" {}) (\"project\" {})))",
        quote(app),
        quote(project)
    ));
    wire.ok(r#"eval (module "app") (expr "(Box 42)") (bind-root "b")"#);
    let candidate = wire.ok(
        r#"define-form (module "app") (source "(define-record Box [n : Int] [label : String])")"#,
    );
    let guard = format!(
        "(candidate {}) (expected-gen {})",
        candidate.number("candidate"),
        candidate.number("base-gen")
    );
    let construct = r#"(Box projected "migrated")"#;
    let replace = |extract: &str, expr: &str| {
        format!(
            r#"repair-replace-root {guard} (root "b") (module "app") (extract-module "project") (extract {}) (bind "projected") (expr {})"#,
            quote(extract),
            quote(expr)
        )
    };
    // Both expressions use the same virtual file ID. Location must resolve
    // against the individual source that produced the diagnostic.
    for (extract, expr, start, line, col) in [
        ("(+\n   true 1)", construct, 6, 2, 4),
        ("(project b)", "(+\n\n true 1)", 5, 3, 2),
    ] {
        let response = wire.request(&replace(extract, expr));
        assert!(response
            .error("invalid-replacement")
            .contains("1st argument to `+` has the wrong type"));
        assert_eq!(
            (response.number("start"), response.number("end")),
            (start, start + 4)
        );
        let location = response.field("location");
        assert_eq!(number(find(location, "line").unwrap()), line);
        assert_eq!(number(find(location, "col").unwrap()), col);
    }
    wire.ok(&replace("(project b)", construct));
    wire.ok(&format!("repair-retry {guard}"))
        .contains("committed");
    let migrated = wire.ok(r#"inspect-root (root "b")"#);
    assert_eq!(string(migrated.field("ctor-name")), "Box");
    assert_eq!(
        list(migrated.field("fields"))
            .iter()
            .map(|field| string(find(field, "summary").unwrap()))
            .collect::<Vec<_>>(),
        ["42", "\"migrated\""]
    );
    wire.ok("shutdown");
    process.finish();
}

const SPIN: &str = "(define (spin n) (spin (+ n 1)))";

fn interrupt_setup(wire: &mut Wire) -> u64 {
    wire.ok(&format!(
        "define-form (module \"user\") (source {})",
        quote(SPIN)
    ));
    wire.ok("eval (expr \"42\") (bind-root \"saved\")");
    wire.ok("status").number("gen")
}

fn receive(wire: &Wire, id: i64) -> Response {
    let response = Response::parse(
        wire.responses
            .recv_timeout(Duration::from_secs(2))
            .expect("prompt cancellation response"),
    );
    assert_eq!(
        number(&list(&response.tree)[1]),
        id as u64,
        "{}",
        response.text
    );
    response
}

fn interrupt_recovery(wire: &mut Wire, generation: u64) {
    // No delay: exercise cancellation even if the reader wins the startup race.
    writeln!(
        wire.writer,
        "(req 100 eval (expr \"(spin 0)\") (bind-root \"saved\"))\n(req 101 interrupt)"
    )
    .unwrap();
    writeln!(wire.writer, "(req 102 status)\n(req 103 eval (expr \"saved\"))\n(req 104 define-form (module \"user\") (source \"(define answer 43)\"))\n(req 105 eval (expr \"answer\"))").unwrap();
    wire.writer.flush().unwrap();
    let trapped = receive(wire, 100);
    assert_eq!(trapped.error("runtime-trap"), "execution interrupted");
    let span = trapped.field("span");
    let start = number(find(span, "start").unwrap()) as usize;
    let end = number(find(span, "end").unwrap()) as usize;
    let source = format!("(module user)\n{SPIN}\n");
    assert_eq!(&source[start..end], "spin", "{}", trapped.text);
    receive(wire, 101).contains("(ok (interrupted true))");
    receive(wire, 102).contains(&format!("(gen {generation})"));
    assert_eq!(string(receive(wire, 103).field("value")), "42");
    receive(wire, 104).contains("(ok");
    assert_eq!(string(receive(wire, 105).field("value")), "43");
    wire.ok("interrupt").contains("(interrupted false)");
    wire.error("interrupt (unexpected true)", "invalid-request");
}

#[test]
fn stdio_out_of_band_interrupt_preserves_state_and_shutdown_with_open_stdin() {
    let _timing = Timing::new("stdio interrupt");
    let mut process = Process::spawn(&["--stdio", "--frontend", "seed", "--no-stdlib"]);
    let mut wire = process.wire();
    let generation = interrupt_setup(&mut wire);
    interrupt_recovery(&mut wire, generation);
    wire.ok("shutdown");
    // Keep wire.writer (stdin) open: a scoped reader would deadlock here.
    process.finish();
}

#[test]
fn tcp_eof_and_out_of_band_interrupt_preserve_session() {
    let _timing = Timing::new("TCP EOF and interrupt");
    let mut process = Process::spawn(&[
        "--listen",
        "127.0.0.1:0",
        "--frontend",
        "seed",
        "--no-stdlib",
    ]);
    let ready = Response::parse(
        lines(process.0.stdout.take().unwrap())
            .recv_timeout(Duration::from_secs(2))
            .unwrap(),
    );
    let port = ready.number("port");
    let mut wire = Wire::tcp(port);
    let generation = interrupt_setup(&mut wire);
    writeln!(
        wire.writer,
        "(req 99 eval (expr \"(spin 0)\") (bind-root \"saved\"))"
    )
    .unwrap();
    wire.writer.flush().unwrap();
    std::thread::sleep(Duration::from_millis(30));
    drop(wire);
    let mut wire = Wire::tcp(port);
    wire.ok("status").contains(&format!("(gen {generation})"));
    wire.eval("saved", "42");
    interrupt_recovery(&mut wire, generation);
    wire.ok("shutdown");
    process.finish();
}
