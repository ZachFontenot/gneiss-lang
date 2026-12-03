//! Exercise the pure harness against compiler ADTs and persistent VM values.
use gneiss::{
    core::{ir::DefId, sexp::parse_core, verify::verify},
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
            "gneiss-harness-info-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for FixtureDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn compile_fixture() -> Result<Program, String> {
    let start = Instant::now();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let roots = ["compiler", "tools", "stdlib", "harness"].map(|dir| root.join(dir));
    let dir = FixtureDir::new();
    let path = dir.0.join("fixture.gneiss");
    fs::write(&path, FIXTURE).unwrap();
    // Only the compiler driver is bootstrapped by the seed. The fixture and every
    // harness dependency go through the Box-1 resolver and compiler in this VM.
    let driver =
        resolve::load_with_roots(&root.join("compiler/gneiss/compiler/cli.gneiss"), &roots)
            .map_err(|e| e.to_string())?;
    let driver = infer::infer(&driver).map_err(|e| e.to_string())?;
    let mut vm = Vm::new(compile::compile(&driver).map_err(|e| e.to_string())?);
    let mut args = vec!["emit-core".to_owned()];
    for dir in &roots {
        args.extend(["--root".to_owned(), dir.display().to_string()]);
    }
    args.push(path.display().to_string());
    let exit = vm
        .run(&DefId("gneiss.compiler.cli.main".into()), &args)
        .map_err(|e| e.to_string())?;
    if exit != 0 {
        return Err(vm.stderr);
    }
    let core = parse_core(0, &vm.stdout).map_err(|e| e.to_string())?;
    verify(&core).map_err(|error| {
        let owner = core.defs.iter().find(|d| {
            d.span.file_id == error.span.file_id
                && d.span.start <= error.span.start
                && d.span.end >= error.span.end
        });
        format!(
            "verifying {}: {error}",
            owner.map_or("fixture", |d| d.id.0.as_str())
        )
    })?;
    let program = compile::compile(&core).map_err(|e| e.to_string())?;
    eprintln!(
        "once-only self-hosted harness compilation and verification: {:?}",
        start.elapsed()
    );
    Ok(program)
}

fn vm() -> (Vm, Instant) {
    static PROGRAM: OnceLock<Result<Program, String>> = OnceLock::new();
    let program = PROGRAM
        .get_or_init(compile_fixture)
        .as_ref()
        .unwrap_or_else(|e| panic!("{e}"));
    let start = Instant::now();
    let mut vm = Vm::new(program.clone());
    vm.initialize().unwrap();
    (vm, start)
}

fn strings(vm: &mut Vm, args: &[&str]) -> Value {
    let items = args.iter().map(|s| vm.string(*s)).collect();
    vm.vector(items)
}

fn call(vm: &mut Vm, function: &str, args: &[Value]) -> Value {
    vm.set_live_roots(args.to_vec());
    let mut value = vm.global(&DefId(format!("fixture.{function}"))).unwrap();
    for &arg in args {
        value = vm.call(value, arg).unwrap();
    }
    value
}

fn rows(vm: &mut Vm, function: &str, args: &[Value]) -> Vec<String> {
    let Value::Heap(id) = call(vm, function, args) else {
        panic!("expected vector from {function}")
    };
    let Object::Vector(values) = vm.heap.get(id) else {
        panic!("expected vector from {function}")
    };
    values
        .iter()
        .map(|value| {
            let Value::Heap(id) = value else {
                panic!("expected string from {function}")
            };
            let Object::String(text) = vm.heap.get(*id) else {
                panic!("expected string from {function}")
            };
            text.clone()
        })
        .collect()
}

const FIXTURE: &str = r#"(module fixture)
(import gneiss.harness.channel as ch)
(import gneiss.harness.registry as reg)
(import gneiss.harness.edit-interface as edit)
(import gneiss.harness.info as info)
(import gneiss.compiler.expand as expand)
(import gneiss.compiler.syntax as syntax)
(import gneiss.compiler.resolve as resolve)
(import gneiss.compiler.service as service)
(import gneiss.compiler.infer as infer)
(import gneiss.compiler.core as core)
(import gneiss.compiler.diag as diag)
(import gneiss.span as span)
(import gneiss.str as str)
(import gneiss.vec as vec)

(define (public-surface source)
  (let [inputs (str-map-insert "api.gneiss" source
                 (str-map-insert "one.gneiss" "(module one) (define-type T (MakeT Int)) (define (f x) x)"
                   (str-map-insert "two.gneiss" "(module two) (define-type T (MakeT Int)) (define x 0) (define (f x) 0)" str-map-empty)))
        (Pair _ resolved) (resolve.resolve-sources inputs)]
    (match (edit.read source)
      [(Ok header)
        (match resolved
          [(Ok program) (vec-concat (edit.interface-surface header)
                          (edit.bindings "api" (edit.interface-references header) program))]
          [(Err e) (panic (span.diagnostic-message e))])]
      [(Err e) (panic (span.diagnostic-message e))])))
(define (text optional) (match optional [None "-"] [(Some s) s]))
(define (position (span.Span file start end))
  (str.join ":" [(int->str file) (int->str start) (int->str end)]))
(define (location loc)
  (str.join ":" [(info.source-location-path loc) (position (info.source-location-span loc))
                 (int->str (info.source-location-line loc)) (int->str (info.source-location-col loc))]))
(define (channel-label (ch.ChannelMeta (ch.ChannelId id) kind label))
  (str.join "/" [id (match kind [ch.EmacsWire "wire"] [ch.StdioRepl "stdio"]
                                [ch.TcpClient "tcp"] [ch.RexBridge "rex"] [ch.AgentRpc "rpc"]) label]))
(define (channels _)
  (let [items [(ch.ChannelMeta (ch.ChannelId "e") ch.EmacsWire "editor")
               (ch.ChannelMeta (ch.ChannelId "s") ch.StdioRepl "repl")
               (ch.ChannelMeta (ch.ChannelId "t") ch.TcpClient "client")
               (ch.ChannelMeta (ch.ChannelId "r") ch.RexBridge "bridge")
               (ch.ChannelMeta (ch.ChannelId "a") ch.AgentRpc "agent")]
        table (vec-fold (fn [t item] (ch.register item t)) ch.empty items)
        updated (ch.register (ch.ChannelMeta (ch.ChannelId "s") ch.StdioRepl "new") table)
        closed (ch.unregister (ch.ChannelId "s") updated)]
    [(str.join "," (vec-map channel-label (ch.list table)))
     (match (ch.lookup (ch.ChannelId "s") updated) [(Some item) (channel-label item)] [None "missing"])
     (match (ch.lookup (ch.ChannelId "s") closed) [(Some _) "open"] [None "closed"])
     (int->str (vec-len (ch.list closed)))]))

(define (invoked result)
  (match result [(Err error) error] [(Ok (Pair state reply)) (str.join "/" [(int->str state) reply])]))
(define (tools _)
  (let [p (reg.ToolParam "arg" "String" "text")
        t (reg.ToolDef "echo" "first" [p] (fn [ctx args] (Ok (Pair (+ ctx 1) (vec-get 0 args)))))
        other (reg.ToolDef "aaa" "earlier" [] (fn [ctx args] (Ok (Pair ctx "a"))))
        old (reg.register-tool other (reg.register-tool t reg.empty-registry))
        new (reg.register-tool (reg.ToolDef "echo" "second" [p]
                     (fn [ctx args] (Ok (Pair (+ ctx 2) (vec-get 1 args))))) old)
        removed (reg.unregister-tool "echo" new)
        snap (reg.push-meta (reg.SnapshotMeta 3 "third" ["aaa"])
               (reg.push-meta (reg.SnapshotMeta 1 "first" ["aaa" "echo"]) reg.empty-meta))]
    [(str.join "," (vec-map reg.tool-def-name (reg.list-tools old)))
     (match (reg.lookup-tool "echo" old)
       [(Some tool) (let [param (vec-get 0 (reg.tool-def-params tool))]
         (str.join "/" [(reg.tool-def-doc tool) (reg.tool-param-name param) (reg.tool-param-ty param) (reg.tool-param-doc param)]))]
       [None "missing"])
     (invoked (reg.invoke-tool "echo" 10 ["one" "two"] old))
     (invoked (reg.invoke-tool "echo" 10 ["one" "two"] new))
     (invoked (reg.invoke-tool "echo" 10 [] removed))
     (invoked (reg.invoke-tool "expand-form" 10 ["" "(cond [:else 7])"]
                (reg.register-tool reg.expand-form-tool new)))
     (str.join "," (vec-map reg.snapshot-meta-label (reg.list-meta snap)))
     (match (reg.find-meta 1 snap) [(Some meta) (str.join "," (reg.snapshot-meta-tool-names meta))] [None "missing"])
     (match (reg.pop-meta snap)
       [(Some (Pair top rest)) (str.join "/" [(reg.snapshot-meta-label top)
         (int->str (vec-len (reg.list-meta rest))) (match (reg.find-meta 3 rest) [None "absent"] [_ "present"])])]
       [None "empty"])
     (match (reg.pop-meta reg.empty-meta) [None "empty"] [_ "present"])]))

(define (expand-one args)
  (match (reg.expand-form (vec-get 0 args) (vec-get 1 args))
    [(Err error) ["error" (expand.expand-error-message error) (position (expand.expand-error-span error))]]
    [(Ok expanded)
      (vec.builder-finish (vec-fold (fn [out origin]
        (vec.builder-push (str.join "/" [(syntax.origin-macro-name origin)
          (position (syntax.origin-call-span origin)) (position (syntax.origin-template-span origin))]) out))
        (vec.builder-push (reg.expansion-result-expanded expanded) vec.builder-empty)
        (reg.expansion-result-origins expanded)))]))

(define (prepare args)
  (let [sources (str-map-insert "app.gneiss" (vec-get 0 args)
                  (str-map-insert "model.gneiss" (vec-get 1 args) str-map-empty))
        roots (str-map-insert "remembered" (core.scheme-mono (core.TyPrim core.PrimChar)) str-map-empty)]
    (match (service.compile-project sources)
      [(Err err) (panic (diag.rich-diagnostic-message err))]
      [(Ok _)
        (match (resolve.resolve-sources sources)
          [(Pair _ (Err err)) (panic (span.diagnostic-message err))]
          [(Pair _ (Ok resolved))
            (match (infer.infer resolved)
              [(Err err) (panic (diag.rich-diagnostic-message err))]
              [(Ok program) (match (info.build-index resolved program roots)
                [(Err err) (panic (span.diagnostic-message err))]
                [(Ok index) index])])])])))

(define (describe index name)
  (match (info.describe-symbol index "app" name)
    [(Err error) [error]]
    [(Ok s) [(info.symbol-description-kind s) (info.symbol-description-qualified-id s)
             (text (info.symbol-description-formatted-type s)) (text (info.symbol-description-doc s))
             (str.join "," (info.symbol-description-record-fields s))
             (match (info.symbol-description-location s) [None "-"] [(Some loc) (location loc)])]]))
(define (at index offset)
  (match (info.type-at index "app" offset)
    [(Some hit) [(info.type-at-result-formatted-type hit) (position (info.type-at-result-span hit))
                 (text (info.type-at-result-symbol hit))]]
    [None []]))
(define (complete index prefix)
  (vec-map (fn [c] (str.join "/" [(info.completion-item-label c) (info.completion-item-kind c)
                   (text (info.completion-item-detail c)) (text (info.completion-item-doc c))]))
           (info.completions index "app" prefix)))
(define (references index name)
  (match (info.find-references index "app" name)
    [(Err error) [error]]
    [(Ok refs) (vec-map (fn [ref] (str.join "/" [(info.reference-site-referencing-def ref)
                      (location (info.reference-site-location ref))])) refs)]))
(define (modules index)
  (vec-map (fn [m] (str.join "/" [(info.module-summary-name m) (info.module-summary-path m)
                       (int->str (info.module-summary-def-count m)) (int->str (info.module-summary-type-count m))]))
           (info.list-modules index)))
(define (module-items index name)
  (match (info.list-module index name)
    [(Err error) [error]]
    [(Ok m) (vec-map (fn [s] (str.join "/" [(info.symbol-description-qualified-id s)
                                  (info.symbol-description-kind s)])) (info.module-detail-symbols m))]))
"#;

#[test]
fn tracks_open_channels_of_every_kind() {
    let (mut vm, start) = vm();
    assert_eq!(
        rows(&mut vm, "channels", &[Value::Unit]),
        [
            "a/rpc/agent,e/wire/editor,r/rex/bridge,s/stdio/repl,t/tcp/client",
            "s/stdio/new",
            "closed",
            "4"
        ]
    );
    eprintln!("open channels: {:?}", start.elapsed());
}

#[test]
fn invokes_replaced_tools_and_restores_snapshot_metadata() {
    let (mut vm, start) = vm();
    assert_eq!(
        rows(&mut vm, "tools", &[Value::Unit]),
        [
            "aaa,echo",
            "first/arg/String/text",
            "11/one",
            "12/two",
            "unknown tool `echo`",
            "10/(let [] 7)",
            "third,first",
            "aaa,echo",
            "third/1/absent",
            "empty"
        ]
    );
    eprintln!("tool registry and snapshots: {:?}", start.elapsed());
}

#[test]
fn expands_prelude_and_hygienic_macros_with_source_provenance() {
    let (mut vm, start) = vm();
    let prelude_form = "(cond [true 3] [:else 4])";
    let args = strings(&mut vm, &["", prelude_form]);
    let result = rows(&mut vm, "expand-one", &[args]);
    assert_eq!(result[0], "(if true (let [] 3) (let [] 4))");
    assert!(
        result[1..]
            .iter()
            .any(|row| row.starts_with(&format!("cond/2:0:{}/0:", prelude_form.len()))),
        "{result:?}"
    );

    let source =
        "(module demo) (define-syntax protect (syntax-rules [] [(protect x) (let [tmp 1] x)]))";
    let form = "(protect tmp)";
    let args = strings(&mut vm, &[source, form]);
    let result = rows(&mut vm, "expand-one", &[args]);
    // The spelling of the fresh identifier is internal. It must differ from
    // the caller's free tmp, while the captured argument retains that spelling.
    let binder = result[0]
        .strip_prefix("(let [")
        .and_then(|s| s.strip_suffix(" 1] tmp)"))
        .unwrap();
    assert!(
        !binder.is_empty() && binder != "tmp" && !binder.contains(char::is_whitespace),
        "{result:?}"
    );
    let template = "(let [tmp 1] x)";
    let begin = source.find(template).unwrap();
    assert_eq!(
        result[1],
        format!(
            "protect/2:0:{}/1:{begin}:{}",
            form.len(),
            begin + template.len()
        )
    );
    let bad = "  (protect)";
    let args = strings(&mut vm, &[source, bad]);
    assert_eq!(
        rows(&mut vm, "expand-one", &[args]),
        ["error", "no matching syntax-rules clause", "2:2:11"]
    );
    eprintln!("macro inspection: {:?}", start.elapsed());
}

const MODEL: &str = "(module model)
(export bump Shape Crate)
;; Closed shapes.
(define-type Shape (Boxed Int))
;; Size in cells.
(define-record Crate [size : Int])
;;\u{a0}Increment once.\u{a0}
; Preserves units.
(define (bump x) (+ x 1))
";
const APP: &str = "(module app)
(import model as m)
(import model [bump])
(define label \";; in a string\") ; trailing comment
(define found \"global\")
;; detached by blank line

(define count false)
(define (work found)
  (let [count (m.bump found)]
    (match (m.Boxed count) [(m.Boxed found) (bump found)])))
(define banner \"λ\") (define (again x) (m.bump x))
";

fn source_location(path: &str, file: usize, source: &str, start: usize, token: &str) -> String {
    assert!(source[start..].starts_with(token));
    let prefix = &source[..start];
    let line = prefix.bytes().filter(|&c| c == b'\n').count() + 1;
    let col = prefix.rsplit('\n').next().unwrap().chars().count() + 1;
    format!("{path}:{file}:{start}:{}:{line}:{col}", start + token.len())
}

fn query(vm: &mut Vm, function: &str, index: Value, name: &str) -> Vec<String> {
    let name = vm.string(name);
    rows(vm, function, &[index, name])
}

#[test]
fn indexes_compiler_metadata_and_resolves_all_six_editor_queries() {
    let (mut vm, start) = vm();
    let args = strings(&mut vm, &[APP, MODEL]);
    let index = call(&mut vm, "prepare", &[args]);
    let bump = query(&mut vm, "describe", index, "m.bump");
    assert_eq!(
        bump[..5],
        [
            "def",
            "model.bump",
            "Int -> Int",
            "Increment once.\nPreserves units.",
            ""
        ]
    );
    let form = "(define (bump x) (+ x 1))";
    assert_eq!(
        bump[5],
        source_location("model.gneiss", 1, MODEL, MODEL.find(form).unwrap(), form)
    );
    assert_eq!(query(&mut vm, "describe", index, "bump"), bump);
    let record = query(&mut vm, "describe", index, "m.Crate");
    assert_eq!(record[..2], ["record", "model.Crate"]);
    assert_eq!(record[3..5], ["Size in cells.", "size"]);
    let ty = query(&mut vm, "describe", index, "m.Shape");
    assert_eq!(ty[..2], ["type", "model.Shape"]);
    assert_eq!(ty[3], "Closed shapes.");
    let ctor = query(&mut vm, "describe", index, "m.Boxed");
    assert_eq!(ctor[..2], ["ctor", "model.Boxed"]);
    assert_eq!(ctor[3], "Closed shapes.");
    let primitive = query(&mut vm, "describe", index, "+");
    assert_eq!(primitive[..4], ["prim", "+", "Int -> Int -> Int", "-"]);
    let root = query(&mut vm, "describe", index, "remembered");
    assert_eq!(root[0], "root");
    assert_eq!(root[2], "Char");
    for name in ["found", "count"] {
        assert_eq!(
            query(&mut vm, "describe", index, name)[3],
            "-",
            "doc leaked to {name}"
        );
    }
    assert_eq!(
        query(&mut vm, "describe", index, "typo"),
        ["unknown symbol `typo` in module `app`"]
    );

    for (needle, skip, token, ty, global) in [
        ("work found", 5, "found", "Int", "-"),
        ("[count (m.bump", 1, "count", "Int", "-"),
        ("(m.bump found)", 1, "m.bump", "Int -> Int", "model.bump"),
        ("(m.bump found)", 8, "found", "Int", "-"),
        ("(m.Boxed found)", 9, "found", "Int", "-"),
        ("(bump found)", 6, "found", "Int", "-"),
        ("(m.bump x)", 0, "(m.bump x)", "Int", "-"),
    ] {
        let offset = APP.find(needle).unwrap() + skip;
        assert!(APP[offset..].starts_with(token));
        let actual = rows(&mut vm, "at", &[index, Value::Int(offset as i64)]);
        assert_eq!(
            actual,
            [
                ty.to_string(),
                format!("0:{offset}:{}", offset + token.len()),
                global.to_string()
            ],
            "{needle}"
        );
    }
    for offset in [
        APP.find("trailing comment").unwrap(),
        APP.len(),
        APP.len() + 1,
    ] {
        assert!(
            rows(&mut vm, "at", &[index, Value::Int(offset as i64)]).is_empty(),
            "{offset}"
        );
    }

    let qualified = query(&mut vm, "complete", index, "m.");
    let labels: Vec<_> = qualified
        .iter()
        .map(|s| s.split('/').next().unwrap())
        .collect();
    assert!(labels.windows(2).all(|w| w[0] < w[1]), "{qualified:?}");
    assert!(labels.iter().all(|name| name.starts_with("m.")));
    for name in ["m.Boxed", "m.Crate", "m.Shape", "m.bump"] {
        assert!(labels.contains(&name), "{labels:?}");
    }
    assert_eq!(
        query(&mut vm, "complete", index, "bum"),
        ["bump/def/Int -> Int/Increment once.\nPreserves units."]
    );
    assert_eq!(
        query(&mut vm, "complete", index, "rememb"),
        ["remembered/root/Char/-"]
    );
    let macros = query(&mut vm, "complete", index, "con");
    assert!(
        macros.iter().any(|s| s.starts_with("cond/macro/")),
        "{macros:?}"
    );
    assert!(query(&mut vm, "complete", index, "definitely-missing").is_empty());

    let expected = [
        ("app.again", "(m.bump x)", "m.bump"),
        ("app.work", "(m.bump found)", "m.bump"),
        ("app.work", "(bump found)", "bump"),
    ]
    .map(|(caller, expr, token)| {
        let loc = source_location("app.gneiss", 0, APP, APP.find(expr).unwrap() + 1, token);
        format!("{caller}/{loc}")
    });
    for spelling in ["bump", "m.bump", "model.bump"] {
        assert_eq!(
            query(&mut vm, "references", index, spelling),
            expected,
            "{spelling}"
        );
    }
    let type_refs = query(&mut vm, "references", index, "m.Shape");
    for expr in ["(m.Boxed count)", "(m.Boxed found)"] {
        let loc = source_location("app.gneiss", 0, APP, APP.find(expr).unwrap() + 1, "m.Boxed");
        assert!(
            type_refs.contains(&format!("app.work/{loc}")),
            "{expr} missing from {type_refs:?}"
        );
    }

    let modules = rows(&mut vm, "modules", &[index]);
    assert_eq!(modules.len(), 2, "{modules:?}");
    assert_eq!(modules[0], "app/app.gneiss/6/0");
    assert!(
        modules[1].starts_with("model/model.gneiss/") && modules[1].ends_with("/2"),
        "{modules:?}"
    );
    let symbols = query(&mut vm, "module-items", index, "model");
    for entry in [
        "model.bump/def",
        "model.Crate/record",
        "model.Boxed/ctor",
        "model.Shape/type",
    ] {
        assert!(symbols.iter().any(|s| s == entry), "{symbols:?}");
    }
    assert_eq!(
        query(&mut vm, "module-items", index, "absent"),
        ["unknown module `absent`"]
    );
    eprintln!(
        "project compilation and all editor queries: {:?}",
        start.elapsed()
    );
}

#[test]
fn macro_interface_tracks_definition_site_bindings() {
    let (mut vm, _) = vm();
    let definition =
        "(export call-f) (define-syntax call-f (syntax-rules [] [(call-f x) (a.f x)]))";
    let mut surface = |imports: &str| {
        let source = vm.string(format!("(module api) {imports} {definition}"));
        rows(&mut vm, "public-surface", &[source])
    };
    let old = surface("(import one as a)");
    assert_eq!(old, surface("(import one as a) (import two as unused)"));
    // x in the template is the rule's use-site argument. Giving x an
    // import binding at the definition site cannot redirect that argument.
    assert_eq!(old, surface("(import one as a) (import two [x])"));
    let retargeted = surface("(import two as a)");
    assert!(old.iter().any(|s| s.contains("global one.f")));
    assert!(retargeted.iter().any(|s| s.contains("global two.f")));
    assert_ne!(old, retargeted);

    // Selecting a type imports its constructor bundle. A plain re-export
    // of that constructor must retain the resolved nominal identity.
    let mut ctor = |module: &str| {
        let source = vm.string(format!("(module api) (import {module} [T]) (export MakeT)"));
        rows(&mut vm, "public-surface", &[source])
    };
    assert_ne!(ctor("one"), ctor("two"));
}
