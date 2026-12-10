#[path = "support/library.rs"]
mod library;

use gneiss::{
    core::{
        ir::{DefId, Literal},
        sexp, verify,
    },
    resolve,
    span::Span,
    syntax::lexer::{self, Delimiter, Sexp, SexpKind},
    types::infer,
    vm::{bytecode::Program, compile, vm::Vm},
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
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
            "gneiss-tools-{}-{}",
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
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}
fn modules() -> Vec<PathBuf> {
    let mut paths: Vec<_> = ["stdlib", "tools"]
        .into_iter()
        .flat_map(|tier| library::sources(&root().join(tier)))
        .collect();
    paths.sort();
    paths
}

fn checked(path: &Path) -> gneiss::core::ir::CoreProgram {
    let resolved = resolve::load_with_roots(
        path,
        &[
            root().join("compiler"),
            root().join("tools"),
            root().join("stdlib"),
        ],
    )
    .unwrap();
    let core = infer::infer(&resolved).unwrap();
    verify::verify(&core).unwrap();
    core
}
const HARNESS: &str = r##"(module test)
(import gneiss.reader as r)
(import gneiss.fmt as f)
(import gneiss.span as s)
(import gneiss.str as str)
(import gneiss.vec as v)
(define (span-text span)
  (str.join "" [(int->str (s.span-file-id span)) ":" (int->str (s.span-start span)) ".." (int->str (s.span-end span))]))
(define (scalars text) (str.join "," (v.map (fn [c] (int->str (char->int c))) (str->chars text))))
(define (nodes xs) (v.fold (fn [_ x] (node x)) () xs))
(define (node x)
  (io-print (str-concat (span-text (r.sexp-span x)) " "))
  (match (r.sexp-kind x)
    [(r.SexpAtom a) (io-println (str-concat "atom " a))]
    [(r.SexpKeyword k) (io-println (str-concat "keyword " k))]
    [(r.SexpLit lit)
      (io-println (match lit
        [(r.LitInt n) (str-concat "int " (int->str n))]
        [(r.LitBool b) (if b "bool true" "bool false")]
        [(r.LitChar c) (str-concat "char " (int->str (char->int c)))]
        [(r.LitString text) (str-concat "string " (scalars text))]))]
    [(r.SexpList delim xs)
      (io-println (match delim [r.Paren "paren"] [r.Bracket "bracket"]))
      (nodes xs)
      (io-println "end")]))
(define (read-source mode source)
  (if (str= mode "cst")
    (match (r.read-cst 37 source)
      [(Ok cst) (Ok (r.cst->sexps cst))]
      [(Err diag) (Err diag)])
    (r.read 37 source)))
(define (main args)
  (let [mode (vec-get 0 args) source (vec-get 1 args)]
    (if (str= mode "format")
      (match (f.format-source 37 source)
        [(Ok text) (io-print text) 0]
        [(Err diag) (io-print (s.format-diagnostic (s.source-file 37 "input.gneiss" source) diag)) 1])
      (match (read-source mode source)
        [(Ok xs)
          (if (str= mode "count") (io-println (int->str (vec-len xs))) (nodes xs))
          0]
        [(Err diag)
          (io-println (span-text (s.diagnostic-span diag)))
          (io-print (s.format-diagnostic (s.source-file 37 "input.gneiss" source) diag))
          1]))))"##;
fn harness() -> &'static Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let temp = Temp::new();
        compile::compile(&checked(&temp.write("test.gneiss", HARNESS))).unwrap()
    })
}
fn run(mode: &str, source: &str) -> (i64, Vm) {
    let mut vm = Vm::new(harness().clone());
    let result = vm
        .run(&DefId("test.main".into()), &[mode.into(), source.into()])
        .unwrap();
    (result, vm)
}
fn canonical(nodes: &[Sexp]) -> String {
    fn write(node: &Sexp, out: &mut String) {
        let s = node.span;
        out.push_str(&format!("{}:{}..{} ", s.file_id, s.start, s.end));
        match &node.kind {
            SexpKind::Atom(a) => out.push_str(&format!("atom {a}\n")),
            SexpKind::Lit(lit) => out.push_str(&match lit {
                Literal::Int(n) => format!("int {n}\n"),
                Literal::Bool(b) => format!("bool {b}\n"),
                Literal::Char(c) => format!("char {}\n", *c as u32),
                Literal::String(s) => format!(
                    "string {}\n",
                    s.chars()
                        .map(|c| (c as u32).to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                ),
                Literal::Unit => panic!("lexer represents unit as an empty list"),
            }),
            SexpKind::List(delim, xs) => {
                out.push_str(if *delim == Delimiter::Paren {
                    "paren\n"
                } else {
                    "bracket\n"
                });
                for x in xs {
                    write(x, out);
                }
                out.push_str("end\n");
            }
        }
    }
    let mut out = String::new();
    for node in nodes {
        write(node, &mut out);
    }
    out
}
// The service initializes under SandboxHostIo and pure compiler entrypoints can
// receive only user sources. Keep a generated Stage 0 string in the import graph
// instead of reading the stdlib at runtime or maintaining a second macro body.
#[test]
fn prelude_macro_source_is_generated_from_stdlib() {
    const GENERATOR: &str = r#"(module generate)
(import gneiss.reader as reader)
(import gneiss.span as span)
(import gneiss.str as str)
(import gneiss.vec as vec)
(define (compact source node)
  (match (reader.sexp-kind node)
    [(reader.SexpList delimiter children)
      (let [contents (str.join " " (vec.map (compact source) children))]
        (match delimiter
          [reader.Paren (str.join "" ["(" contents ")"])]
          [reader.Bracket (str.join "" ["[" contents "]"])]))]
    [_ (let [location (reader.sexp-span node)]
      (str-slice-bytes (span.span-start location) (span.span-end location) source))]))
(define (macro-source source form)
  (match (reader.sexp-kind form)
    [(reader.SexpList reader.Paren children)
      (match (reader.sexp-kind (vec-get 0 children))
        [(reader.SexpAtom head)
          (match head
            ["module" None]
            ["export" None]
            ["define-syntax" (Some (compact source form))]
            [_ (panic "unexpected prelude form")])]
        [_ (panic "unexpected prelude head")])]
    [_ (panic "unexpected prelude form")]))
(define (main args)
  (let [source (vec-get 0 args)]
    (match (reader.read 0 source)
      [(Err _) (panic "invalid prelude source")]
      [(Ok forms)
        (io-print (str.join "\n" (vec.filter-map (macro-source source) forms)))
        0])))"#;
    let source = fs::read_to_string(root().join("stdlib/gneiss/macros.gneiss")).unwrap();
    let temp = Temp::new();
    let mut vm =
        Vm::new(compile::compile(&checked(&temp.write("generate.gneiss", GENERATOR))).unwrap());
    assert_eq!(
        vm.run(&DefId("generate.main".into()), &[source]).unwrap(),
        0
    );
    let prelude = vm.stdout;
    assert_eq!(
        prelude.lines().count(),
        7,
        "preserve all seven implicit macros"
    );
    // Escape source text, including literal spellings, without altering the
    // compact expansion spans. These escapes are shared by Rust and Stage 0.
    let quoted = prelude
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t");
    let expected = format!(
        "(module gneiss.compiler.prelude_source)\n\
         (export source)\n\n\
         ; Generated from stdlib/gneiss/macros.gneiss; do not edit this copy.\n\
         ; Regenerate: GNEISS_UPDATE_PRELUDE=1 cargo test --test stage2_tools\n\
         ; prelude_macro_source_is_generated_from_stdlib\n\
         ; Embedded for pure in-memory callers and the sandboxed live compiler.\n\
         (define source\n  \"{quoted}\")\n"
    );
    let path = root().join("compiler/gneiss/compiler/prelude_source.gneiss");
    if std::env::var("GNEISS_UPDATE_PRELUDE").as_deref() == Ok("1") {
        fs::write(&path, &expected).unwrap();
    }
    assert_eq!(fs::read_to_string(&path).unwrap(), expected,
        "regenerate with GNEISS_UPDATE_PRELUDE=1 cargo test --test stage2_tools prelude_macro_source_is_generated_from_stdlib");
}

#[test]
fn all_tools_modules_cross_the_trust_boundary() {
    // tests/stdlib.rs owns the full stdlib trust-boundary inventory.
    for path in library::sources(&root().join("tools")) {
        compile::compile(&checked(&path)).unwrap();
    }
}
#[test]
fn s2_p5_reader_matches_rust_including_every_node_span() {
    let mut inputs: Vec<_> = (1..=6)
        .map(|i| {
            fs::read_to_string(root().join(format!("tests/fixtures/positive/p{i}.gneiss"))).unwrap()
        })
        .collect();
    // Macro exports deliberately use post-Stage-0 syntax; their self-hosted
    // behavior is covered by box1_macros_unit and stdlib_parse. Formatting
    // still includes every source in s2_p6_all_modules_are_self_formatted.
    inputs.extend(
        modules()
            .iter()
            .filter(|p| {
                !p.ends_with("stdlib/gneiss/macros.gneiss")
                    && !p.ends_with("stdlib/gneiss/parse.gneiss")
            })
            .map(|p| fs::read_to_string(p).unwrap()),
    );
    inputs.push(r##"-9223372036854775808 9223372036854775807 1_000 #\λ #\😀 #\space #\newline #\tab #\return #\\ #\u{1f600} "a\n\r\t\0\"\\λ\u{1f600}" ~~ $$ && || ^^ %% a~$&|^% math./ x.y.Some () true false _ : ->"##.into());
    inputs.push("; CRLF\r\n[#\\; #\\( #\\) #\\[ #\\] a b] ; eof".into());
    // Identifier predicates moved from the public char library into the reader.
    // Exercise their whole accepted ASCII domain through actual tokens.
    for c in (0..=127).filter_map(char::from_u32) {
        if c.is_ascii_lowercase() || "+-*/<>=~$&|^%".contains(c) {
            inputs.push(format!("{c}z"));
        }
        if c.is_ascii_alphanumeric() || "-_?!'/<>=+*~$&|^%".contains(c) {
            inputs.push(format!("a{c}z"));
        }
        if c.is_ascii_alphanumeric() || "-_?!".contains(c) {
            inputs.push(format!("A{c}z"));
        }
    }

    inputs.push(sexp::format_core(&checked(
        &root().join("tests/fixtures/positive/p1.gneiss"),
    )));
    for (i, source) in inputs.iter().enumerate() {
        let expected = canonical(&lexer::read(37, source).unwrap());
        for mode in ["read", "cst"] {
            let (code, vm) = run(mode, source);
            assert_eq!(code, 0, "input {i}: {}", vm.stdout);
            assert_eq!(vm.stdout, expected, "input {i}, {mode}");
        }
    }
}
#[test]
fn modules_slice1_reader_paths_and_rejections_have_exact_spans() {
    let paths = [
        "K.T",
        "IntMap.empty",
        "IntMap.Empty",
        "ord.IntOrd.compare",
        "Outer.Inner.Map",
        "vec.map",
        "opt.Some",
        "math./",
        "A-9_?!.b+*/",
        "a.A.B.c",
        "_",
        "...",
        ":",
        "->",
    ];
    let source = format!("; λ😀\r\n{}", paths.join(" "));
    let mut offset = "; λ😀\r\n".len();
    let mut expected = String::new();
    for path in paths {
        expected.push_str(&format!(
            "37:{offset}..{} atom {path}\n",
            offset + path.len()
        ));
        offset += path.len() + 1;
    }
    for mode in ["read", "cst"] {
        let (code, vm) = run(mode, &source);
        assert_eq!(code, 0, "{}", vm.stdout);
        assert_eq!(vm.stdout, expected);
        for token in [":>", ".K", "K.", "K..T", "ord..IntOrd", "A.+B.C'", "A'.T"] {
            let prefix = "; λ😀\r\n  ";
            let source = format!("{prefix}{token}");
            let (code, vm) = run(mode, &source);
            assert_eq!(code, 1, "{source}");
            let (location, rendered) = vm.stdout.split_once('\n').unwrap();
            assert_eq!(location, format!("37:{}..{}", prefix.len(), source.len()));
            let reason = if token == ":>" {
                "invalid keyword"
            } else {
                "invalid identifier"
            };
            assert!(rendered.contains(reason), "{rendered}");
        }
    }
}

#[test]
fn box1_keywords_and_ellipsis_preserve_kind_and_exact_spans() {
    let source = ":when :else ... : :aZ9-_?!";
    let expected = "37:0..5 keyword when\n37:6..11 keyword else\n37:12..15 atom ...\n37:16..17 atom :\n37:18..26 keyword aZ9-_?!\n";
    for mode in ["read", "cst"] {
        let (code, vm) = run(mode, source);
        assert_eq!(code, 0, "{}", vm.stdout);
        assert_eq!(vm.stdout, expected);
        for bad in [":Foo", ":123", "::", ":a.b", ":a+b", ":a/", ":aλ"] {
            let source = format!("; λ\n  {bad}");
            let (code, vm) = run(mode, &source);
            assert_eq!(code, 1, "{source:?}");
            let (span, rendered) = vm.stdout.split_once('\n').unwrap();
            assert_eq!(span, format!("37:7..{}", 7 + bad.len()));
            assert!(rendered.contains("invalid keyword"), "{rendered}");
        }
    }
}

#[test]
fn box1_keyword_and_ellipsis_formatting_is_idempotent() {
    for source in [
        "(cond [:else body ...])",
        "(:keyword :when :else ... :)",
        "(define-syntax when (syntax-rules [] [(when test body ...) (if test (let [] body ...) ())]))",
        "(cond [condition-with-a-long-name body-with-a-long-name ...] [:else alternate-body-with-a-long-name ...])",
    ] {
        let formatted = format(source);
        assert_eq!(format(&formatted), formatted);
        let (code, original) = run("read", source);
        assert_eq!(code, 0, "{}", original.stdout);
        let (code, rendered) = run("read", &formatted);
        assert_eq!(code, 0, "{}", rendered.stdout);
        let kinds = |output: &str| -> Vec<String> {
            output
                .lines()
                .map(|line| line.split_once(' ').map_or(line, |(_, kind)| kind).to_owned())
                .collect()
        };
        assert_eq!(kinds(&original.stdout), kinds(&rendered.stdout));
    }
}

#[test]
fn box1_parser_rejects_keywords_and_ellipsis_at_exact_token_spans() {
    // Keep the parser graph separate from the reader/formatter harness.
    let temp = Temp::new();
    let program = compile::compile(&checked(&temp.write(
        "test.gneiss",
        r#"(module test)
(import gneiss.compiler.parser as parser)
(import gneiss.span as span)
(define (report result)
  (match result
    [(Ok _) 0]
    [(Err diagnostic)
      (let [location (span.diagnostic-span diagnostic)]
        (io-println (int->str (span.span-file-id location)))
        (io-println (int->str (span.span-start location)))
        (io-println (int->str (span.span-end location)))
        (io-println (span.diagnostic-message diagnostic))
        1)]))
(define (main args)
  (if (str= (vec-get 0 args) "module")
    (report (parser.parse 37 (vec-get 1 args)))
    (report (parser.parse-expr 37 (vec-get 1 args)))))"#,
    )))
    .unwrap();
    for (mode, template) in [
        ("expr", "TOKEN"),
        ("expr", "(f TOKEN)"),
        ("expr", "(TOKEN 1)"),
        ("expr", "(fn [TOKEN] 1)"),
        ("expr", "(fn [[TOKEN : Int]] 1)"),
        ("expr", "(fn [[x : TOKEN]] x)"),
        ("expr", "(fn [[x : [TOKEN]]] x)"),
        ("expr", "(fn [[x : (Pair Int TOKEN)]] x)"),
        ("expr", "(fn [[x : Int -> TOKEN]] x)"),
        ("expr", "(let [TOKEN 1] 1)"),
        ("expr", "(let [(Some TOKEN) x] 1)"),
        ("expr", "(match x [TOKEN 1])"),
        ("expr", "(match x [(Some TOKEN) 1])"),
        ("expr", "(fn TOKEN 1)"),
        ("module", "(module test) (define TOKEN 1)"),
        ("module", "(module test) (define (f TOKEN) 1)"),
        ("module", "(module test) (define-fn f [(TOKEN) 1])"),
        ("module", "(module test) (decl f : TOKEN) (define f 1)"),
        ("module", "(module test) (define-type T (C TOKEN))"),
        ("module", "(module test) (define-record T [f : TOKEN])"),
    ] {
        for (token, reason) in [
            (":when", "unexpected keyword"),
            ("...", "unexpected ellipsis"),
        ] {
            let source = template.replace("TOKEN", token);
            let start = source.find(token).unwrap();
            let mut vm = Vm::new(program.clone());
            let code = vm
                .run(&DefId("test.main".into()), &[mode.into(), source.clone()])
                .unwrap();
            assert_eq!(code, 1, "{source}");
            assert_eq!(
                vm.stdout,
                format!("37\n{start}\n{}\n{reason}\n", start + token.len()),
                "{source}"
            );
        }
    }
}

#[test]
fn s2_n3_errors_match_byte_spans_and_render_scalar_columns() {
    for (bad, reason) in [
        ("[)", "mismatched closing delimiter"),
        ("9223372036854775808", "integer does not fit i64"),
        ("1__2", "invalid integer literal"),
        ("1_", "invalid integer literal"),
        (",", "reserved punctuation"),
        ("#\\u{d800}", "invalid Unicode scalar"),
        ("\"\\q\"", "invalid string escape"),
        ("a..x", "invalid identifier"),
        ("\"unterminated", "unterminated string"),
        ("(unclosed", "unclosed delimiter"),
        ("#", "expected character literal"),
        ("#\\", "empty character literal"),
        ("#\\unknown", "invalid character literal"),
        ("a{", "invalid identifier"),
        ("a\u{a0} b", "invalid identifier"),
        ("\"\\uλ\"", "expected { in Unicode escape"),
        ("#\\u{}", "invalid Unicode escape"),
        ("#\\u{110000}", "invalid Unicode scalar"),
    ] {
        for prefix in ["", "; λ😀\r\n  "] {
            let source = format!("{prefix}{bad}");
            let expected = lexer::read(37, &source).unwrap_err();
            assert!(expected.message.contains(reason), "{expected}");
            let (code, vm) = run("read", &source);
            assert_eq!(code, 1, "{source:?}");
            let (span, rendered) = vm.stdout.split_once('\n').unwrap();
            assert_eq!(
                span,
                format!("37:{}..{}", expected.span.start, expected.span.end),
                "{source:?}"
            );
            assert!(rendered.contains(reason), "{rendered}");
            let offset = expected.span.start as usize;
            let before = &source[..offset];
            let line = before.bytes().filter(|b| *b == b'\n').count() + 1;
            let col = before.rsplit('\n').next().unwrap().chars().count() + 1;
            assert!(
                rendered.starts_with(&format!("input.gneiss:{line}:{col}: ")),
                "{rendered}"
            );
            let underline = rendered.lines().last().unwrap();
            assert_eq!(underline.find('^'), Some(col - 1), "{rendered}");
        }
    }
}
#[test]
fn multiline_reader_matches_values_tokens_and_spans() {
    let cases = [
        ("\"\"", ""),
        ("\"raw\nnewline\"", "raw\nnewline"),
        ("\"\"\"\n\"\"\"", ""),
        ("\"\"\"\nhello\n\"\"\"", "hello"),
        ("\"\"\"\nhello\nworld\n\"\"\"", "hello\nworld"),
        ("\"\"\"\nhello\n\n\"\"\"", "hello\n"),
        ("\"\"\"\n\n\n\"\"\"", "\n"),
        ("\"\"\" \t\r\n\tα😀\r\n\tβ\r\n\t\"\"\"", "α😀\nβ"),
        (
            "\"\"\"\n  a\n\n \n\t\n    \n  b\n  \"\"\"",
            "a\n\n\n\n  \nb",
        ),
        (
            "\"\"\"\n  \\tstart\\nend\\r\\0\\\\\n  \"\"\"",
            "\tstart\nend\r\0\\",
        ),
        (
            "\"\"\"\n  one \" two \"\" ; () []\n  \"\"\"",
            "one \" two \"\" ; () []",
        ),
        ("\"\"\"\n  \\\"\\\"\\\" \"\"\\\"\n  \"\"\"", "\"\"\" \"\"\""),
        ("\"\"\"\n  \\u{3bb}\\u{1f600}\n  \"\"\"", "λ😀"),
        ("\"\"\"\n  raw\rreturn\n  \"\"\"", "raw\rreturn"),
    ];
    for (literal, value) in cases {
        let nodes = lexer::read(37, literal).unwrap();
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].kind, SexpKind::Lit(Literal::String(value.into())));
        assert_eq!(nodes[0].span, Span::new(37, 0, literal.len()));
        // Adjacent closing delimiters and comments must remain outer tokens.
        for source in [
            literal.to_owned(),
            format!("; λ😀\n([{literal}]) ; after\nnext"),
        ] {
            let expected = canonical(&lexer::read(37, &source).unwrap());
            for mode in ["read", "cst"] {
                let (code, vm) = run(mode, &source);
                assert_eq!(code, 0, "{source:?}: {}", vm.stdout);
                assert_eq!(vm.stdout, expected, "{mode}: {source:?}");
            }
        }
    }
}

#[test]
fn multiline_reader_errors_match_exact_reasons_and_spans() {
    let mut cases = vec![
        (
            "\"\"\"hello\"\"\"".to_owned(),
            "multiline string opening delimiter must be followed by a newline",
            0,
            3,
        ),
        (
            "\"\"\" \t".to_owned(),
            "multiline string opening delimiter must be followed by a newline",
            0,
            3,
        ),
        (
            "\"\"\"\r".to_owned(),
            "multiline string opening delimiter must be followed by a newline",
            0,
            3,
        ),
        (
            "\"\"\"\nhello".to_owned(),
            "unterminated multiline string",
            0,
            9,
        ),
        ("\"\"\"\n".to_owned(), "unterminated multiline string", 0, 4),
        (
            "\"\"\"\nhello \"\"\"\n\"\"\"".to_owned(),
            "closing \"\"\" must appear on its own line",
            10,
            13,
        ),
        (
            "\"\"\"\n\\\\\"\"\"\n\"\"\"".to_owned(),
            "closing \"\"\" must appear on its own line",
            6,
            9,
        ),
        (
            "\"\"\"\n x\n  \"\"\"".to_owned(),
            "multiline string line has insufficient indentation",
            4,
            6,
        ),
        (
            "\"\"\"\n\tx\n  \"\"\"".to_owned(),
            "multiline string line has insufficient indentation",
            4,
            6,
        ),
        (
            "\"\"\"\r\n λ😀\r\n  \"\"\"".to_owned(),
            "multiline string line has insufficient indentation",
            5,
            12,
        ),
    ];
    for (escape, reason) in [
        ("\\q", "invalid string escape"),
        ("\\", "invalid string escape"),
        ("\\λ", "invalid string escape"),
        ("\\u", "expected { in Unicode escape"),
        ("\\uλ", "expected { in Unicode escape"),
        ("\\u{}", "invalid Unicode escape"),
        ("\\u{z", "invalid Unicode escape"),
        ("\\u{123", "invalid Unicode escape"),
        ("\\u{d800}", "invalid Unicode scalar"),
        ("\\u{110000}", "invalid Unicode scalar"),
        ("\\u{ffffffffffffffff}", "invalid Unicode scalar"),
    ] {
        let source = format!("\"\"\"\n  λ😀{escape}\n  \"\"\"");
        let start = source.find('\\').unwrap();
        cases.push((source, reason, start, start + escape.len()));
    }
    for (bad, reason, start, end) in cases {
        for prefix in ["", "; λ😀\r\n  "] {
            let source = format!("{prefix}{bad}");
            let expected_span = Span::new(37, prefix.len() + start, prefix.len() + end);
            let error = lexer::read(37, &source).unwrap_err();
            assert_eq!(error.message, reason, "{source:?}");
            assert_eq!(error.span, expected_span, "{source:?}");
            for mode in ["read", "cst"] {
                let (code, vm) = run(mode, &source);
                assert_eq!(code, 1, "{source:?}");
                let (span, rendered) = vm.stdout.split_once('\n').unwrap();
                assert_eq!(
                    span,
                    format!("37:{}..{}", expected_span.start, expected_span.end),
                    "{source:?}"
                );
                assert!(rendered.contains(reason), "{source:?}: {rendered}");
            }
        }
    }
}

#[test]
fn multiline_formatter_preserves_style_values_and_comments() {
    let literals = [
        "\"\"\"\n\"\"\"", "\"\"\"\n\n\n\"\"\"", "\"\"\"\nhello\n\n\"\"\"",
        "\"\"\"\n  a\n\n \n\t\n    \n  b\n  \"\"\"",
        "\"\"\" \t\r\n\tλ😀\r\n\tβ\r\n\t\"\"\"",
        "\"\"\"\n  \" \"\" \"\"\\\" \\\"\\\"\\\" ; () []\n  \\t\\r\\0\\\\\\u{1}\\u{7f}\\u{85}\\u{9f}\n  \"\"\"",
        "\"\"\"\n  raw\rreturn\n  \"\"\"",
        "\"\"\"\n  \"\"\\\"\"\"\\\"\"\n  \"\"\"",
    ];
    for literal in literals {
        for source in [
            literal.to_owned(),
            format!("; before\n(define s {literal}) ; after\n; eof"),
            format!("(let [s {literal} other 1] ; body\n(use s other))"),
            format!("[{literal}] ; vector"),
            format!("(use {literal} ; argument\n42)"),
        ] {
            let output = format(&source);
            assert!(output.contains("\"\"\"\n"), "{output:?}");
            assert_eq!(format(&output), output, "{source:?}");
            assert_eq!(semantics(&output), semantics(&source), "{source:?}");
            assert_eq!(comments(&output), comments(&source), "{source:?}");
        }
    }
    assert_eq!(
        format("[\"\"\"\n  hello\n\n  \"\"\"]"),
        "[\"\"\"\n hello\n\n \"\"\"]\n"
    );
    assert_eq!(format("\"\"\"\n\"\"\""), "\"\"\"\n\"\"\"\n");
    assert_eq!(
        format("\"\"\"\n\"\"\\\"\n\"\"\""),
        "\"\"\"\n\"\"\\\"\n\"\"\"\n"
    );
    assert_eq!(
        comments("\"\"\"\n\" ; inside\n\"\"\" ; outside\n"),
        vec!["; outside"]
    );
}

fn format(source: &str) -> String {
    let (code, vm) = run("format", source);
    assert_eq!(code, 0, "{}", vm.stdout);
    vm.stdout
}
fn semantics(source: &str) -> Vec<Sexp> {
    fn erase(node: &mut Sexp) {
        node.span = Span::default();
        if let SexpKind::List(_, xs) = &mut node.kind {
            for x in xs {
                erase(x);
            }
        }
    }
    let mut nodes = lexer::read(0, source).unwrap();
    for x in &mut nodes {
        erase(x);
    }
    nodes
}
// All semicolons in these fixtures are comments, except quoted text. The
// lexical scanner keeps strings/character literals out of the comment oracle.
fn comments(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = source.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                let mut lookahead = chars.clone();
                if lookahead.next() == Some('"') && lookahead.next() == Some('"') {
                    chars.next();
                    chars.next();
                    // Closing triples are recognized only after a newline and
                    // horizontal whitespace, independent of content quotes.
                    let mut line_prefix = false;
                    while let Some(c) = chars.next() {
                        if c == '\n' {
                            line_prefix = true;
                        } else if line_prefix && matches!(c, ' ' | '\t') {
                            continue;
                        } else {
                            let mut lookahead = chars.clone();
                            if line_prefix
                                && c == '"'
                                && lookahead.next() == Some('"')
                                && lookahead.next() == Some('"')
                            {
                                chars.next();
                                chars.next();
                                break;
                            }
                            line_prefix = false;
                        }
                    }
                } else {
                    while let Some(c) = chars.next() {
                        if c == '\\' {
                            chars.next();
                        } else if c == '"' {
                            break;
                        }
                    }
                }
            }
            '#' if chars.peek() == Some(&'\\') => {
                chars.next();
                chars.next();
            }
            ';' => {
                let mut text = String::from(";");
                while chars.peek().is_some_and(|c| *c != '\n') {
                    text.push(chars.next().unwrap());
                }
                // CRLF is a line ending, not part of a comment's content.
                if text.ends_with('\r') {
                    text.pop();
                }
                out.push(text);
            }
            _ => {}
        }
    }
    out
}
#[test]
fn s2_p6_formatter_is_idempotent_semantic_and_comment_preserving() {
    let fixtures = [
        "", " \t\r\n", "; only comment", "; leading\n\n\n( define x 1_000) ; inline\n; standalone\n(define y ( ; inside\n))\n; EOF",
        "; leading\r\n(define (f x)\n(let [a (+ x 1)\n\n b (+ a 2)]\n; body\n(match b\n [0 \"λ;not comment\"] ; clause\n\n [_ #\\😀]))) ; trailing\n; EOF",
        "(define-fn choose\n [(None) 0]\n\n [((Some x)) (+ x 1)])\n(define-type (Tree a) Leaf (Branch a (Tree a) (Tree a)))\n(define-record Item [value : Int] [label : String])\n(~> starting-value-with-a-long-name (transform-with-another-long-name 1) (finish-with-a-long-name 2))",
        "(if true (fn [x] (+ x 1)) (fn [x] (- x 1)))\n[ #\\u{1f600} \"a\\n\\u{3bb}\" -9_223_372_036_854_775_808 ]\n(; empty interior\n)\n",
    ];
    for source in fixtures {
        let output = format(source);
        assert_eq!(format(&output), output, "{source}");
        assert_eq!(semantics(&output), semantics(source), "{source}");
        assert_eq!(comments(&output), comments(source), "{source}");
        assert!(!output.contains("\n\n\n"), "{output}");
        if !output.is_empty() {
            assert!(
                output.ends_with('\n') && !output.ends_with("\n\n"),
                "{output:?}"
            );
        }
    }
    assert_eq!(format(" \t\r\n"), "");
    assert_eq!(format("( define x 1_000 )"), "(define x 1000)\n");
}
#[test]
fn formatter_preserves_function_body_newlines_only() {
    let cases = [
        ("(define (inc x) (+ x 1))", "(define (inc x) (+ x 1))\n"),
        (
            "(define (inc x)\n  (+ x 1))",
            "(define (inc x)\n  (+ x 1))\n",
        ),
        ("(define\n  (inc x) (+ x 1))", "(define (inc x) (+ x 1))\n"),
        ("(define x\n  42)", "(define x 42)\n"),
        ("(fn [x]\n  (+ x 1))", "(fn [x] (+ x 1))\n"),
        (
            "(define (outer x)\n  (define (inner y)\n    (+ x y))\n  (inner x))",
            "(define (outer x)\n  (define (inner y)\n    (+ x y))\n  (inner x))\n",
        ),
        // Atoms and brackets carry the same source-start metadata as parens.
        ("(define (identity x)\n x)", "(define (identity x)\n  x)\n"),
        ("(define (wrap x)\n [x])", "(define (wrap x)\n  [x])\n"),
        ("(define [x]\n 42)", "(define [x] 42)\n"),
        // A newline inside the body must not become a newline before it.
        ("(define (inc x) (+ x\n 1))", "(define (inc x) (+ x 1))\n"),
        (
            "(wrap (define (inc x)\n (+ x 1)))",
            "(wrap\n  (define (inc x)\n    (+ x 1)))\n",
        ),
        (
            "(define (inc x) ; header\n ; body\n (+ x 1)) ; trailing",
            "(define (inc x) ; header\n  ; body\n  (+ x 1)) ; trailing\n",
        ),
    ];
    for (source, expected) in cases {
        for (source, expected) in [
            (source.to_owned(), expected.to_owned()),
            (
                format!("; before\n{source}\n; after"),
                format!("; before\n{expected}; after\n"),
            ),
        ] {
            let output = format(&source);
            assert_eq!(output, expected, "{source}");
            assert_eq!(format(&output), output, "{source}");
            assert_eq!(semantics(&output), semantics(&source), "{source}");
            assert_eq!(comments(&output), comments(&source), "{source}");
        }
    }
}

#[test]
fn formatter_structural_breaks_are_mandatory_and_propagate_to_parents() {
    let cases = [
        (
            "(let [len (vec-len items)] (go 0 []))",
            "(let [len (vec-len items)]\n  (go 0 []))\n",
        ),
        (
            "(let [a 1 b 2] (+ a b))",
            "(let [a 1\n      b 2]\n  (+ a b))\n",
        ),
        (
            "(let [mapped (~> [1 2 3] (map f))] mapped)",
            "(let [mapped (~> [1 2 3]\n                 (map f))]\n  mapped)\n",
        ),
        ("(define x 42)", "(define x 42)\n"),
        ("(define (inc x) (+ x 1))", "(define (inc x) (+ x 1))\n"),
        ("(fn [x] (+ x 1))", "(fn [x] (+ x 1))\n"),
        (
            "(define (f x) (print x) 0)",
            "(define (f x)\n  (print x)\n  0)\n",
        ),
        ("(fn [x] (print x) 0)", "(fn [x]\n  (print x)\n  0)\n"),
        (
            "(define (f x) (define y 1) y)",
            "(define (f x)\n  (define y 1)\n  y)\n",
        ),
        ("(fn [x] (define y 1) y)", "(fn [x]\n  (define y 1)\n  y)\n"),
        ("(define x (if c a b))", "(define x\n  (if c a b))\n"),
        ("(fn [x] (let [y x] y))", "(fn [x]\n  (let [y x]\n    y))\n"),
        ("(match x [0 1] [_ 2])", "(match x\n  [0 1]\n  [_ 2])\n"),
        ("(define-fn f [x x])", "(define-fn f\n  [x x])\n"),
        ("(~> [1 2 3] (map f))", "(~> [1 2 3]\n    (map f))\n"),
        ("(~> (let [x 1] x) f)", "(~> (let [x 1]\n      x)\n  f)\n"),
        ("(if c a b)", "(if c a b)\n"),
        ("(if c (if d a b) e)", "(if c\n  (if d a b)\n  e)\n"),
        (
            "(if c a (let [x 1] x))",
            "(if c\n  a\n  (let [x 1]\n    x))\n",
        ),
        ("(define-type Empty)", "(define-type Empty)\n"),
        ("(define-type T (T Int))", "(define-type T (T Int))\n"),
        ("(define-type T A B)", "(define-type T\n  A\n  B)\n"),
        (
            "(define-record R [x : Int])",
            "(define-record R [x : Int])\n",
        ),
        (
            "(define-record R [x : Int] [y : Int])",
            "(define-record R\n  [x : Int]\n  [y : Int])\n",
        ),
        // Brackets are data/pattern containers, not form-head dispatch sites.
        ("[let match if]", "[let match if]\n"),
        ("(wrap (match x [a b]))", "(wrap\n  (match x\n    [a b]))\n"),
        (
            "(let [a 1 ; first\n b 2] ; bindings\n (+ a b))",
            "(let [a 1 ; first\n      b 2] ; bindings\n  (+ a b))\n",
        ),
    ];
    for (source, expected) in cases {
        assert_eq!(format(source), expected, "{source}");
        assert_eq!(format(expected), expected, "{source}");
        assert_eq!(semantics(source), semantics(expected), "{source}");
        assert_eq!(comments(source), comments(expected), "{source}");
    }
    for width in [50, 51] {
        let atom = "x".repeat(width - 9);
        let source = format!("(if c {atom} b)");
        assert_eq!(source.len(), width);
        let expected = if width == 50 {
            format!("{source}\n")
        } else {
            format!("(if c\n  {atom}\n  b)\n")
        };
        assert_eq!(format(&source), expected);
        assert_eq!(format(&expected), expected);
        // A parent cannot bypass the child's local 50-column limit.
        let wrapped = format!("(wrap {source})");
        let output = format(&wrapped);
        assert_eq!(
            output.contains('\n') && output.lines().count() > 1,
            width > 50
        );
        assert_eq!(format(&output), output);
        assert_eq!(semantics(&wrapped), semantics(&output));
    }
    let pattern = "p".repeat(30);
    let branch = "a".repeat(41);
    let source = format!("(let [{pattern} (if c {branch} b)] x)");
    let output = format(&source);
    // A 50-column if at column 37 must break to respect the line budget.
    assert!(output.contains("(if c\n"), "{output}");
    assert_eq!(format(&output), output);
    assert_eq!(semantics(&source), semantics(&output));
    let initial = "x".repeat(77);
    let source = format!("(~> {initial} f)");
    assert_eq!(format(&source), format!("(~> {initial}\n  f)\n"));
    for block in [
        "(let [x 1] x)",
        "(match x [a b])",
        "(if c a b)",
        "(~> x f)",
        "(define-fn f [x x])",
    ] {
        for head in ["(define x", "(fn [x]"] {
            let source = format!("{head} {block})");
            let output = format(&source);
            assert!(output.starts_with(&format!("{head}\n  ")), "{output}");
            assert_eq!(format(&output), output);
            assert_eq!(semantics(&source), semantics(&output));
        }
        for source in [format!("(if c {block} z)"), format!("(if c z {block})")] {
            let output = format(&source);
            assert!(output.starts_with("(if c\n  "), "{output}");
            assert_eq!(format(&output), output);
            assert_eq!(semantics(&source), semantics(&output));
        }
    }
}

#[test]
fn formatter_deep_structural_inputs_use_bounded_vm_frames() {
    for source in [
        format!("{}x{}", "(wrap ".repeat(1000), ")".repeat(1000)),
        format!("{}x{}", "(let [x 1] ".repeat(1000), ")".repeat(1000)),
    ] {
        let (code, vm) = run("format", &source);
        assert_eq!(code, 0, "{}", vm.stdout);
        assert!(
            vm.max_frames <= 64,
            "formatter used {} frames",
            vm.max_frames
        );
        assert_eq!(format(&vm.stdout), vm.stdout);
        assert_eq!(semantics(&source), semantics(&vm.stdout));
    }
}

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .env_remove("GNEISS_FRONTEND")
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .env_remove("GNEISS_CACHE_DIR")
        .env("GNEISS_NO_CACHE", "1")
        .args(["run", "--frontend", "seed", "--root"])
        .arg(root().join("compiler"))
        .arg("--root")
        .arg(root().join("tools"))
        .arg("--root")
        .arg(root().join("stdlib"))
        .arg(root().join("tools/gneiss/fmt-cli.gneiss"))
        .arg("--")
        .args(args)
        .output()
        .unwrap()
}
#[test]
fn s2_p6_all_modules_are_self_formatted() {
    let mut paths = modules();
    paths.push(root().join("examples/basic.gneiss"));
    let mut args = vec!["--check"];
    args.extend(paths.iter().map(|p| p.to_str().unwrap()));
    let output = cli(&args);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty());
}
#[test]
fn formatter_cli_stdout_check_and_write() {
    let temp = Temp::new();
    let path = temp.write("messy.gneiss", "( define x 1_000 )\n\n\n");
    let p = path.to_str().unwrap();
    let expected = b"(define x 1000)\n";
    let output = cli(&[p]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert_eq!(output.stdout, expected);
    assert!(output.stderr.is_empty());
    let output = cli(&["--check", p]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains(p));
    let output = cli(&["--write", p]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert_eq!(fs::read(&path).unwrap(), expected);
    assert_eq!(cli(&["--check", p]).status.code(), Some(0));
    let empty = temp.write("empty.gneiss", " \n\t");
    let output = cli(&[empty.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stdout.is_empty());
    for args in [
        vec![],
        vec!["--check"],
        vec!["--write"],
        vec!["--unknown", p],
        vec!["-x"],
        vec!["--write", "--unknown"],
        vec!["--check", "--unknown"],
    ] {
        let output = cli(&args);
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        let expected = match args.as_slice() {
            [] | ["--check"] | ["--write"] => {
                "usage: fmt-cli <file> | --check <file>... | --write <file>...\n"
            }
            ["-x"] => "unknown flag: -x\n",
            _ => "unknown flag: --unknown\n",
        };
        assert_eq!(
            String::from_utf8(output.stderr).unwrap(),
            expected,
            "{args:?}"
        );
    }
}
#[test]
fn s2_n4_formatter_parse_failures_preserve_original_bytes() {
    let temp = Temp::new();
    let source = "; λ😀\n[)\n";
    let path = temp.write("broken.gneiss", source);
    for mode in [None, Some("--check"), Some("--write")] {
        let mut args: Vec<_> = mode.into_iter().collect();
        args.push(path.to_str().unwrap());
        let output = cli(&args);
        assert_eq!(output.status.code(), Some(1));
        let err = String::from_utf8(output.stderr).unwrap();
        assert!(err.contains(&format!("{}:2:2:", path.display())), "{err}");
        assert!(err.contains("mismatched closing delimiter"), "{err}");
        assert!(err.contains("\n[)\n ^"), "{err}");
        assert_eq!(fs::read(&path).unwrap(), source.as_bytes());
    }
}

#[test]
fn reader_large_and_deep_inputs_use_bounded_vm_frames() {
    for (source, count) in [
        ("atom ".repeat(10000), 10000),
        (format!("{}x{}", "(".repeat(2000), ")".repeat(2000)), 1),
    ] {
        let (code, vm) = run("count", &source);
        assert_eq!(code, 0, "{}", vm.stdout);
        assert_eq!(vm.stdout, format!("{count}\n"));
        assert!(vm.max_frames <= 64, "reader used {} frames", vm.max_frames);
    }
}

#[test]
fn formatter_breaks_forms_bindings_and_pipeline_at_consistent_columns() {
    let source = "(define-fn choose [(None) 0]\n\n[((Some x)) (+ x 1)])\n(define (foo x) ; body follows\n(let [first-binding-with-a-long-name (compute-with-a-long-name x) second-binding-with-a-long-name (compute-with-a-long-name x)] (+ first-binding-with-a-long-name second-binding-with-a-long-name)))\n(~> starting-value-with-a-long-name (transform-with-another-long-name 1) (finish-with-a-long-name 2))";
    let expected = "(define-fn choose\n  [(None) 0]\n\n  [((Some x)) (+ x 1)])\n(define (foo x) ; body follows\n  (let [first-binding-with-a-long-name (compute-with-a-long-name x)\n        second-binding-with-a-long-name (compute-with-a-long-name x)]\n    (+ first-binding-with-a-long-name second-binding-with-a-long-name)))\n(~> starting-value-with-a-long-name\n    (transform-with-another-long-name 1)\n    (finish-with-a-long-name 2))\n";
    assert_eq!(format(source), expected);
    assert_eq!(format(expected), expected);
    assert_eq!(semantics(source), semantics(expected));
    let unicode = format!("(define x \"{}\")", "λ".repeat(60));
    assert_eq!(format(&unicode), format!("{unicode}\n"));
}

#[test]
fn formatter_cli_processes_all_files_and_renders_read_errors() {
    let temp = Temp::new();
    let bad = temp.write("bad.gneiss", "[)");
    let good = temp.write("good.gneiss", "( define y 2 )");
    let output = cli(&["--check", bad.to_str().unwrap(), good.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains(&format!(
            "{}:1:2: mismatched closing delimiter",
            bad.display()
        )),
        "{stderr}"
    );
    assert!(stderr.contains("\n[)\n ^"), "{stderr}");
    assert!(
        stderr.contains(&format!("unformatted: {}", good.display())),
        "{stderr}"
    );
    assert_eq!(fs::read_to_string(&good).unwrap(), "( define y 2 )");
    let output = cli(&["--write", bad.to_str().unwrap(), good.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains(&format!(
            "{}:1:2: mismatched closing delimiter",
            bad.display()
        )),
        "{stderr}"
    );
    assert!(stderr.contains("\n[)\n ^"), "{stderr}");
    assert_eq!(fs::read_to_string(&bad).unwrap(), "[)");
    assert_eq!(fs::read_to_string(&good).unwrap(), "(define y 2)\n");
    let missing = temp.0.join("missing.gneiss");
    let reason = fs::read_to_string(&missing).unwrap_err().to_string();
    for mode in [None, Some("--check")] {
        let mut args: Vec<_> = mode.into_iter().collect();
        args.push(missing.to_str().unwrap());
        let output = cli(&args);
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains(&format!("{}:1:1:", missing.display())),
            "{stderr}"
        );
        assert!(stderr.contains(&reason), "{stderr}");
        assert!(stderr.contains("\n\n^"), "{stderr}");
    }
    assert!(!missing.exists());
}
