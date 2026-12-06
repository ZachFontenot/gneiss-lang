use gneiss::{
    diag::{render_diagnostic, Diagnostic},
    resolve::{self, SourceFile},
    span::Span,
    types::infer,
};
use std::collections::BTreeMap;

fn failure(source: &str) -> Diagnostic {
    resolve::resolve_source(source)
        .and_then(|program| infer::infer(&program))
        .unwrap_err()
}

fn slice(source: &str, span: Span) -> &str {
    assert_eq!(span.file_id, 0);
    &source[span.start as usize..span.end as usize]
}

#[test]
fn arguments_and_body_expectations() {
    for (body, fragment, title, reason, hint) in [
        (
            r#"(bytes-len "abc")"#,
            r#""abc""#,
            "TYPE MISMATCH",
            "expected `Bytes`, got `String`",
            Some("bytes-from-str"),
        ),
        (
            r#"(str-byte-len (bytes-from-str "x"))"#,
            r#"(bytes-from-str "x")"#,
            "TYPE MISMATCH",
            "expected `String`, got `Bytes`",
            Some("bytes-to-str"),
        ),
        (
            "(io-println 1)",
            "1",
            "TYPE MISMATCH",
            "The 1st argument to `io-println` has the wrong type: expected `String`, got `Int`",
            Some("int->str"),
        ),
        (
            "(+ 2 \"x\")",
            "\"x\"",
            "TYPE MISMATCH",
            "The 2nd argument to `+` has the wrong type: expected `Int`, got `String`",
            Some("str->int"),
        ),
        (
            "(io-println #\\a)",
            "#\\a",
            "TYPE MISMATCH",
            "expected `String`, got `Char`",
            Some("chars->str"),
        ),
        (
            "(+ #\\a 0)",
            "#\\a",
            "TYPE MISMATCH",
            "expected `Int`, got `Char`",
            Some("char->int"),
        ),
        (
            "(if 23 1 2)",
            "23",
            "TYPE MISMATCH",
            "The condition of `if` must be `Bool`, got `Int`",
            None,
        ),
        (
            "(match 42 [true 0])",
            "true",
            "TYPE MISMATCH",
            "Pattern has type `Bool`, which does not match scrutinee type `Int`",
            None,
        ),
        ("(23 0)", "23", "NOT A FUNCTION", "has type `Int`", None),
        ("(+ 1 2 33)", "33", "TOO MANY ARGUMENTS", "given 3", None),
        (
            "(fn [x] 42 x)",
            "42",
            "TYPE MISMATCH",
            "Non-final expression in body must have type `Unit`, got `Int`",
            Some("Bind its value with `let`, or remove it if unused."),
        ),
    ] {
        let source = format!("(module app) (define bad {body})");
        let d = failure(&source);
        assert_eq!(slice(&source, d.span), fragment);
        assert_eq!(d.title.as_deref(), Some(title));
        assert!(d.message.contains(reason), "{d}");
        if let Some(hint) = hint {
            assert!(d.hint.as_deref().unwrap().contains(hint), "{d:?}");
        }
    }
}

#[test]
fn mismatches_locate_related_expressions() {
    for (forms, primary, secondary, reason, note) in [
        (
            "(define bad (if true 123 false))",
            "false",
            "123",
            "The branches of `if` disagree",
            "The `then` branch has type `Int`",
        ),
        (
            "(define bad (match true [true 123] [false \"no\"]))",
            "[false \"no\"]",
            "[true 123]",
            "Branch 2 of `match` has type `String`, expected `Int`",
            "Branch 1 has type `Int`",
        ),
        (
            "(decl bad : Bool) (define bad 42)",
            "(define bad 42)",
            "(decl bad : Bool)",
            "Definition `bad` does not match its `decl`: declared `Bool`, inferred `Int`",
            "Declared here as `Bool`",
        ),
        (
            "(define bad [23 true])",
            "true",
            "23",
            "Element 2 of vector has type `Bool`, expected `Int`",
            "Element 1 has type `Int`",
        ),
    ] {
        let source = format!("(module app) {forms}");
        let d = failure(&source);
        assert_eq!(slice(&source, d.span), primary);
        assert_eq!(d.title.as_deref(), Some("TYPE MISMATCH"));
        assert!(d.message.contains(reason), "{d}");
        assert_eq!(d.notes.len(), 1);
        assert_eq!(slice(&source, d.notes[0].span), secondary);
        assert_eq!(d.notes[0].label, note);
    }
}

#[test]
fn missing_patterns_reconstruct_nested_constructors() {
    for (arms, missing) in [
        ("[((Some x)) x]", "`None`"),
        ("[(true) 1]", "`false`"),
        ("[(None) 0] [((Some (Some x))) x]", "`(Some None)`"),
        ("[(true true) 0]", "`(false _)`, `(true false)`"),
    ] {
        let def = format!("(define-fn incomplete {arms})");
        let source = format!("(module app) {def}");
        let d = failure(&source);
        assert_eq!(slice(&source, d.span), def);
        assert_eq!(d.title.as_deref(), Some("NON-EXHAUSTIVE MATCH"));
        assert_eq!(
            d.message,
            format!("non-exhaustive patterns: missing {missing}")
        );
        assert_eq!(
            d.hint.as_deref(),
            Some("Add a matching clause or a wildcard `_` fallback.")
        );
    }
}

#[test]
fn in_scope_spelling_suggestions() {
    for (form, bad, title, suggested) in [
        (
            "(define f io-prntln)",
            "io-prntln",
            "UNKNOWN VALUE",
            "io-println",
        ),
        (
            "(define (f target) targt)",
            "targt",
            "UNKNOWN VALUE",
            "target",
        ),
        (
            "(decl f : Opion Int) (define f None)",
            "Opion",
            "UNKNOWN TYPE",
            "Option",
        ),
        (
            "(define (f x) (match x [Sme 1]))",
            "Sme",
            "UNKNOWN CONSTRUCTOR",
            "Some",
        ),
        (
            "(decl f : Strng) (define f 1)",
            "Strng",
            "UNKNOWN TYPE",
            "String",
        ),
        (
            "(define (f x) (match x [Nne 1]))",
            "Nne",
            "UNKNOWN CONSTRUCTOR",
            "None",
        ),
    ] {
        let source = format!("(module app) {form}");
        let d = failure(&source);
        assert_eq!(slice(&source, d.span), bad);
        assert!(d.message.contains(bad));
        assert_eq!(d.title.as_deref(), Some(title));
        assert_eq!(
            d.hint.as_deref(),
            Some(format!("Did you mean `{suggested}`?").as_str())
        );
    }
    for (form, bad, title, suggested, message) in [
        (
            "(import vec) (define f map)",
            "map",
            "UNKNOWN VALUE",
            "vec.map",
            "unknown value `map`",
        ),
        (
            "(import vec [maap])",
            "(import vec [maap])",
            "UNKNOWN EXPORT",
            "map",
            "item maap is not exported",
        ),
        (
            "(import vee)",
            "(import vee)",
            "UNKNOWN MODULE",
            "vec",
            "module not found: vee",
        ),
    ] {
        let source = format!("(module app) {form}");
        let files = BTreeMap::from([
            ("app".into(), source.clone()),
            ("vec".into(), "(module vec) (define map 1)".into()),
        ]);
        let d = resolve::resolve_sources(&files)
            .and_then(|p| infer::infer(&p))
            .unwrap_err();
        assert_eq!(slice(&source, d.span), bad);
        assert_eq!(d.title.as_deref(), Some(title));
        assert_eq!(
            d.hint.as_deref(),
            Some(format!("Did you mean `{suggested}`?").as_str())
        );
        assert_eq!(d.message, message);
    }
}

#[test]
fn short_unknown_values_do_not_suggest_unrelated_symbols() {
    for name in ["x", "xs"] {
        let source = format!("(module app) (define bad {name})");
        let diagnostic = failure(&source);
        assert_eq!(slice(&source, diagnostic.span), name);
        assert_eq!(diagnostic.message, format!("unknown value `{name}`"));
        assert_eq!(diagnostic.title.as_deref(), Some("UNKNOWN VALUE"));
        assert_eq!(diagnostic.hint, None);
    }
}

#[test]
fn delimiters_point_back_to_innermost_opening() {
    for (source, offset, reason) in [
        ("([", 2, "unclosed delimiter"),
        ("([)", 2, "mismatched closing delimiter"),
        ("(x", 2, "unclosed delimiter"),
    ] {
        let d = failure(source);
        assert_eq!(d.message, reason);
        assert_eq!(d.title.as_deref(), Some("SYNTAX ERROR"));
        assert_eq!(d.span, Span::new(0, offset, source.len()));
        assert_eq!(d.notes.len(), 1);
        let start = source.rfind(['(', '[']).unwrap();
        assert_eq!(d.notes[0].span, Span::new(0, start, start + 1));
        assert_eq!(d.notes[0].label, "opened here");
    }
}

#[test]
fn renderer_handles_unicode_related_files_and_unknown_locations() {
    let sources = [
        SourceFile {
            path: "a".into(),
            text: "éx".into(),
        },
        SourceFile {
            path: "b".into(),
            text: "\nsecond".into(),
        },
    ];
    let d = Diagnostic::new(Span::new(0, 2, 3), "summary")
        .with_label("label")
        .with_note(Span::new(1, 1, 7), "related")
        .with_note(Span::new(8, 4, 7), "external");
    let rendered = render_diagnostic(&d, &sources);
    for part in [
        "a:1:2",
        "1 | éx\n    |  ^ label",
        "b:2:1",
        "2 | second\n    | ^^^^^^ related",
        "file 8:4..7 — external",
    ] {
        assert!(rendered.contains(part), "{rendered}");
    }
    assert_eq!(d.to_string(), "summary (file 0:2..3)");
}

#[test]
fn polymorphic_and_infinite_types_name_the_conflicting_variables() {
    let source = "(module app) (decl f : item -> item) (define (f x) (+ x 1))";
    let d = failure(source);
    assert_eq!(slice(source, d.span), "(define (f x) (+ x 1))");
    assert_eq!(
        d.message,
        "cannot unify rigid type variable `item` with `Int`"
    );
    assert_eq!(slice(source, d.notes[0].span), "(decl f : item -> item)");
    assert!(d.hint.as_deref().unwrap().contains("polymorphic decl"));

    let source = "(module app) (define (f x) (x x))";
    let d = failure(source);
    let start = source.rfind('x').unwrap();
    assert_eq!(d.span, Span::new(0, start, start + 1));
    assert!(d.message.contains("`a` occurs inside `a -> b`"), "{d}");
}

#[test]
fn many_missing_constructors_are_capped() {
    let def = "(define (incomplete x) (match x [A 1]))";
    let source = format!("(module app) (define-type Letter A B C D E F G) {def}");
    let d = failure(&source);
    assert_eq!(slice(&source, d.span), "(match x [A 1])");
    assert_eq!(
        d.message,
        "non-exhaustive patterns: missing `B`, `C`, `D`, `E`, ..."
    );
}

#[test]
fn same_named_nominal_types_are_qualified_on_both_sides() {
    let source = "(module z) (import a) (import b) (decl consume : a.Foo -> Int) (define (consume _) 0) (define result (consume b.B))";
    let sources = BTreeMap::from([
        ("a".into(), "(module a) (define-type Foo A)".into()),
        ("b".into(), "(module b) (define-type Foo B)".into()),
        ("z".into(), source.into()),
    ]);
    let program = resolve::resolve_sources(&sources).unwrap();
    let error = infer::infer(&program).unwrap_err();
    assert!(
        error.message.contains("expected `a.Foo`, got `b.Foo`"),
        "{}",
        error.message
    );
    let file = program
        .sources
        .iter()
        .position(|file| file.text == source)
        .unwrap();
    let start = source.find("b.B").unwrap();
    assert_eq!(error.span, Span::new(file as u32, start, start + 3));
}

#[test]
fn self_hosted_rich_rendering_and_encoding_match_rust() {
    use gneiss::{
        core::ir::DefId,
        vm::{
            compile,
            heap::{Object, Value},
            host_io::SandboxHostIo,
            vm::Vm,
        },
    };
    let files = vec![
        SourceFile {
            path: "first.gneiss".into(),
            text: "\tλ value\r\nsecond line\n".into(),
        },
        SourceFile {
            path: "other.gneiss".into(),
            text: "(decl value : Int)\n".into(),
        },
    ];
    let cases = [
        Diagnostic::new(Span::new(0, 4, 9), "A precise mismatch.")
            .with_title("TYPE MISMATCH")
            .with_label("expected `Int`")
            .with_note(Span::new(0, 1, 3), "same file")
            .with_note(Span::new(1, 0, 18), "declared here")
            .with_note(Span::new(9, 2, 4), "unavailable source")
            .with_hint("Try a different value."),
        Diagnostic::new(Span::new(0, 1, 12), "multiline"),
        Diagnostic::new(Span::new(0, 0, 0), "empty"),
        Diagnostic::new(Span::new(0, 2, 3), "inside UTF-8 scalar"),
        Diagnostic::new(Span::new(0, 1, 99), "out of bounds"),
        Diagnostic::new(Span::new(8, 0, 1), "missing file"),
    ];
    let sp = |s: Span| format!("(s.Span {} {} {})", s.file_id, s.start, s.end);
    let mut code = String::from(
        "(module rich_test) (import gneiss.compiler.diag as d) (import gneiss.span as s)\n",
    );
    code.push_str(&format!("(define files (int-map-insert 1 (s.source-file 1 {:?} {:?}) (int-map-insert 0 (s.source-file 0 {:?} {:?}) int-map-empty)))\n", files[1].path.to_str().unwrap(), files[1].text, files[0].path.to_str().unwrap(), files[0].text));
    for (index, diagnostic) in cases.iter().enumerate() {
        let mut expression = format!(
            "(d.diagnostic {} {:?})",
            sp(diagnostic.span),
            diagnostic.message
        );
        for (name, field) in [
            ("with-title", &diagnostic.title),
            ("with-label", &diagnostic.label),
            ("with-hint", &diagnostic.hint),
        ] {
            if let Some(text) = field {
                expression = format!("(d.{name} {text:?} {expression})");
            }
        }
        for note in &diagnostic.notes {
            expression = format!(
                "(d.with-note {} {:?} {expression})",
                sp(note.span),
                note.label
            );
        }
        code.push_str(&format!("(define diagnostic{index} {expression}) (define rendered{index} (d.render-rich-diagnostic files diagnostic{index})) (define encoded{index} (d.encode-diagnostic diagnostic{index}))\n"));
    }
    let mut sources = BTreeMap::from([("rich_test".into(), code)]);
    for path in [
        "compiler/gneiss/compiler/diag.gneiss",
        "tools/gneiss/span.gneiss",
        "stdlib/gneiss/str.gneiss",
        "stdlib/gneiss/vec.gneiss",
        "stdlib/gneiss/list.gneiss",
        "stdlib/gneiss/option.gneiss",
        "stdlib/gneiss/ord.gneiss",
    ] {
        sources.insert(
            path.into(),
            std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
                .unwrap(),
        );
    }
    let program = infer::infer(&resolve::resolve_sources(&sources).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&program).unwrap());
    vm.set_host_io(std::rc::Rc::new(SandboxHostIo));
    vm.initialize().unwrap();
    let read = |name: &str| {
        let Value::Heap(id) = vm.global(&DefId(format!("rich_test.{name}"))).unwrap() else {
            panic!("expected string object");
        };
        let Object::String(text) = vm.heap.get(id) else {
            panic!("expected string");
        };
        text.clone()
    };
    for (index, diagnostic) in cases.iter().enumerate() {
        assert_eq!(
            read(&format!("rendered{index}")),
            render_diagnostic(diagnostic, &files),
            "case {index}"
        );
    }
    assert_eq!(read("encoded0"), "(diagnostic (span 0 4 9) (message \"A precise mismatch.\") (title \"TYPE MISMATCH\") (label \"expected `Int`\") (notes ((note (span 0 1 3) (label \"same file\")) (note (span 1 0 18) (label \"declared here\")) (note (span 9 2 4) (label \"unavailable source\")))) (hint \"Try a different value.\"))");
    assert_eq!(
        read("encoded5"),
        "(diagnostic (span 8 0 1) (message \"missing file\"))"
    );
}
