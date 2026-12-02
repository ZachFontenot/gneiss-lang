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
