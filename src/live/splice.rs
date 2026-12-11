//! Source-preserving edits to the named forms in a live module.
use std::collections::{BTreeMap, BTreeSet};

use crate::{
    diag::{Diagnostic, Result},
    sexp_scan::{self, Delimiter, Sexp, SexpKind},
    span::{FileId, Span},
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Decl,
    Value,
    Test,
    Type,
    Macro,
    Sig,
    Struct,
    Functor,
}

fn item(form: &Sexp) -> Option<(&str, Kind)> {
    let SexpKind::List(Delimiter::Paren, parts) = &form.kind else {
        return None;
    };
    let kind = match parts.first()?.atom()? {
        "decl" => Kind::Decl,
        "define-syntax" => Kind::Macro,
        "define-sig" => Kind::Sig,
        "define-struct" => Kind::Struct,
        "define-functor" => Kind::Functor,
        "define" | "define-fn" => Kind::Value,
        "define-test" => Kind::Test,
        "define-type" | "define-record" => Kind::Type,
        _ => return None,
    };
    let name = match &parts.get(1)?.kind {
        SexpKind::Atom(name) => name.as_str(),
        SexpKind::List(_, names) => names.first()?.atom()?,
        _ => return None,
    };
    Some((name, kind))
}

/// Return an immediately preceding block of full-line semicolon comments.
/// Blank lines and trailing comments on earlier forms break the block.
pub(super) fn leading_doc(
    source: &str,
    previous_end: usize,
    offset: usize,
) -> Option<(usize, String)> {
    let previous_form_end = previous_end;
    let prefix = &source[..offset];
    let line_start = prefix.rfind('\n').map_or(0, |i| i + 1);
    if !prefix[line_start..].trim().is_empty() {
        return None;
    }
    let mut end = line_start;
    let mut lines = Vec::new();
    let mut start = end;
    while end > previous_end {
        let previous_end = end - 1;
        let previous_start = source[..previous_end].rfind('\n').map_or(0, |i| i + 1);
        if previous_start < previous_form_end {
            break;
        }
        let line = source[previous_start..previous_end].trim();
        let Some(comment) = line.strip_prefix(';') else {
            break;
        };
        lines.push(comment.trim_start_matches(';').trim_start().to_owned());
        start = previous_start;
        end = previous_start;
    }
    if lines.is_empty() {
        None
    } else {
        lines.reverse();
        Some((start, lines.join("\n")))
    }
}

/// Extract documentation for named definitions and declarations.
/// A definition's own documentation takes precedence over its paired declaration.
pub fn docs(file: FileId, source: &str) -> Result<BTreeMap<String, String>> {
    let forms = sexp_scan::read(file, source)?;
    let mut result = BTreeMap::new();
    for (index, form) in forms.iter().enumerate() {
        let previous_end = index
            .checked_sub(1)
            .map_or(0, |i| forms[i].span.end as usize);
        if let Some((name, kind)) = item(form) {
            if let Some((_, doc)) = leading_doc(source, previous_end, form.span.start as usize) {
                if kind == Kind::Decl {
                    result.entry(name.to_owned()).or_insert(doc);
                } else {
                    result.insert(name.to_owned(), doc);
                }
            }
        }
    }
    Ok(result)
}

/// Replace a batch of named items atomically without rewriting siblings.
/// Incoming diagnostic spans refer to `form_source`; the frontend subsequently
/// validates the complete resulting module with its normal source spans.
pub fn define_form(file: FileId, source: &str, form_source: &str) -> Result<String> {
    let incoming = sexp_scan::read(file, form_source)?;
    if incoming.is_empty() {
        return Err(Diagnostic::new(
            Span::new(file, 0, 0),
            "expected at least one named top-level form",
        ));
    }
    let mut seen = BTreeSet::new();
    let mut names = Vec::with_capacity(incoming.len());
    for form in &incoming {
        let key = item(form)
            .ok_or_else(|| Diagnostic::new(form.span, "expected a named top-level form"))?;
        if !seen.insert(key) {
            return Err(Diagnostic::new(
                form.span,
                format!(
                    "duplicate named top-level form for {} with the same kind",
                    key.0
                ),
            ));
        }
        names.push(key);
    }
    let existing = sexp_scan::read(file, source)?;
    let mut existing_by_name = BTreeMap::new();
    for (index, form) in existing.iter().enumerate() {
        let previous_end = index
            .checked_sub(1)
            .map_or(0, |i| existing[i].span.end as usize);
        if let Some(key) = item(form) {
            existing_by_name.entry(key).or_insert((form, previous_end));
        }
    }
    let mut edits = Vec::new();
    let mut additions = Vec::new();
    for (index, (form, (name, kind))) in incoming.iter().zip(names).enumerate() {
        let previous_end = index
            .checked_sub(1)
            .map_or(0, |i| incoming[i].span.end as usize);
        let doc = leading_doc(form_source, previous_end, form.span.start as usize);
        let start = doc
            .as_ref()
            .map_or(form.span.start as usize, |(start, _)| *start);
        let replacement = &form_source[start..form.span.end as usize];
        if let Some((old, previous_end)) = existing_by_name.get(&(name, kind)) {
            let old_start = if doc.is_some() {
                leading_doc(source, *previous_end, old.span.start as usize)
                    .map_or(old.span.start as usize, |(start, _)| start)
            } else {
                old.span.start as usize
            };
            edits.push((old_start, old.span.end as usize, replacement));
        } else {
            additions.push(replacement);
        }
    }
    edits.sort_by_key(|edit| edit.0);
    let mut result = String::with_capacity(source.len() + form_source.len());
    let mut cursor = 0;
    for (start, end, replacement) in edits {
        result.push_str(&source[cursor..start]);
        result.push_str(replacement);
        cursor = end;
    }
    result.push_str(&source[cursor..]);
    for addition in additions {
        if !result.ends_with('\n') {
            result.push('\n');
        }
        result.push_str(addition);
        result.push('\n');
    }
    Ok(result)
}

/// Remove a named definition and its paired declaration, or a nominal type.
pub fn undefine(file: FileId, source: &str, name: &str) -> Result<String> {
    let forms = sexp_scan::read(file, source)?;
    let mut result = String::with_capacity(source.len());
    let mut cursor = 0;
    for (index, form) in forms.iter().enumerate() {
        let previous_end = index
            .checked_sub(1)
            .map_or(0, |i| forms[i].span.end as usize);
        if item(form).is_some_and(|(found, _)| found == name) {
            let start = leading_doc(source, previous_end, form.span.start as usize)
                .map_or(form.span.start as usize, |(start, _)| start);
            result.push_str(&source[cursor..start]);
            cursor = form.span.end as usize;
        }
    }
    result.push_str(&source[cursor..]);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn module_batch_preserves_siblings_and_attached_documentation() {
        let signature = "(define-sig Ord (type T) (decl compare : T -> T -> Int))";
        let old_structure = "(define-struct IntOrd (type T = Int) (define compare -))";
        let new_structure = "(define-struct IntOrd : Ord (type T = Int) (define compare +))";
        let old_functor = "(define-functor (MakeMap [K : Ord]) (define empty 0))";
        let new_functor = "(define-functor (MakeMap [K : Ord]) :seal MapSig (define empty 1))";
        let source = format!(
            "(module app)\n(import gneiss.ord as ord)\n(export IntOrd MakeMap)\n\n; Ordering docs\n{signature}\n\n; Integer ordering\n; Second line\n{old_structure}\n(define sibling 42)\n\n; Map factory\n{old_functor}\n"
        );
        let incoming = format!("{new_functor}\n{new_structure}");
        let edited = define_form(7, &source, &incoming).unwrap();
        assert_eq!(
            edited,
            source
                .replace(old_structure, new_structure)
                .replace(old_functor, new_functor)
        );
        let documentation = docs(7, &edited).unwrap();
        assert_eq!(documentation["Ord"], "Ordering docs");
        assert_eq!(documentation["IntOrd"], "Integer ordering\nSecond line");
        assert_eq!(documentation["MakeMap"], "Map factory");
        assert!(!documentation.contains_key("empty"));
        assert!(!documentation.contains_key("compare"));

        let incoming = format!("; New map factory\n{old_functor}\n; New ordering\n{old_structure}");
        let replaced = define_form(7, &edited, &incoming).unwrap();
        assert_eq!(
            replaced,
            source
                .replace("; Integer ordering\n; Second line", "; New ordering")
                .replace("; Map factory", "; New map factory")
        );
        let documentation = docs(7, &replaced).unwrap();
        assert_eq!(documentation["Ord"], "Ordering docs");
        assert_eq!(documentation["IntOrd"], "New ordering");
        assert_eq!(documentation["MakeMap"], "New map factory");
    }

    #[test]
    fn changing_module_kind_preserves_the_previous_form() {
        let source = "(module app)\n; Signature docs\n(define-sig Shared (type T))\n";
        let incoming = "(define-struct Shared (type T = Int))";
        assert_eq!(
            define_form(7, source, incoming).unwrap(),
            format!("{source}{incoming}\n")
        );
    }

    #[test]
    fn macro_splicing_preserves_extension_syntax_and_documentation() {
        let old = "(define-syntax choose (syntax-rules [] [(choose x ...) (cond [:else x ...])]))";
        let new = "(define-syntax choose (syntax-rules [] [(choose x ...) (when true x ...)]))";
        let sibling = "(define (f (Pair a b)) (match a [(or 0 1) :when true b] [_ 0]))";
        let source = format!("(module app)\n; choose docs\n{old}\n{sibling}\n");
        let edited = define_form(7, &source, new).unwrap();
        assert_eq!(edited, source.replace(old, new));
        assert_eq!(docs(7, &edited).unwrap()["choose"], "choose docs");
        assert_eq!(
            undefine(7, &edited, "choose").unwrap(),
            format!("(module app)\n\n{sibling}\n")
        );
        let incoming = format!("{new} {new}");
        let error = define_form(7, &source, &incoming).unwrap_err();
        assert!(error.message.contains("duplicate named top-level form"));
        assert_eq!(error.span, Span::new(7, new.len() + 1, incoming.len()));
    }

    #[test]
    fn splice_preserves_siblings_and_paired_declarations() {
        let source = "(module app)\n; f docs\n(decl f : Int -> Int)\n(define (f x) x)\n(define sibling 42)\n";
        let edited = define_form(0, source, "(define (f x) (+ x 1))").unwrap();
        assert_eq!(
            edited,
            source.replace("(define (f x) x)", "(define (f x) (+ x 1))")
        );
        assert_eq!(docs(0, &edited).unwrap()["f"], "f docs");
        assert_eq!(
            undefine(0, &edited, "f").unwrap(),
            "(module app)\n\n\n(define sibling 42)\n"
        );
    }

    #[test]
    fn paired_update_and_type_docs() {
        let source = "(module app)\n(decl f : Int -> Int)\n(define (f x) x)\n";
        let edited = define_form(0, source, "(decl f : Bool -> Bool)\n(define (f x) x)").unwrap();
        assert!(edited.contains("(decl f : Bool -> Bool)"));
        assert!(!edited.contains("Int"));
        let edited = define_form(
            0,
            &edited,
            "; a box\n; with a value\n(define-record (Box a) [value a])",
        )
        .unwrap();
        assert_eq!(docs(0, &edited).unwrap()["Box"], "a box\nwith a value");
    }

    #[test]
    fn batch_replaces_pairs_in_place_and_appends_new_forms_in_order() {
        let source = "(module app)\n; old f docs\n(decl f : Int -> Int)\n(define (f x) x)\n(define sibling 42)\n(decl g : Int -> Int)\n(define (g x) (f x))\n";
        let incoming = "; new g docs\n(decl g : Bool -> Bool)\n(define (g x) (f x))\n(define-type Flag Off On)\n(define (f x) (not x))\n; new f docs\n(decl f : Bool -> Bool)\n(define (enabled flag) (match flag [Off false] [On true]))";
        assert_eq!(
            define_form(0, source, incoming).unwrap(),
            "(module app)\n; new f docs\n(decl f : Bool -> Bool)\n(define (f x) (not x))\n(define sibling 42)\n; new g docs\n(decl g : Bool -> Bool)\n(define (g x) (f x))\n(define-type Flag Off On)\n(define (enabled flag) (match flag [Off false] [On true]))\n"
        );
    }

    #[test]
    fn non_definitions_are_rejected_at_each_offending_form() {
        for offending in [
            "(+ 1 2)",
            "(module other)",
            "(import other)",
            "(define)",
            "42",
        ] {
            let incoming = format!("(define a 1) {offending} (define b 2)");
            let error = define_form(7, "(module app)", &incoming).unwrap_err();
            assert!(error.message.contains("expected a named top-level form"));
            assert_eq!(error.span, Span::new(7, 13, 13 + offending.len()));
        }
    }

    #[test]
    fn empty_batch_is_rejected_at_zero_span() {
        let error = define_form(7, "(module app)", "; only a comment\n").unwrap_err();
        assert!(error
            .message
            .contains("expected at least one named top-level form"));
        assert_eq!(error.span, Span::new(7, 0, 0));
    }

    #[test]
    fn duplicate_name_and_kind_is_rejected_at_duplicate_form() {
        for (first, duplicate) in [
            ("(define a 1)", "(define a 2)"),
            ("(decl f : Int)", "(decl f : Bool)"),
            (
                "(define-type Box Empty)",
                "(define-record Box [value : Int])",
            ),
            ("(define (f x) x)", "(define-fn f [x x])"),
            ("(define-sig Ord)", "(define-sig Ord (type T))"),
            ("(define-struct IntOrd)", "(define-struct IntOrd Other)"),
            (
                "(define-functor (MakeMap [K : Ord]))",
                "(define-functor (MakeMap [A : Ord] [B : Ord]))",
            ),
        ] {
            let incoming = format!("{first} {duplicate}");
            let error = define_form(7, "(module app)", &incoming).unwrap_err();
            assert!(error.message.contains("duplicate named top-level form"));
            assert_eq!(error.span, Span::new(7, first.len() + 1, incoming.len()));
        }
    }

    #[test]
    fn annotated_binding_replaces_the_same_named_item() {
        let source = "(module app)\n(define [answer : Int] 1)\n(define other 2)\n";
        let edited = define_form(0, source, "(define [answer : Int] 42)").unwrap();
        assert_eq!(edited, source.replace("Int] 1)", "Int] 42)"));
        assert_eq!(
            undefine(0, &edited, "answer").unwrap(),
            "(module app)\n\n(define other 2)\n"
        );
    }
}
