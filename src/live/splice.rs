//! Source-preserving edits to the named forms in a live module.
use std::collections::BTreeMap;

use crate::{
    diag::{Diagnostic, Result},
    span::{FileId, Span},
    syntax::lexer::{self, Delimiter, Sexp, SexpKind},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Decl,
    Value,
    Type,
}

fn item(form: &Sexp) -> Option<(&str, Kind)> {
    let SexpKind::List(Delimiter::Paren, parts) = &form.kind else {
        return None;
    };
    let kind = match parts.first()?.atom()? {
        "decl" => Kind::Decl,
        "define" | "define-fn" => Kind::Value,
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
fn leading_doc(source: &str, offset: usize) -> Option<(usize, String)> {
    let prefix = &source[..offset];
    let line_start = prefix.rfind('\n').map_or(0, |i| i + 1);
    if !prefix[line_start..].trim().is_empty() {
        return None;
    }
    let mut end = line_start;
    let mut lines = Vec::new();
    let mut start = end;
    while end > 0 {
        let previous_end = end - 1;
        let previous_start = source[..previous_end].rfind('\n').map_or(0, |i| i + 1);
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

/// Extract documentation for value, declaration, and nominal type names.
/// A definition's own documentation takes precedence over its paired declaration.
pub fn docs(file: FileId, source: &str) -> Result<BTreeMap<String, String>> {
    let forms = lexer::read(file, source)?;
    let mut result = BTreeMap::new();
    for form in &forms {
        if let Some((name, kind)) = item(form) {
            if let Some((_, doc)) = leading_doc(source, form.span.start as usize) {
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

/// Replace one named item, or its declaration/body pair, without rewriting siblings.
/// Incoming diagnostic spans refer to `form_source`; the frontend subsequently
/// validates the complete resulting module with its normal source spans.
pub fn define_form(file: FileId, source: &str, form_source: &str) -> Result<String> {
    let incoming = lexer::read(file, form_source)?;
    let error_span = incoming.first().map_or(Span::new(file, 0, 0), |f| f.span);
    let invalid = || {
        Diagnostic::new(
            error_span,
            "expected one named top-level form or a paired decl and define",
        )
    };
    if incoming.is_empty() || incoming.len() > 2 {
        return Err(invalid());
    }
    let names = incoming
        .iter()
        .map(item)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(invalid)?;
    if names.len() == 2
        && !(names[0].0 == names[1].0 && names[0].1 == Kind::Decl && names[1].1 == Kind::Value)
    {
        return Err(invalid());
    }
    let existing = lexer::read(file, source)?;
    let mut edits = Vec::new();
    let mut additions = Vec::new();
    for (form, (name, kind)) in incoming.iter().zip(names) {
        let doc = leading_doc(form_source, form.span.start as usize);
        let start = doc
            .as_ref()
            .map_or(form.span.start as usize, |(start, _)| *start);
        let replacement = &form_source[start..form.span.end as usize];
        if let Some(old) = existing.iter().find(|old| item(old) == Some((name, kind))) {
            let old_start = if doc.is_some() {
                leading_doc(source, old.span.start as usize)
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
    let forms = lexer::read(file, source)?;
    let mut result = String::with_capacity(source.len());
    let mut cursor = 0;
    for form in &forms {
        if item(form).is_some_and(|(found, _)| found == name) {
            let start = leading_doc(source, form.span.start as usize)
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
    fn unrelated_forms_are_rejected_at_the_incoming_span() {
        let incoming = "(define a 1) (define b 2)";
        let error = define_form(7, "(module app)", incoming).unwrap_err();
        assert!(error.message.contains("paired decl and define"));
        assert_eq!(error.span, Span::new(7, 0, 12));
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
