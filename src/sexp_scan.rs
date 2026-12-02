//! Language-neutral balanced forms for source discovery and source-preserving edits.
//! Atoms are deliberately opaque: only the selected frontend validates syntax.
#![forbid(unsafe_code)]

use crate::{
    diag::{Diagnostic, Result},
    span::{FileId, Span},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Delimiter {
    Paren,
    Bracket,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Sexp {
    pub kind: SexpKind,
    pub span: Span,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SexpKind {
    Atom(String),
    Literal,
    List(Delimiter, Vec<Sexp>),
}

impl Sexp {
    pub fn atom(&self) -> Option<&str> {
        match &self.kind {
            SexpKind::Atom(name) => Some(name),
            _ => None,
        }
    }
}

struct Frame {
    delimiter: Delimiter,
    start: usize,
    forms: Vec<Sexp>,
}

/// Scan balanced forms without interpreting identifiers, keywords, or literals.
/// An explicit stack keeps nesting from consuming the native call stack.
pub(crate) fn read(file: FileId, source: &str) -> Result<Vec<Sexp>> {
    let mut frames: Vec<Frame> = Vec::new();
    let mut forms = Vec::new();
    let mut cursor = 0;
    while let Some(ch) = source[cursor..].chars().next() {
        let start = cursor;
        cursor += ch.len_utf8();
        let kind = match ch {
            ch if ch.is_whitespace() => continue,
            ';' => {
                while cursor < source.len() && source.as_bytes()[cursor] != b'\n' {
                    cursor += 1;
                }
                continue;
            }
            '(' | '[' => {
                frames.push(Frame {
                    delimiter: if ch == '(' {
                        Delimiter::Paren
                    } else {
                        Delimiter::Bracket
                    },
                    start,
                    forms: Vec::new(),
                });
                continue;
            }
            ')' | ']' => {
                let expected = if ch == ')' {
                    Delimiter::Paren
                } else {
                    Delimiter::Bracket
                };
                if frames
                    .last()
                    .is_none_or(|frame| frame.delimiter != expected)
                {
                    let error = Diagnostic::new(
                        Span::new(file, start, cursor),
                        "mismatched closing delimiter",
                    )
                    .with_title("SYNTAX ERROR");
                    return Err(match frames.last() {
                        Some(frame) => error.with_note(
                            Span::new(file, frame.start, frame.start + 1),
                            "opened here",
                        ),
                        None => error,
                    });
                }
                let frame = frames.pop().expect("matching frame");
                let form = Sexp {
                    kind: SexpKind::List(frame.delimiter, frame.forms),
                    span: Span::new(file, frame.start, cursor),
                };
                append(&mut frames, &mut forms, form);
                continue;
            }
            '"' => {
                let multiline = source[start..].starts_with("\"\"\"");
                let terminator = if multiline { "\"\"\"" } else { "\"" };
                if multiline {
                    cursor += 2;
                }
                loop {
                    if source[cursor..].starts_with(terminator) {
                        cursor += terminator.len();
                        break;
                    }
                    let Some(next) = source[cursor..].chars().next() else {
                        return Err(Diagnostic::new(
                            Span::new(file, start, cursor),
                            if multiline {
                                "unterminated multiline string"
                            } else {
                                "unterminated string"
                            },
                        ));
                    };
                    cursor += next.len_utf8();
                    if next == '\\' {
                        if let Some(escaped) = source[cursor..].chars().next() {
                            cursor += escaped.len_utf8();
                        }
                    }
                }
                SexpKind::Literal
            }
            '#' if source[cursor..].starts_with('\\') => {
                cursor += 1;
                // The first character may itself be a delimiter, quote, or semicolon.
                let Some(first) = source[cursor..].chars().next() else {
                    return Err(Diagnostic::new(
                        Span::new(file, start, cursor),
                        "empty character literal",
                    ));
                };
                cursor += first.len_utf8();
                while let Some(next) = source[cursor..].chars().next() {
                    if boundary(next) {
                        break;
                    }
                    cursor += next.len_utf8();
                }
                SexpKind::Literal
            }
            _ => {
                while let Some(next) = source[cursor..].chars().next() {
                    if boundary(next) {
                        break;
                    }
                    cursor += next.len_utf8();
                }
                SexpKind::Atom(source[start..cursor].to_owned())
            }
        };
        append(
            &mut frames,
            &mut forms,
            Sexp {
                kind,
                span: Span::new(file, start, cursor),
            },
        );
    }
    if let Some(frame) = frames.last() {
        return Err(
            Diagnostic::new(Span::new(file, cursor, cursor), "unclosed delimiter")
                .with_title("SYNTAX ERROR")
                .with_note(Span::new(file, frame.start, frame.start + 1), "opened here"),
        );
    }
    Ok(forms)
}

fn boundary(ch: char) -> bool {
    ch.is_whitespace() || "()[];\"".contains(ch)
}

fn append(frames: &mut [Frame], forms: &mut Vec<Sexp>, form: Sexp) {
    match frames.last_mut() {
        Some(frame) => frame.forms.push(form),
        None => forms.push(form),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_atoms_and_nested_spans() {
        let source = "; ignored (\n(module app) [(:when ... :else :from strange,@{})]";
        let forms = read(7, source).unwrap();
        assert_eq!(forms.len(), 2);
        assert_eq!(forms[0].span, Span::new(7, 12, 24));
        let SexpKind::List(Delimiter::Bracket, outer) = &forms[1].kind else {
            panic!("bracket")
        };
        let SexpKind::List(Delimiter::Paren, atoms) = &outer[0].kind else {
            panic!("paren")
        };
        assert_eq!(
            atoms.iter().map(Sexp::atom).collect::<Vec<_>>(),
            vec![
                Some(":when"),
                Some("..."),
                Some(":else"),
                Some(":from"),
                Some("strange,@{}")
            ]
        );
        for atom in atoms {
            assert_eq!(
                &source[atom.span.start as usize..atom.span.end as usize],
                atom.atom().unwrap()
            );
        }
    }

    #[test]
    fn strings_comments_and_delimiter_characters_are_opaque() {
        let source = r###"(#\) #\[ #\; #\" #\λ #\u{1f600} ")];\"" """
[(; \""" still string
""") ; ignored ]
:when"###;
        let forms = read(7, source).unwrap();
        assert_eq!(forms.len(), 2);
        assert_eq!(forms[1].atom(), Some(":when"));
        let SexpKind::List(Delimiter::Paren, literals) = &forms[0].kind else {
            panic!("paren")
        };
        assert_eq!(literals.len(), 8);
        assert!(literals.iter().all(|form| form.kind == SexpKind::Literal));
    }

    #[test]
    fn adjacent_character_delimiters_and_unicode_comments_keep_byte_spans() {
        let source = "; λ😀\r\n(#\\)) [#\\[] (#\\;) [#\\\"] :when";
        let forms = read(11, source).unwrap();
        assert_eq!(forms.len(), 5);
        let first = source.find('(').unwrap();
        for (index, form) in forms[..4].iter().enumerate() {
            let start = first + index * 6;
            assert_eq!(form.span, Span::new(11, start, start + 5));
            let SexpKind::List(_, characters) = &form.kind else {
                panic!("expected character in a list")
            };
            assert_eq!(characters.len(), 1);
            assert_eq!(characters[0].kind, SexpKind::Literal);
            assert_eq!(characters[0].span, Span::new(11, start + 1, start + 4));
        }
        assert_eq!(forms[4].span, Span::new(11, first + 24, source.len()));
        assert_eq!(forms[4].atom(), Some(":when"));
    }

    #[test]
    fn delimiter_errors_retain_innermost_opening_after_unicode() {
        for suffix in [")", ""] {
            let source = format!("; λ😀\r\n(:when [value{suffix}");
            let error = read(11, &source).unwrap_err();
            let end = source.len();
            let (message, start) = if suffix.is_empty() {
                ("unclosed delimiter", end)
            } else {
                ("mismatched closing delimiter", end - 1)
            };
            assert!(error.message.contains(message));
            assert_eq!(error.span, Span::new(11, start, end));
            assert_eq!(error.notes.len(), 1);
            let opening = source.find('[').unwrap();
            assert_eq!(error.notes[0].span, Span::new(11, opening, opening + 1));
            assert_eq!(error.notes[0].label, "opened here");
        }
    }

    #[test]
    fn malformed_boundaries_have_precise_spans() {
        for (source, message, start, end) in [
            ("[)", "mismatched closing delimiter", 1, 2),
            ("]", "mismatched closing delimiter", 0, 1),
            ("(x", "unclosed delimiter", 2, 2),
            ("\"λ", "unterminated string", 0, 3),
            ("\"\"\"\nx", "unterminated multiline string", 0, 5),
            ("#\\", "empty character literal", 0, 2),
        ] {
            let error = read(7, source).unwrap_err();
            assert!(error.message.contains(message), "{error:?}");
            assert_eq!(error.span, Span::new(7, start, end));
        }
    }
}
