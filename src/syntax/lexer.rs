use crate::{
    core::ir::Literal,
    diag::{Diagnostic, Result},
    span::{FileId, Span},
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delimiter {
    Paren,
    Bracket,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Sexp {
    pub kind: SexpKind,
    pub span: Span,
}
#[derive(Clone, Debug, PartialEq)]
pub enum SexpKind {
    Atom(String),
    Lit(Literal),
    List(Delimiter, Vec<Sexp>),
}
impl Sexp {
    pub fn atom(&self) -> Option<&str> {
        if let SexpKind::Atom(s) = &self.kind {
            Some(s)
        } else {
            None
        }
    }
}
pub fn read(file: FileId, source: &str) -> Result<Vec<Sexp>> {
    Reader {
        file,
        s: source,
        i: 0,
    }
    .forms(None)
}
struct Reader<'a> {
    file: FileId,
    s: &'a str,
    i: usize,
}
impl Reader<'_> {
    fn err(&self, start: usize, msg: impl Into<String>) -> Diagnostic {
        Diagnostic::new(Span::new(self.file, start, self.i), msg)
    }
    fn peek(&self) -> Option<char> {
        self.s[self.i..].chars().next()
    }
    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.i += c.len_utf8();
        Some(c)
    }
    fn ws(&mut self) {
        loop {
            while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
                self.bump();
            }
            if self.peek() == Some(';') {
                while self.peek().is_some() && self.bump() != Some('\n') {}
            } else {
                break;
            }
        }
    }
    fn unicode(&mut self, start: usize) -> Result<char> {
        if self.bump() != Some('{') {
            return Err(self.err(start, "expected { in Unicode escape"));
        }
        let begin = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_hexdigit()) {
            self.bump();
        }
        let hex = &self.s[begin..self.i];
        if self.bump() != Some('}') || hex.is_empty() {
            return Err(self.err(start, "invalid Unicode escape"));
        }
        u32::from_str_radix(hex, 16)
            .ok()
            .and_then(char::from_u32)
            .ok_or_else(|| self.err(start, "invalid Unicode scalar"))
    }
    fn multiline_string(&mut self, start: usize) -> Result<String> {
        let open_span = Span::new(self.file, start, start + 3);
        self.i = start + 3;
        while matches!(self.peek(), Some(' ' | '\t')) {
            self.bump();
        }
        if self.s[self.i..].starts_with("\r\n") {
            self.i += 2;
        } else if self.peek() == Some('\n') {
            self.i += 1;
        } else {
            return Err(Diagnostic::new(
                open_span,
                "multiline string opening delimiter must be followed by a newline",
            )
            .with_title("SYNTAX ERROR"));
        }
        let mut lines = Vec::new();
        let (indent, close_span) = loop {
            let line_start = self.i;
            while matches!(self.peek(), Some(' ' | '\t')) {
                self.bump();
            }
            if self.s[self.i..].starts_with("\"\"\"") {
                let quote_start = self.i;
                self.i += 3;
                break (
                    &self.s[line_start..quote_start],
                    Span::new(self.file, quote_start, self.i),
                );
            }
            while self.peek().is_some_and(|c| c != '\n') {
                if self.s[self.i..].starts_with("\"\"\"") {
                    return Err(Diagnostic::new(
                        Span::new(self.file, self.i, self.i + 3),
                        "closing \"\"\" must appear on its own line",
                    )
                    .with_title("SYNTAX ERROR")
                    .with_hint("Put closing \"\"\" on a new line, or escape quotes with \\\"."));
                }
                if self.bump() == Some('\\') && self.peek().is_some_and(|c| c != '\r' && c != '\n')
                {
                    self.bump();
                }
            }
            if self.peek().is_none() {
                return Err(self
                    .err(start, "unterminated multiline string")
                    .with_title("SYNTAX ERROR")
                    .with_note(open_span, "opened here"));
            }
            let line_end = if self.s.as_bytes().get(self.i.wrapping_sub(1)) == Some(&b'\r') {
                self.i - 1
            } else {
                self.i
            };
            lines.push((line_start, line_end));
            self.i += 1;
        };
        let mut text = String::new();
        for (index, (line_start, line_end)) in lines.into_iter().enumerate() {
            let raw = &self.s[line_start..line_end];
            let content_start = if raw.starts_with(indent) {
                line_start + indent.len()
            } else if raw.bytes().all(|b| matches!(b, b' ' | b'\t')) {
                line_end
            } else {
                return Err(Diagnostic::new(
                    Span::new(self.file, line_start, line_end),
                    "multiline string line has insufficient indentation",
                )
                .with_title("SYNTAX ERROR")
                .with_note(close_span, "closing delimiter sets indentation here")
                .with_hint("Indent this line to at least match the closing \"\"\"."));
            };
            if index > 0 {
                text.push('\n');
            }
            // Bound escape decoding to this line, retaining original source offsets.
            let mut line = Reader {
                file: self.file,
                s: &self.s[..line_end],
                i: content_start,
            };
            while let Some(c) = line.bump() {
                if c != '\\' {
                    text.push(c);
                    continue;
                }
                let escape_start = line.i - 1;
                let decoded = match line.bump() {
                    Some('n') => '\n',
                    Some('r') => '\r',
                    Some('t') => '\t',
                    Some('0') => '\0',
                    Some('"') => '"',
                    Some('\\') => '\\',
                    Some('u') => line
                        .unicode(escape_start)
                        .map_err(|error| error.with_title("SYNTAX ERROR"))?,
                    _ => {
                        return Err(line
                            .err(escape_start, "invalid string escape")
                            .with_title("SYNTAX ERROR"))
                    }
                };
                text.push(decoded);
            }
        }
        Ok(text)
    }
    fn forms(&mut self, close: Option<(char, Span)>) -> Result<Vec<Sexp>> {
        let mut out = Vec::new();
        loop {
            self.ws();
            let start = self.i;
            let Some(c) = self.bump() else {
                return if let Some((_, opening)) = close {
                    Err(self
                        .err(start, "unclosed delimiter")
                        .with_title("SYNTAX ERROR")
                        .with_note(opening, "opened here"))
                } else {
                    Ok(out)
                };
            };
            if close.is_some_and(|(expected, _)| c == expected) {
                return Ok(out);
            }
            let kind = match c {
                '(' | '[' => SexpKind::List(
                    if c == '(' {
                        Delimiter::Paren
                    } else {
                        Delimiter::Bracket
                    },
                    self.forms(Some((
                        if c == '(' { ')' } else { ']' },
                        Span::new(self.file, start, self.i),
                    )))?,
                ),
                ')' | ']' => {
                    let diag = self
                        .err(start, "mismatched closing delimiter")
                        .with_title("SYNTAX ERROR");
                    return Err(match close {
                        Some((_, opening)) => diag.with_note(opening, "opened here"),
                        None => diag,
                    });
                }
                '"' if self.s[start..].starts_with("\"\"\"") => {
                    SexpKind::Lit(Literal::String(self.multiline_string(start)?))
                }
                '"' => {
                    let mut text = String::new();
                    loop {
                        match self.bump() {
                            None => return Err(self.err(start, "unterminated string")),
                            Some('"') => break,
                            Some('\\') => text.push(match self.bump() {
                                Some('n') => '\n',
                                Some('r') => '\r',
                                Some('t') => '\t',
                                Some('0') => '\0',
                                Some('"') => '"',
                                Some('\\') => '\\',
                                Some('u') => self.unicode(start)?,
                                _ => return Err(self.err(start, "invalid string escape")),
                            }),
                            Some(c) => text.push(c),
                        }
                    }
                    SexpKind::Lit(Literal::String(text))
                }
                '#' => {
                    if self.bump() != Some('\\') {
                        return Err(self.err(start, "expected character literal"));
                    }
                    let begin = self.i;
                    let first = self
                        .bump()
                        .ok_or_else(|| self.err(start, "empty character literal"))?;
                    let c = if first == 'u' && self.peek() == Some('{') {
                        self.unicode(start)?
                    } else {
                        while self
                            .peek()
                            .is_some_and(|c| !c.is_whitespace() && !"()[];".contains(c))
                        {
                            self.bump();
                        }
                        let name = &self.s[begin..self.i];
                        match name {
                            "space" => ' ',
                            "newline" => '\n',
                            "tab" => '\t',
                            "return" => '\r',
                            _ if name.chars().count() == 1 => first,
                            _ => return Err(self.err(start, "invalid character literal")),
                        }
                    };
                    SexpKind::Lit(Literal::Char(c))
                }
                ',' | '{' | '}' => return Err(self.err(start, "reserved punctuation")),
                _ => {
                    while self
                        .peek()
                        .is_some_and(|c| !c.is_whitespace() && !"()[];\"".contains(c))
                    {
                        self.bump();
                    }
                    let a = &self.s[start..self.i];
                    if a == "true" || a == "false" {
                        SexpKind::Lit(Literal::Bool(a == "true"))
                    } else if c.is_ascii_digit()
                        || (c == '-' && a.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
                    {
                        let digits = a.strip_prefix('-').unwrap_or(a);
                        if digits.starts_with('_')
                            || digits.ends_with('_')
                            || digits.contains("__")
                            || !digits.chars().all(|c| c.is_ascii_digit() || c == '_')
                        {
                            return Err(self.err(start, "invalid integer literal"));
                        }
                        SexpKind::Lit(Literal::Int(
                            a.replace('_', "")
                                .parse()
                                .map_err(|_| self.err(start, "integer does not fit i64"))?,
                        ))
                    } else {
                        if !valid_qualified(a) && !["_", ":", "->"].contains(&a) {
                            return Err(self.err(start, "invalid identifier"));
                        }
                        SexpKind::Atom(a.into())
                    }
                }
            };
            out.push(Sexp {
                kind,
                span: Span::new(self.file, start, self.i),
            });
        }
    }
}
pub fn upper(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_uppercase)
        && s.chars()
            .skip(1)
            .all(|c| c.is_ascii_alphanumeric() || "-_?!".contains(c))
}
pub fn lower(s: &str) -> bool {
    s.chars()
        .next()
        .is_some_and(|c| c.is_ascii_lowercase() || "+-*/<>=~$&|^%".contains(c))
        && s.chars()
            .skip(1)
            .all(|c| c.is_ascii_alphanumeric() || "-_?!'/<>=+*~$&|^%".contains(c))
}
fn valid_qualified(s: &str) -> bool {
    let mut parts = s.rsplit('.');
    let last = parts.next().unwrap_or("");
    (upper(last) || lower(last)) && parts.all(lower)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn node(kind: SexpKind, start: usize, end: usize) -> Sexp {
        Sexp {
            kind,
            span: Span::new(9, start, end),
        }
    }
    #[test]
    fn spans_delimiters_literals() {
        let source = "[(- -17) #\\λ #\\space #\\u{1f600} \"a\\n\\u{3bb}\"]";
        assert_eq!(
            read(9, source).unwrap(),
            vec![node(
                SexpKind::List(
                    Delimiter::Bracket,
                    vec![
                        node(
                            SexpKind::List(
                                Delimiter::Paren,
                                vec![
                                    node(SexpKind::Atom("-".into()), 2, 3),
                                    node(SexpKind::Lit(Literal::Int(-17)), 4, 7)
                                ]
                            ),
                            1,
                            8
                        ),
                        node(SexpKind::Lit(Literal::Char('λ')), 9, 13),
                        node(SexpKind::Lit(Literal::Char(' ')), 14, 21),
                        node(SexpKind::Lit(Literal::Char('😀')), 22, 32),
                        node(SexpKind::Lit(Literal::String("a\nλ".into())), 33, 45),
                    ]
                ),
                0,
                46
            )]
        );
    }
    #[test]
    fn operator_continuations_and_qualified_names() {
        let source = "~~ $$ && || ^^ %% a~$&|^% math./ x.y.Some";
        let expected = [
            ("~~", 0, 2),
            ("$$", 3, 5),
            ("&&", 6, 8),
            ("||", 9, 11),
            ("^^", 12, 14),
            ("%%", 15, 17),
            ("a~$&|^%", 18, 25),
            ("math./", 26, 32),
            ("x.y.Some", 33, 41),
        ];
        assert_eq!(
            read(9, source).unwrap(),
            expected
                .into_iter()
                .map(|(s, a, b)| node(SexpKind::Atom(s.into()), a, b))
                .collect::<Vec<_>>()
        );
    }
    #[test]
    fn bad_tokens_have_spans() {
        for (source, message, start, end) in [
            ("[)", "mismatched closing delimiter", 1, 2),
            ("9223372036854775808", "integer does not fit i64", 0, 19),
            ("1__2", "invalid integer literal", 0, 4),
            (",", "reserved punctuation", 0, 1),
            ("#\\u{d800}", "invalid Unicode scalar", 0, 9),
            ("\"\\q\"", "invalid string escape", 0, 3),
            ("a..x", "invalid identifier", 0, 4),
        ] {
            let error = read(9, source).unwrap_err();
            assert_eq!(error.message, message, "{source}");
            assert_eq!(error.span, Span::new(9, start, end), "{source}");
        }
    }
    #[test]
    fn multiline_values_and_spans() {
        for (source, expected) in [
            ("\"\"\"\n\"\"\"", ""),
            ("\"\"\" \t\n  hello\n  \"\"\"", "hello"),
            ("\"\"\"\n  hello\n  world\n  \"\"\"", "hello\nworld"),
            ("\"\"\"\nhello\n\n\"\"\"", "hello\n"),
            ("\"\"\"\n\t\n   \n  x\n  \"\"\"", "\n \nx"),
            ("\"\"\"\r\n  λ\r\n  😀\r\n  \"\"\"", "λ\n😀"),
            ("\"\"\"\n\" and \"\"\n\"\"\"", "\" and \"\""),
            ("\"\"\"\n\\\"\\\"\\\" \"\"\\\"\n\"\"\"", "\"\"\" \"\"\""),
            ("\"\"\"\n  \\t\\r\\0\\u{3bb}\\\\\n  \"\"\"", "\t\r\0λ\\"),
            ("\"\"", ""),
            ("\"raw\nnewline\"", "raw\nnewline"),
        ] {
            assert_eq!(
                read(9, source).unwrap(),
                vec![node(
                    SexpKind::Lit(Literal::String(expected.into())),
                    0,
                    source.len()
                )],
                "{source:?}"
            );
        }
        for (open, close, delimiter) in
            [('(', ')', Delimiter::Paren), ('[', ']', Delimiter::Bracket)]
        {
            let source = format!("{open}\"\"\"\nx\n\"\"\"{close}; outer");
            assert_eq!(
                read(9, &source).unwrap(),
                vec![node(
                    SexpKind::List(
                        delimiter,
                        vec![node(SexpKind::Lit(Literal::String("x".into())), 1, 10)]
                    ),
                    0,
                    11
                )]
            );
        }
    }

    #[test]
    fn multiline_errors_have_exact_spans() {
        for (source, message, start, end) in [
            (
                "\"\"\"hello\"\"\"",
                "multiline string opening delimiter must be followed by a newline",
                0,
                3,
            ),
            (
                "\"\"\" \t",
                "multiline string opening delimiter must be followed by a newline",
                0,
                3,
            ),
            (
                "\"\"\"\r",
                "multiline string opening delimiter must be followed by a newline",
                0,
                3,
            ),
            ("\"\"\"\nx", "unterminated multiline string", 0, 5),
            ("\"\"\"\nx\n", "unterminated multiline string", 0, 6),
            (
                "\"\"\"\nx\"\"\"\n\"\"\"",
                "closing \"\"\" must appear on its own line",
                5,
                8,
            ),
            (
                "\"\"\"\n\\\\\"\"\"\n\"\"\"",
                "closing \"\"\" must appear on its own line",
                6,
                9,
            ),
            (
                "\"\"\"\nx\n  \"\"\"",
                "multiline string line has insufficient indentation",
                4,
                5,
            ),
            (
                "\"\"\"\n x\n\t\"\"\"",
                "multiline string line has insufficient indentation",
                4,
                6,
            ),
            ("\"\"\"\n  \\q\n  \"\"\"", "invalid string escape", 6, 8),
            ("\"\"\"\n  \\\n  \"\"\"", "invalid string escape", 6, 7),
            ("\"\"\"\n\\u\n\"\"\"", "expected { in Unicode escape", 4, 6),
            ("\"\"\"\n\\ux\n\"\"\"", "expected { in Unicode escape", 4, 7),
            ("\"\"\"\n\\u{}\n\"\"\"", "invalid Unicode escape", 4, 8),
            ("\"\"\"\n\\u{12\n\"\"\"", "invalid Unicode escape", 4, 9),
            ("\"\"\"\n\\u{λ}\n\"\"\"", "invalid Unicode escape", 4, 9),
            ("\"\"\"\n\\u{d800}\n\"\"\"", "invalid Unicode scalar", 4, 12),
            (
                "\"\"\"\n\\u{110000}\n\"\"\"",
                "invalid Unicode scalar",
                4,
                14,
            ),
        ] {
            let error = read(9, source).unwrap_err();
            assert_eq!(error.message, message, "{source:?}");
            assert_eq!(error.span, Span::new(9, start, end), "{source:?}");
            assert_eq!(error.title.as_deref(), Some("SYNTAX ERROR"));
        }
    }
    #[test]
    fn min_int() {
        assert_eq!(
            read(9, "-9223372036854775808").unwrap(),
            vec![node(SexpKind::Lit(Literal::Int(i64::MIN)), 0, 20)]
        );
    }
}
