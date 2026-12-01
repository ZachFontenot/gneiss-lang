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
    fn min_int() {
        assert_eq!(
            read(9, "-9223372036854775808").unwrap(),
            vec![node(SexpKind::Lit(Literal::Int(i64::MIN)), 0, 20)]
        );
    }
}
