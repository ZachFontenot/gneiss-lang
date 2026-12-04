use crate::{
    resolve::SourceFile,
    span::{FileId, Span},
};
use std::{fmt::Write, ops::Deref};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecondarySpan {
    pub span: Span,
    pub label: String,
}

// Keep Result<T, Diagnostic> small throughout the compiler.
#[derive(Clone, Debug, Default)]
pub struct DiagnosticDetails {
    pub title: Option<String>,
    pub label: Option<String>,
    pub notes: Vec<SecondarySpan>,
    pub hint: Option<String>,
    /// Request-local source, e.g. one of several expressions in a live migration.
    pub(crate) inline_source: Option<(FileId, String)>,
}

#[derive(Clone, Debug, thiserror::Error)]
#[error("{message} (file {span_file}:{span_start}..{span_end})", span_file=.span.file_id, span_start=.span.start, span_end=.span.end)]
pub struct Diagnostic {
    pub span: Span,
    pub message: String,
    details: Box<DiagnosticDetails>,
}

impl Deref for Diagnostic {
    type Target = DiagnosticDetails;
    fn deref(&self) -> &Self::Target {
        &self.details
    }
}

impl Diagnostic {
    pub fn new(span: Span, message: impl Into<String>) -> Self {
        Self {
            span,
            message: message.into(),
            details: Box::default(),
        }
    }
    pub(crate) fn with_inline_source(mut self, file: FileId, text: &str) -> Self {
        self.details.inline_source = Some((file, text.to_owned()));
        self
    }
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.details.title = Some(title.into());
        self
    }
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.details.label = Some(label.into());
        self
    }
    pub fn with_note(mut self, span: Span, label: impl Into<String>) -> Self {
        self.details.notes.push(SecondarySpan {
            span,
            label: label.into(),
        });
        self
    }
    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.details.hint = Some(hint.into());
        self
    }
}
pub type Result<T> = std::result::Result<T, Diagnostic>;

struct Excerpt<'a> {
    location: String,
    line: usize,
    text: &'a str,
    indent: String,
    width: usize,
}

impl<'a> Excerpt<'a> {
    fn at(span: Span, sources: &'a [SourceFile]) -> Option<Self> {
        let source = sources.get(span.file_id as usize)?;
        let before = source.text.get(..span.start as usize)?;
        let after = &source.text[before.len()..];
        let line = before.bytes().filter(|&b| b == b'\n').count() + 1;
        let prefix = before.rsplit('\n').next()?;
        let start = before.len() - prefix.len();
        let text = source.text[start..]
            .split('\n')
            .next()?
            .trim_end_matches('\r');
        let width = after
            .get(..(span.end.saturating_sub(span.start) as usize))?
            .split(['\n', '\r'])
            .next()?
            .chars()
            .count()
            .max(1);
        let col = prefix.chars().count() + 1;
        Some(Self {
            location: format!("{}:{line}:{col}", source.path.display()),
            text,
            line,
            width,
            indent: prefix
                .chars()
                .map(|c| if c == '\t' { c } else { ' ' })
                .collect(),
        })
    }
    fn render(&self, label: Option<&str>) -> String {
        let Self {
            line,
            text,
            indent,
            width,
            ..
        } = self;
        let mut out = format!(
            "  {line} | {text}\n  {blank:len$} | {indent}{carets}",
            blank = "",
            len = line.to_string().len(),
            carets = "^".repeat(*width)
        );
        if let Some(label) = label {
            out.push(' ');
            out.push_str(label);
        }
        out
    }
}

fn offsets(span: Span) -> String {
    format!("file {}:{}..{}", span.file_id, span.start, span.end)
}

pub fn render_diagnostic(diag: &Diagnostic, sources: &[SourceFile]) -> String {
    let primary = Excerpt::at(diag.span, sources);
    let location = primary
        .as_ref()
        .map(|e| e.location.clone())
        .unwrap_or_else(|| offsets(diag.span));
    let title = diag.title.as_deref().unwrap_or("ERROR");
    let rule = "-".repeat(
        80usize
            .saturating_sub(5 + title.len() + location.len())
            .max(4),
    );
    let mut out = format!("-- {title} {rule} {location}");
    if let Some(excerpt) = primary {
        write!(out, "\n\n{}", excerpt.render(diag.label.as_deref())).unwrap();
    }
    write!(out, "\n\n{}", diag.message).unwrap();
    for note in &diag.notes {
        if let Some(excerpt) = Excerpt::at(note.span, sources) {
            if note.span.file_id != diag.span.file_id {
                write!(out, "\n\n{}", excerpt.location).unwrap();
            }
            write!(out, "\n\n{}", excerpt.render(Some(&note.label))).unwrap();
        } else {
            write!(out, "\n\n{} — {}", offsets(note.span), note.label).unwrap();
        }
    }
    if let Some(hint) = &diag.hint {
        write!(out, "\n\nHint: {hint}").unwrap();
    }
    out
}
