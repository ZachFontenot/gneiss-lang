use crate::span::Span;
#[derive(Clone, Debug, thiserror::Error)]
#[error("{message} (file {span_file}:{span_start}..{span_end})", span_file=.span.file_id, span_start=.span.start, span_end=.span.end)]
pub struct Diagnostic {
    pub span: Span,
    pub message: String,
}
impl Diagnostic {
    pub fn new(span: Span, message: impl Into<String>) -> Self {
        Self {
            span,
            message: message.into(),
        }
    }
}
pub type Result<T> = std::result::Result<T, Diagnostic>;
