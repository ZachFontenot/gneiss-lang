/// Byte offsets into a source file; generated nodes retain their originating span.
pub type FileId = u32;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span {
    pub file_id: FileId,
    pub start: u32,
    pub end: u32,
}
impl Span {
    pub fn new(file_id: FileId, start: usize, end: usize) -> Self {
        Self {
            file_id,
            start: start as u32,
            end: end as u32,
        }
    }
}
