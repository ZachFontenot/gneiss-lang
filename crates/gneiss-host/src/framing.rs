use super::CHUNK;
use std::{borrow::Cow, collections::VecDeque};

#[derive(Debug, PartialEq)]
pub enum ReadStep {
    Refill(usize),
    Done(Result<Vec<u8>, String>),
}

// KMP: `matched` is the longest delimiter prefix ending at `cursor`.
// The cursor is relative to the unread front, which stays fixed until commit.
#[derive(Clone, Debug)]
struct UntilScan {
    delimiter: Vec<u8>,
    fallback: Vec<usize>,
    limit: usize,
    cursor: usize,
    matched: usize,
}

impl UntilScan {
    fn new(delimiter: &[u8], limit: usize) -> Self {
        let mut fallback = vec![0; delimiter.len()];
        for i in 1..delimiter.len() {
            let mut k = fallback[i - 1];
            while k > 0 && delimiter[k] != delimiter[i] {
                k = fallback[k - 1];
            }
            fallback[i] = k + usize::from(delimiter[k] == delimiter[i]);
        }
        Self {
            delimiter: delimiter.to_vec(),
            fallback,
            limit,
            cursor: 0,
            matched: 0,
        }
    }

    fn scan(&mut self, bytes: &VecDeque<u8>) -> bool {
        while self.cursor < bytes.len().min(self.limit) {
            let b = bytes[self.cursor];
            self.cursor += 1;
            while self.matched > 0 && self.delimiter[self.matched] != b {
                self.matched = self.fallback[self.matched - 1];
            }
            self.matched += usize::from(self.delimiter[self.matched] == b);
            if self.matched == self.delimiter.len() {
                return true;
            }
        }
        false
    }
}

#[derive(Clone, Debug)]
enum Active {
    Raw,
    Until(UntilScan),
}

/// One logical read owns the source across any number of host waits.
#[derive(Clone, Debug, Default)]
pub struct ReadBuffer {
    bytes: VecDeque<u8>,
    active: Option<Active>,
}

impl ReadBuffer {
    /// Callers validate the endpoint, positive limit and nonempty delimiter first.
    pub fn begin(&mut self, limit: i64, delimiter: Option<&[u8]>) -> ReadStep {
        assert!(limit > 0 && delimiter.is_none_or(|d| !d.is_empty()));
        if self.active.is_some() {
            return ReadStep::Done(Err("source busy".into()));
        }
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        if let Some(delimiter) = delimiter {
            self.active = Some(Active::Until(UntilScan::new(delimiter, limit)));
            self.advance(false)
        } else if self.bytes.is_empty() {
            self.active = Some(Active::Raw);
            ReadStep::Refill(limit.min(CHUNK))
        } else {
            self.take(limit.min(self.bytes.len()))
        }
    }

    /// Finite sources never park. Preserve raw mock reads' full requested
    /// range while feeding framed reads in the same chunks as a socket.
    pub fn finite<'a>(
        &mut self,
        data: &'a [u8],
        offset: &mut usize,
        limit: i64,
        delimiter: Option<&[u8]>,
    ) -> Result<Cow<'a, [u8]>, String> {
        let mut step = self.begin(limit, delimiter);
        loop {
            match step {
                ReadStep::Done(result) => return result.map(Cow::Owned),
                ReadStep::Refill(n) => {
                    let start = *offset;
                    let raw = matches!(self.active, Some(Active::Raw));
                    let count = if raw {
                        usize::try_from(limit).unwrap_or(usize::MAX)
                    } else {
                        n
                    };
                    *offset = start.saturating_add(count).min(data.len());
                    let chunk = &data[start..*offset];
                    if raw {
                        self.active = None;
                        return Ok(Cow::Borrowed(chunk));
                    }
                    self.bytes.extend(chunk);
                    step = self.advance(chunk.is_empty());
                }
            }
        }
    }

    pub fn refill(&mut self, bytes: Vec<u8>) -> ReadStep {
        match self.active {
            None => ReadStep::Done(Err("flow closed".into())),
            Some(Active::Raw) => {
                self.active = None;
                ReadStep::Done(Ok(bytes))
            }
            Some(Active::Until(_)) => {
                let eof = bytes.is_empty();
                self.bytes.extend(bytes);
                self.advance(eof)
            }
        }
    }

    fn advance(&mut self, eof: bool) -> ReadStep {
        let Some(Active::Until(scan)) = &mut self.active else {
            unreachable!()
        };
        let found = scan.scan(&self.bytes);
        let n = scan.cursor;
        if !found && n == scan.limit {
            self.bytes.drain(..n);
            self.release_excess();
            self.active = None;
            ReadStep::Done(Err("input too large".into()))
        } else if found || eof {
            self.take(n)
        } else {
            ReadStep::Refill(CHUNK)
        }
    }

    fn take(&mut self, n: usize) -> ReadStep {
        self.active = None;
        let bytes = self.bytes.drain(..n).collect();
        self.release_excess();
        ReadStep::Done(Ok(bytes))
    }

    fn release_excess(&mut self) {
        if self.bytes.capacity() > CHUNK * 2 && self.bytes.len() < self.bytes.capacity() / 4 {
            self.bytes.shrink_to(CHUNK);
        }
    }

    /// Drop the wait and scan cursor, preserving already committed refills.
    pub fn cancel(&mut self) {
        self.active = None;
    }

    pub fn drain(&mut self) -> Vec<u8> {
        self.bytes.drain(..).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{ReadBuffer, ReadStep::*, CHUNK};

    #[test]
    fn every_split_and_overlapping_prefixes() {
        for delim in [b"\n".as_slice(), b"\r\n", b"\r\n\r\n", b"aab", b"\0\xff"] {
            let frame = [b"aaaa", delim].concat();
            for split in 1..=frame.len() {
                let mut buf = ReadBuffer::default();
                assert_eq!(buf.begin(frame.len() as i64, Some(delim)), Refill(CHUNK));
                let mut step = buf.refill(frame[..split].to_vec());
                if split < frame.len() {
                    assert_eq!(step, Refill(CHUNK));
                    step = buf.refill(frame[split..].to_vec());
                }
                assert_eq!(step, Done(Ok(frame.clone())));
            }
        }
    }

    #[test]
    fn commit_one_prefix_at_a_time_without_eof_probe() {
        let mut buf = ReadBuffer::default();
        assert_eq!(buf.begin(2, Some(b"!")), Refill(CHUNK));
        assert_eq!(
            buf.refill(b"a!b!cd\r\nxyz".to_vec()),
            Done(Ok(b"a!".to_vec()))
        );
        assert_eq!(buf.begin(2, Some(b"!")), Done(Ok(b"b!".to_vec())));
        assert_eq!(
            buf.begin(3, Some(b"\r\n")),
            Done(Err("input too large".into()))
        );
        assert_eq!(buf.begin(1, None), Done(Ok(b"\n".to_vec())));
        assert_eq!(buf.begin(i64::MAX, None), Done(Ok(b"xyz".to_vec())));
        assert_eq!(buf.begin(3, Some(b"!")), Refill(CHUNK));
        assert_eq!(
            buf.refill(b"abc".to_vec()),
            Done(Err("input too large".into()))
        );
    }

    #[test]
    fn cancellation_preserves_refills_and_raw_reads_are_lazy() {
        let mut buf = ReadBuffer::default();
        assert_eq!(buf.begin(i64::MAX, None), Refill(CHUNK));
        assert_eq!(buf.refill(vec![1]), Done(Ok(vec![1])));
        assert_eq!(buf.bytes.capacity(), 0);
        assert_eq!(buf.begin(i64::MAX, Some(b"aab")), Refill(CHUNK));
        assert_eq!(buf.refill(b"aa".to_vec()), Refill(CHUNK));
        assert_eq!(buf.begin(1, None), Done(Err("source busy".into())));
        buf.cancel();
        assert_eq!(buf.begin(3, Some(b"!")), Refill(CHUNK));
        assert_eq!(buf.refill(vec![]), Done(Ok(b"aa".to_vec())));
        assert_eq!(buf.begin(1, Some(b"!")), Refill(CHUNK));
        assert_eq!(buf.refill(vec![]), Done(Ok(vec![])));
    }
}
