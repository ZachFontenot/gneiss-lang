//! Flow endpoints and filesystem/network authority tokens.
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;

use super::host_io::HostIo;
use gneiss_host::{Fs, Net, ReadBuffer, ReadStep, Stream};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SinkId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FsId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NetId(pub u32);
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlowTrap {
    IdExhausted,
    NonPositiveReadLimit,
    ExpectedMockSink,
    InvalidSource,
    InvalidSink,
}
impl std::fmt::Display for FlowTrap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::IdExhausted => "flow IDs exhausted",
            Self::NonPositiveReadLimit => "nonpositive read limit",
            Self::ExpectedMockSink => "expected mock sink",
            Self::InvalidSource => "invalid source handle",
            Self::InvalidSink => "invalid sink handle",
        })
    }
}
impl std::error::Error for FlowTrap {}

#[derive(Clone, Debug)]
enum SourceKind {
    Finite { bytes: Vec<u8>, position: usize },
    Stdin,
}
#[derive(Clone, Debug)]
struct Source {
    kind: SourceKind,
    closed: bool,
}
#[derive(Clone, Debug)]
enum SinkKind {
    Mock(Vec<u8>),
    Stdout,
}
#[derive(Clone, Debug)]
struct Sink {
    kind: SinkKind,
    closed: bool,
}
#[derive(Clone, Debug, Default)]
pub struct FlowTable {
    next_id: u32,
    sources: BTreeMap<SourceId, Source>,
    // Open source halves only, including TCP. The byte storage starts empty.
    pub(super) reads: BTreeMap<SourceId, ReadBuffer>,
    sinks: BTreeMap<SinkId, Sink>,
    filesystems: BTreeMap<FsId, Option<Fs>>,
    networks: BTreeMap<NetId, Option<Net>>,
    // Keep closed TCP identities until GC, without retaining the socket.
    streams: BTreeMap<u32, Option<Stream>>,
}
impl FlowTable {
    pub(super) fn count(&self) -> usize {
        self.sources.len()
            + self.sinks.len()
            + self.filesystems.len()
            + self.networks.len()
            + self.streams.len()
    }
    // All kinds share one monotone ID space.
    pub(super) fn sweep_unreachable(&mut self, live: &BTreeSet<u32>) {
        self.sources.retain(|id, _| live.contains(&id.0));
        self.reads.retain(|id, _| live.contains(&id.0));
        self.sinks.retain(|id, _| live.contains(&id.0));
        self.filesystems.retain(|id, _| live.contains(&id.0));
        self.networks.retain(|id, _| live.contains(&id.0));
        self.streams.retain(|id, _| live.contains(id));
    }
    fn allocate_id(&mut self) -> Result<u32, FlowTrap> {
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or(FlowTrap::IdExhausted)?;
        Ok(id)
    }
    fn add_source(&mut self, kind: SourceKind) -> Result<SourceId, FlowTrap> {
        let id = SourceId(self.allocate_id()?);
        self.reads.insert(id, ReadBuffer::default());
        self.sources.insert(
            id,
            Source {
                kind,
                closed: false,
            },
        );
        Ok(id)
    }
    fn add_sink(&mut self, kind: SinkKind) -> Result<SinkId, FlowTrap> {
        let id = SinkId(self.allocate_id()?);
        self.sinks.insert(
            id,
            Sink {
                kind,
                closed: false,
            },
        );
        Ok(id)
    }
    pub fn create_mock_source(&mut self, bytes: Vec<u8>) -> Result<SourceId, FlowTrap> {
        self.add_source(SourceKind::Finite { bytes, position: 0 })
    }
    pub fn create_mock_sink(&mut self) -> Result<SinkId, FlowTrap> {
        self.add_sink(SinkKind::Mock(Vec::new()))
    }
    pub fn create_live_stdin(&mut self, sandbox: bool) -> Result<SourceId, FlowTrap> {
        if sandbox {
            self.create_mock_source(Vec::new())
        } else {
            self.add_source(SourceKind::Stdin)
        }
    }
    pub fn create_live_stdout(&mut self, _sandbox: bool) -> Result<SinkId, FlowTrap> {
        self.add_sink(SinkKind::Stdout)
    }
    pub fn create_fs(&mut self, sandbox: bool) -> Result<FsId, FlowTrap> {
        self.add_fs((!sandbox).then(Fs::cwd))
    }
    pub(super) fn add_fs(&mut self, fs: Option<Fs>) -> Result<FsId, FlowTrap> {
        let id = FsId(self.allocate_id()?);
        self.filesystems.insert(id, fs);
        Ok(id)
    }
    pub fn create_net(&mut self, sandbox: bool) -> Result<NetId, FlowTrap> {
        self.add_net((!sandbox).then(Net::live))
    }
    pub(super) fn add_net(&mut self, net: Option<Net>) -> Result<NetId, FlowTrap> {
        let id = NetId(self.allocate_id()?);
        self.networks.insert(id, net);
        Ok(id)
    }
    pub(super) fn add_stream(&mut self, stream: Stream) -> Result<(SourceId, SinkId), FlowTrap> {
        let source = self.allocate_id()?;
        let sink = self.allocate_id()?;
        self.streams.insert(source, Some(stream.clone()));
        self.reads.insert(SourceId(source), ReadBuffer::default());
        self.streams.insert(sink, Some(stream));
        Ok((SourceId(source), SinkId(sink)))
    }
    pub(super) fn stream(&self, id: u32) -> Option<&Option<Stream>> {
        self.streams.get(&id)
    }
    pub(super) fn fs(&self, id: FsId) -> Option<&Fs> {
        self.filesystems.get(&id)?.as_ref()
    }
    pub(super) fn net(&self, id: NetId) -> Option<&Net> {
        self.networks.get(&id)?.as_ref()
    }
    pub fn is_fs_denied(&self, id: FsId) -> bool {
        self.fs(id).is_none()
    }
    pub fn is_net_denied(&self, id: NetId) -> bool {
        self.net(id).is_none()
    }
    pub(super) fn begin_read(
        &mut self,
        id: SourceId,
        limit: i64,
        delimiter: Option<&[u8]>,
    ) -> ReadStep {
        let Some(buffer) = self.reads.get_mut(&id) else {
            return ReadStep::Done(Err("flow closed".into()));
        };
        match self.sources.get_mut(&id).map(|source| &mut source.kind) {
            Some(SourceKind::Finite { bytes, position }) => ReadStep::Done(
                buffer
                    .finite(bytes, position, limit, delimiter)
                    .map(std::borrow::Cow::into_owned),
            ),
            _ => buffer.begin(limit, delimiter),
        }
    }
    pub(super) fn drain_mock(&mut self, id: SourceId) -> Result<Vec<u8>, FlowTrap> {
        let source = self.sources.get_mut(&id).ok_or(FlowTrap::InvalidSource)?;
        let SourceKind::Finite { bytes, position } = &mut source.kind else {
            return Err(FlowTrap::InvalidSource);
        };
        let Some(buffer) = self.reads.get_mut(&id) else {
            return Ok(Vec::new());
        };
        let mut data = buffer.drain();
        data.extend_from_slice(&bytes[*position..]);
        *position = bytes.len();
        Ok(data)
    }
    pub fn read(
        &mut self,
        id: SourceId,
        limit: i64,
        host_io: &dyn HostIo,
    ) -> Result<Result<Vec<u8>, String>, FlowTrap> {
        if limit <= 0 {
            return Err(FlowTrap::NonPositiveReadLimit);
        }
        let source = self.sources.get_mut(&id).ok_or(FlowTrap::InvalidSource)?;
        if source.closed {
            return Ok(Err("flow closed".into()));
        }
        match &mut source.kind {
            SourceKind::Finite { bytes, position } => Ok(self
                .reads
                .get_mut(&id)
                .unwrap()
                .finite(bytes, position, limit, None)
                .map(std::borrow::Cow::into_owned)),
            SourceKind::Stdin => {
                if !host_io.allow_live_stdin() {
                    return Ok(Err(
                        "stdin flow is unavailable in non-interactive live eval".into(),
                    ));
                }
                // A bounded buffer avoids allocating an untrusted, potentially huge limit.
                let mut buffer = vec![0; limit.min(8192) as usize];
                match std::io::stdin().lock().read(&mut buffer) {
                    Ok(count) => {
                        buffer.truncate(count);
                        Ok(Ok(buffer))
                    }
                    Err(err) => Ok(Err(err.to_string())),
                }
            }
        }
    }
    pub fn write(
        &mut self,
        id: SinkId,
        data: &[u8],
        host_io: &dyn HostIo,
        vm_stdout: &mut String,
    ) -> Result<Result<(), String>, FlowTrap> {
        let sink = self.sinks.get_mut(&id).ok_or(FlowTrap::InvalidSink)?;
        if sink.closed {
            return Ok(Err("flow closed".into()));
        }
        match &mut sink.kind {
            SinkKind::Mock(bytes) => bytes.extend_from_slice(data),
            SinkKind::Stdout => {
                if let Err(err) = host_io.write_stdout_bytes(data) {
                    return Ok(Err(err));
                }
                if host_io.capture_in_vm_buffer() {
                    vm_stdout.push_str(&String::from_utf8_lossy(data));
                }
            }
        }
        Ok(Ok(()))
    }
    pub fn close_source(&mut self, id: SourceId) -> Result<Result<(), String>, FlowTrap> {
        self.reads.remove(&id);
        if let Some(slot) = self.streams.get_mut(&id.0) {
            return Ok(slot.take().map_or(Ok(()), |stream| stream.close_read()));
        }
        self.sources
            .get_mut(&id)
            .ok_or(FlowTrap::InvalidSource)?
            .closed = true;
        Ok(Ok(()))
    }
    pub fn close_sink(&mut self, id: SinkId) -> Result<Result<(), String>, FlowTrap> {
        if let Some(slot) = self.streams.get_mut(&id.0) {
            return Ok(slot.take().map_or(Ok(()), |stream| stream.close_write()));
        }
        self.sinks.get_mut(&id).ok_or(FlowTrap::InvalidSink)?.closed = true;
        Ok(Ok(()))
    }
    pub fn mock_contents(&self, id: SinkId) -> Result<Vec<u8>, FlowTrap> {
        if self.streams.contains_key(&id.0) {
            return Err(FlowTrap::ExpectedMockSink);
        }
        match &self.sinks.get(&id).ok_or(FlowTrap::InvalidSink)?.kind {
            SinkKind::Mock(bytes) => Ok(bytes.clone()),
            SinkKind::Stdout => Err(FlowTrap::ExpectedMockSink),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::host_io::{LiveHostIo, SandboxHostIo};

    #[test]
    fn closed_tcp_handles_keep_only_tombstones_before_gc() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let reply = gneiss_host::Job::Connect(Net::live(), addr, 1500)
            .run(&std::sync::atomic::AtomicBool::new(false))
            .unwrap();
        let gneiss_host::Reply::Stream(stream) = reply else {
            panic!("expected TCP stream");
        };
        let mut flows = FlowTable::default();
        let (source, sink) = flows.add_stream(stream).unwrap();
        assert_eq!(flows.close_sink(sink), Ok(Ok(())));
        assert!(matches!(flows.stream(sink.0), Some(None)));
        assert!(matches!(flows.stream(source.0), Some(Some(_))));
        assert_eq!(flows.mock_contents(sink), Err(FlowTrap::ExpectedMockSink));
        assert_eq!(flows.close_sink(sink), Ok(Ok(())));
        assert_eq!(flows.close_source(source), Ok(Ok(())));
        assert!(matches!(flows.stream(source.0), Some(None)));
        assert_eq!(flows.close_source(source), Ok(Ok(())));
    }

    #[test]
    fn swept_ids_never_grant_new_authority() {
        let mut flows = FlowTable::default();
        let old = flows.create_fs(false).unwrap();
        flows.sweep_unreachable(&BTreeSet::new());
        let new = flows.create_fs(false).unwrap();
        assert!(flows.is_fs_denied(old));
        assert!(!flows.is_fs_denied(new));
        flows.next_id = u32::MAX;
        assert_eq!(flows.create_mock_sink(), Err(FlowTrap::IdExhausted));
    }

    #[test]
    fn mock_io_and_close() {
        let mut flows = FlowTable::default();
        let src = flows.create_mock_source(b"abc".to_vec()).unwrap();
        let sink = flows.create_mock_sink().unwrap();
        let mut stdout = String::new();
        assert_eq!(
            flows.read(src, 0, &SandboxHostIo),
            Err(FlowTrap::NonPositiveReadLimit)
        );
        let first = flows.read(src, 2, &SandboxHostIo).unwrap().unwrap();
        assert_eq!(first, b"ab");
        assert_eq!(
            flows.write(sink, &first, &SandboxHostIo, &mut stdout),
            Ok(Ok(()))
        );
        assert_eq!(flows.mock_contents(sink), Ok(b"ab".to_vec()));
        assert_eq!(flows.read(src, 2, &SandboxHostIo), Ok(Ok(b"c".to_vec())));
        assert_eq!(flows.read(src, 2, &SandboxHostIo), Ok(Ok(vec![])));
        assert_eq!(flows.close_source(src), Ok(Ok(())));
        assert_eq!(flows.close_source(src), Ok(Ok(())));
        assert_eq!(
            flows.read(src, 2, &SandboxHostIo),
            Ok(Err("flow closed".into()))
        );
        assert_eq!(flows.close_sink(sink), Ok(Ok(())));
        assert_eq!(flows.close_sink(sink), Ok(Ok(())));
        assert_eq!(flows.mock_contents(sink), Ok(b"ab".to_vec()));
        assert_eq!(
            flows.write(sink, b"x", &SandboxHostIo, &mut stdout),
            Ok(Err("flow closed".into()))
        );
    }
    #[test]
    fn environment_capabilities() {
        let mut flows = FlowTable::default();
        let stdin = flows.create_live_stdin(true).unwrap();
        let live_stdin = flows.create_live_stdin(false).unwrap();
        let stdout = flows.create_live_stdout(true).unwrap();
        let mut output = String::new();
        assert_eq!(flows.read(stdin, 2, &SandboxHostIo), Ok(Ok(vec![])));
        assert_eq!(
            flows.read(live_stdin, 2, &LiveHostIo),
            Ok(Err(
                "stdin flow is unavailable in non-interactive live eval".into()
            ))
        );
        assert_eq!(
            flows.write(stdout, b"abc", &SandboxHostIo, &mut output),
            Ok(Ok(()))
        );
        assert_eq!(output, "abc");
        assert_eq!(flows.mock_contents(stdout), Err(FlowTrap::ExpectedMockSink));
        let fs = flows.create_fs(true).unwrap();
        let net = flows.create_net(false).unwrap();
        assert!(flows.is_fs_denied(fs));
        assert!(!flows.is_net_denied(net));
        assert!(flows.is_net_denied(NetId(99)));
    }
}
