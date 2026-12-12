//! Flow endpoints and filesystem/network authority tokens.
use std::io::Read;

use super::host_io::HostIo;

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
    NonPositiveReadLimit,
    ExpectedMockSink,
    InvalidSource,
    InvalidSink,
}
impl std::fmt::Display for FlowTrap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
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
    sources: Vec<Source>,
    sinks: Vec<Sink>,
    filesystems: Vec<bool>,
    networks: Vec<bool>,
}
impl FlowTable {
    fn add_source(&mut self, kind: SourceKind) -> SourceId {
        let id = SourceId(u32::try_from(self.sources.len()).expect("source IDs exhausted"));
        self.sources.push(Source {
            kind,
            closed: false,
        });
        id
    }
    fn add_sink(&mut self, kind: SinkKind) -> SinkId {
        let id = SinkId(u32::try_from(self.sinks.len()).expect("sink IDs exhausted"));
        self.sinks.push(Sink {
            kind,
            closed: false,
        });
        id
    }
    pub fn create_mock_source(&mut self, bytes: Vec<u8>) -> SourceId {
        self.add_source(SourceKind::Finite { bytes, position: 0 })
    }
    pub fn create_mock_sink(&mut self) -> SinkId {
        self.add_sink(SinkKind::Mock(Vec::new()))
    }
    pub fn create_live_stdin(&mut self, sandbox: bool) -> SourceId {
        if sandbox {
            self.create_mock_source(Vec::new())
        } else {
            self.add_source(SourceKind::Stdin)
        }
    }
    pub fn create_live_stdout(&mut self, _sandbox: bool) -> SinkId {
        self.add_sink(SinkKind::Stdout)
    }
    pub fn create_fs(&mut self, sandbox: bool) -> FsId {
        let id = FsId(u32::try_from(self.filesystems.len()).expect("fs IDs exhausted"));
        self.filesystems.push(sandbox);
        id
    }
    pub fn create_net(&mut self, sandbox: bool) -> NetId {
        let id = NetId(u32::try_from(self.networks.len()).expect("net IDs exhausted"));
        self.networks.push(sandbox);
        id
    }
    pub fn is_fs_denied(&self, id: FsId) -> bool {
        self.filesystems.get(id.0 as usize).copied().unwrap_or(true)
    }
    pub fn is_net_denied(&self, id: NetId) -> bool {
        self.networks.get(id.0 as usize).copied().unwrap_or(true)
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
        let source = self
            .sources
            .get_mut(id.0 as usize)
            .ok_or(FlowTrap::InvalidSource)?;
        if source.closed {
            return Ok(Err("flow closed".into()));
        }
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        match &mut source.kind {
            SourceKind::Finite { bytes, position } => {
                let end = position.saturating_add(limit).min(bytes.len());
                let result = bytes[*position..end].to_vec();
                *position = end;
                Ok(Ok(result))
            }
            SourceKind::Stdin => {
                if !host_io.allow_live_stdin() {
                    return Ok(Err(
                        "stdin flow is unavailable in non-interactive live eval".into(),
                    ));
                }
                // A bounded buffer avoids allocating an untrusted, potentially huge limit.
                let mut buffer = vec![0; limit.min(8192)];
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
        let sink = self
            .sinks
            .get_mut(id.0 as usize)
            .ok_or(FlowTrap::InvalidSink)?;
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
        self.sources
            .get_mut(id.0 as usize)
            .ok_or(FlowTrap::InvalidSource)?
            .closed = true;
        Ok(Ok(()))
    }
    pub fn close_sink(&mut self, id: SinkId) -> Result<Result<(), String>, FlowTrap> {
        self.sinks
            .get_mut(id.0 as usize)
            .ok_or(FlowTrap::InvalidSink)?
            .closed = true;
        Ok(Ok(()))
    }
    pub fn mock_contents(&self, id: SinkId) -> Result<Vec<u8>, FlowTrap> {
        match &self
            .sinks
            .get(id.0 as usize)
            .ok_or(FlowTrap::InvalidSink)?
            .kind
        {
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
    fn mock_io_and_close() {
        let mut flows = FlowTable::default();
        let src = flows.create_mock_source(b"abc".to_vec());
        let sink = flows.create_mock_sink();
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
        let stdin = flows.create_live_stdin(true);
        let live_stdin = flows.create_live_stdin(false);
        let stdout = flows.create_live_stdout(true);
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
        let fs = flows.create_fs(true);
        let net = flows.create_net(false);
        assert!(flows.is_fs_denied(fs));
        assert!(!flows.is_net_denied(net));
        assert!(flows.is_net_denied(NetId(99)));
    }
}
