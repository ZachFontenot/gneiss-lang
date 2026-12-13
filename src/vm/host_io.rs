//! Explicit capabilities for all host-facing VM primitives.
use gneiss_host::{Fs, Net};
use std::io::{self, Write};
use std::sync::OnceLock;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostError {
    Io(String),
    Trap(String),
}

pub trait HostIo {
    /// Separate opt-in from legacy path primitives and process streams.
    fn authorities(&self) -> Option<&(Fs, Net)> {
        None
    }
    fn is_sandbox(&self) -> bool {
        false
    }
    fn allow_live_stdin(&self) -> bool {
        false
    }
    fn write_stdout_bytes(&self, _data: &[u8]) -> Result<(), String> {
        Ok(())
    }
    fn capture_in_vm_buffer(&self) -> bool {
        true
    }
    fn read_file(&self, path: &str) -> Result<String, HostError>;
    fn write_file(&self, path: &str, contents: &str) -> Result<(), HostError>;
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, HostError>;
    fn write_bytes(&self, path: &str, data: &[u8]) -> Result<(), HostError>;
    fn is_file(&self, path: &str) -> Result<bool, HostError>;
    fn write_stdout(&self, text: &str) -> Result<(), String>;
    fn write_stderr(&self, text: &str) -> Result<(), String>;
    fn read_line(&self) -> Result<Option<String>, String>;
}

#[derive(Clone, Debug, Default)]
pub struct StdHostIo {
    streaming: bool,
    authorities: OnceLock<(Fs, Net)>,
}
impl StdHostIo {
    /// Use process I/O without retaining a second copy of output in the VM.
    pub fn streaming() -> Self {
        Self {
            streaming: true,
            ..Self::default()
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct LiveHostIo;
#[derive(Clone, Copy, Debug, Default)]
pub struct SandboxHostIo;

impl HostIo for StdHostIo {
    fn authorities(&self) -> Option<&(Fs, Net)> {
        Some(self.authorities.get_or_init(|| (Fs::cwd(), Net::live())))
    }
    fn allow_live_stdin(&self) -> bool {
        true
    }
    fn write_stdout_bytes(&self, data: &[u8]) -> Result<(), String> {
        let mut out = io::stdout().lock();
        out.write_all(data)
            .and_then(|()| out.flush())
            .map_err(|e| e.to_string())
    }
    fn capture_in_vm_buffer(&self) -> bool {
        !self.streaming
    }
    fn read_file(&self, path: &str) -> Result<String, HostError> {
        std::fs::read_to_string(path).map_err(|e| HostError::Io(e.to_string()))
    }
    fn write_file(&self, path: &str, contents: &str) -> Result<(), HostError> {
        std::fs::write(path, contents).map_err(|e| HostError::Io(e.to_string()))
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, HostError> {
        std::fs::read(path).map_err(|e| HostError::Io(e.to_string()))
    }
    fn write_bytes(&self, path: &str, data: &[u8]) -> Result<(), HostError> {
        std::fs::write(path, data).map_err(|e| HostError::Io(e.to_string()))
    }
    fn is_file(&self, path: &str) -> Result<bool, HostError> {
        Ok(std::path::Path::new(path).is_file())
    }
    fn write_stdout(&self, text: &str) -> Result<(), String> {
        let mut out = io::stdout().lock();
        out.write_all(text.as_bytes())
            .and_then(|()| out.flush())
            .map_err(|e| e.to_string())
    }
    fn write_stderr(&self, text: &str) -> Result<(), String> {
        let mut out = io::stderr().lock();
        out.write_all(text.as_bytes())
            .and_then(|()| out.flush())
            .map_err(|e| e.to_string())
    }
    fn read_line(&self) -> Result<Option<String>, String> {
        let mut line = String::new();
        if io::stdin()
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            return Ok(None);
        }
        if line.ends_with('\n') {
            line.pop();
            if line.ends_with('\r') {
                line.pop();
            }
        }
        Ok(Some(line))
    }
}
impl HostIo for LiveHostIo {
    fn read_file(&self, path: &str) -> Result<String, HostError> {
        StdHostIo::default().read_file(path)
    }
    fn write_file(&self, path: &str, contents: &str) -> Result<(), HostError> {
        StdHostIo::default().write_file(path, contents)
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, HostError> {
        StdHostIo::default().read_bytes(path)
    }
    fn write_bytes(&self, path: &str, data: &[u8]) -> Result<(), HostError> {
        StdHostIo::default().write_bytes(path, data)
    }
    fn is_file(&self, path: &str) -> Result<bool, HostError> {
        StdHostIo::default().is_file(path)
    }
    fn write_stdout(&self, _: &str) -> Result<(), String> {
        Ok(())
    }
    fn write_stderr(&self, _: &str) -> Result<(), String> {
        Ok(())
    }
    fn read_line(&self) -> Result<Option<String>, String> {
        Err("io-read-line is unavailable in non-interactive live eval".into())
    }
}
const SANDBOX_DENIED: &str = "host I/O is disabled in sandboxed evaluation";
impl HostIo for SandboxHostIo {
    fn is_sandbox(&self) -> bool {
        true
    }
    fn read_file(&self, _: &str) -> Result<String, HostError> {
        Err(HostError::Trap(SANDBOX_DENIED.into()))
    }
    fn write_file(&self, _: &str, _: &str) -> Result<(), HostError> {
        Err(HostError::Trap(SANDBOX_DENIED.into()))
    }
    fn read_bytes(&self, _: &str) -> Result<Vec<u8>, HostError> {
        Err(HostError::Trap(SANDBOX_DENIED.into()))
    }
    fn write_bytes(&self, _: &str, _: &[u8]) -> Result<(), HostError> {
        Err(HostError::Trap(SANDBOX_DENIED.into()))
    }
    fn is_file(&self, _: &str) -> Result<bool, HostError> {
        Err(HostError::Trap(SANDBOX_DENIED.into()))
    }
    fn write_stdout(&self, _: &str) -> Result<(), String> {
        Ok(())
    }
    fn write_stderr(&self, _: &str) -> Result<(), String> {
        Ok(())
    }
    fn read_line(&self) -> Result<Option<String>, String> {
        Err(SANDBOX_DENIED.into())
    }
}
