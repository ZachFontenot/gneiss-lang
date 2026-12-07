//! Host capability barrier while evaluating staged top-level constants.
use crate::vm::host_io::{HostError, HostIo};

const DENIED: &str = "live purity: host I/O is forbidden in top-level initializers";

pub(super) struct PureInitHostIo;

impl HostIo for PureInitHostIo {
    fn capture_in_vm_buffer(&self) -> bool {
        false
    }
    fn read_file(&self, _: &str) -> Result<String, HostError> {
        Err(HostError::Trap(DENIED.into()))
    }
    fn write_file(&self, _: &str, _: &str) -> Result<(), HostError> {
        Err(HostError::Trap(DENIED.into()))
    }
    fn read_bytes(&self, _: &str) -> Result<Vec<u8>, HostError> {
        Err(HostError::Trap(DENIED.into()))
    }
    fn write_bytes(&self, _: &str, _: &[u8]) -> Result<(), HostError> {
        Err(HostError::Trap(DENIED.into()))
    }
    fn is_file(&self, _: &str) -> Result<bool, HostError> {
        Err(HostError::Trap(DENIED.into()))
    }
    fn write_stdout(&self, _: &str) -> Result<(), String> {
        Err(DENIED.into())
    }
    fn write_stderr(&self, _: &str) -> Result<(), String> {
        Err(DENIED.into())
    }
    fn read_line(&self) -> Result<Option<String>, String> {
        Err(DENIED.into())
    }
}
