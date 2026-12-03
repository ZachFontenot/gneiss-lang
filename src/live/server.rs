//! Transport lifecycle for a single programmable harness and User Session.
use super::kernel::HarnessKernel;
use std::{
    io::{self, BufReader},
    net::{SocketAddr, TcpListener},
};

pub struct LiveServer {
    kernel: HarnessKernel,
}

impl LiveServer {
    pub fn new(kernel: HarnessKernel) -> Self {
        Self { kernel }
    }

    pub fn serve_stdio(&mut self) -> io::Result<()> {
        self.kernel.set_transport("stdio");
        self.kernel
            .serve_stream(BufReader::new(io::stdin()), io::stdout().lock())
    }

    pub fn serve_tcp(&mut self, addr: &str, on_ready: impl FnOnce(SocketAddr)) -> io::Result<()> {
        let addr: SocketAddr = addr.parse().map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid listen address: {error}"),
            )
        })?;
        if !addr.ip().is_loopback() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "live server requires a loopback listen address",
            ));
        }
        let listener = TcpListener::bind(addr)?;
        self.kernel.set_transport("tcp");
        on_ready(listener.local_addr()?);
        while !self.kernel.shutdown_requested() {
            let (stream, _) = listener.accept()?;
            let reader = BufReader::new(stream.try_clone()?);
            match self.kernel.serve_stream(reader, stream) {
                Ok(()) => {}
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::BrokenPipe
                            | io::ErrorKind::ConnectionReset
                            | io::ErrorKind::ConnectionAborted
                    ) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}
