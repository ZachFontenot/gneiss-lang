//! Sequential, newline-framed transports for a single live session.
use super::{protocol, LiveSession, ManifestStore};
use std::{
    io::{self, BufRead, BufReader, Write},
    net::{SocketAddr, TcpListener},
};

pub struct LiveServer {
    pub session: LiveSession,
    pub manifest: Option<ManifestStore>,
    shutdown: bool,
}

impl LiveServer {
    pub fn new(mut session: LiveSession) -> Self {
        session.vm.live_io = false;
        Self {
            session,
            manifest: None,
            shutdown: false,
        }
    }

    pub fn with_manifest(session: LiveSession, manifest: ManifestStore) -> Self {
        Self {
            manifest: Some(manifest),
            ..Self::new(session)
        }
    }

    pub fn handle_line(&mut self, line: &str) -> (String, bool) {
        self.session.vm.live_io = false;
        let previous = self.manifest.as_ref().map(|_| self.session.clone());
        let (response, shutdown) = protocol::handle(&mut self.session, line);
        if let (Some(manifest), Some(previous)) = (&self.manifest, previous) {
            if previous.active_gen.id != self.session.active_gen.id {
                if let Err(error) = manifest.save(&self.session) {
                    self.session = previous;
                    return (
                        protocol::error_response_for(
                            line,
                            "invalid-request",
                            &format!("manifest publication failed: {error}"),
                        ),
                        false,
                    );
                }
            }
        }
        self.shutdown |= shutdown;
        (response, shutdown)
    }

    pub fn serve_stream(
        &mut self,
        mut reader: impl BufRead,
        mut writer: impl Write,
    ) -> io::Result<()> {
        let mut bytes = Vec::new();
        while !self.shutdown {
            bytes.clear();
            if reader.read_until(b'\n', &mut bytes)? == 0 {
                break;
            }
            let line = match std::str::from_utf8(&bytes) {
                Ok(line) => line,
                Err(_) => {
                    writer.write_all(
                        protocol::error_response_for("", "parse-error", "request is not UTF-8")
                            .as_bytes(),
                    )?;
                    writer.flush()?;
                    continue;
                }
            };
            if line.trim().is_empty() {
                continue;
            }
            let (response, shutdown) = self.handle_line(line);
            writer.write_all(response.as_bytes())?;
            writer.flush()?;
            if shutdown {
                break;
            }
        }
        Ok(())
    }

    pub fn serve_stdio(&mut self) -> io::Result<()> {
        self.session.vm.live_io = false;
        self.serve_stream(io::stdin().lock(), io::stdout().lock())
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
        on_ready(listener.local_addr()?);
        while !self.shutdown {
            let (mut stream, _) = listener.accept()?;
            let reader = BufReader::new(stream.try_clone()?);
            match self.serve_stream(reader, &mut stream) {
                Ok(()) => (),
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
