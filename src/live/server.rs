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
    pub durability_warning: Option<String>,
}

impl LiveServer {
    pub fn new(mut session: LiveSession) -> Self {
        session
            .vm
            .set_host_io(std::rc::Rc::new(crate::vm::host_io::LiveHostIo));
        Self {
            session,
            manifest: None,
            shutdown: false,
            durability_warning: None,
        }
    }

    pub fn with_manifest(session: LiveSession, manifest: ManifestStore) -> Self {
        Self {
            manifest: Some(manifest),
            ..Self::new(session)
        }
    }

    pub fn handle_line(&mut self, line: &str) -> (String, bool) {
        self.session
            .vm
            .set_host_io(std::rc::Rc::new(crate::vm::host_io::LiveHostIo));
        let previous = self
            .manifest
            .as_ref()
            .filter(|_| publication_request(line))
            .map(|_| self.session.clone());
        let (response, shutdown) = protocol::handle(&mut self.session, line);
        if let (Some(manifest), Some(previous)) = (&self.manifest, previous) {
            if previous.active_gen.id != self.session.active_gen.id {
                match manifest.save(&self.session) {
                    Ok(outcome) => self.durability_warning = outcome.dir_sync_warning,
                    Err(error) => {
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
        self.session
            .vm
            .set_host_io(std::rc::Rc::new(crate::vm::host_io::LiveHostIo));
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

/// Only operations which can publish a generation need a persistence rollback
/// snapshot. Invalid requests and read-only queries do not copy the heap.
fn publication_request(line: &str) -> bool {
    // Inspect only the three header atoms. Parsing the whole request here would
    // bypass the protocol's nesting guard before dispatch gets to validate it.
    fn skip_trivia(input: &str) -> &str {
        let mut input = input;
        loop {
            input = input.trim_start_matches([' ', '\t', '\r', '\n']);
            if input.starts_with(';') {
                input = input.find('\n').map_or("", |end| &input[end + 1..]);
            } else {
                return input;
            }
        }
    }
    fn atom(input: &str) -> (&str, &str) {
        let input = skip_trivia(input);
        let end = input
            .find([' ', '\t', '\r', '\n', '(', ')', '[', ']', ';'])
            .unwrap_or(input.len());
        (&input[..end], &input[end..])
    }
    let input = skip_trivia(line);
    let Some(input) = input.strip_prefix('(').or_else(|| input.strip_prefix('[')) else {
        return false;
    };
    let (tag, input) = atom(input);
    if tag != "req" {
        return false;
    }
    let (_, input) = atom(input);
    let (operation, _) = atom(input);
    matches!(
        operation,
        "define-form"
            | "undefine"
            | "load-module"
            | "load-project"
            | "apply-edits"
            | "repair-retry"
    )
}

#[cfg(test)]
mod tests {
    use super::publication_request;

    #[test]
    fn publication_classification_reads_only_header_atoms() {
        for operation in [
            "status",
            "format-source",
            "describe-symbol",
            "type-at",
            "completions",
            "find-references",
            "list-modules",
            "inspect-root",
            "inspect-gc-id",
            "why-live",
            "list-candidates",
            "candidate-status",
            "repair-edit",
            "repair-rebase",
            "eval",
            "shutdown",
        ] {
            assert!(
                !publication_request(&format!("(req 1 {operation})")),
                "{operation}"
            );
        }
        // The deliberately unterminated tail must never enter the recursive reader
        // before protocol dispatch applies its depth guard.
        let tail = "(".repeat(100_000);
        for operation in [
            "define-form",
            "undefine",
            "load-module",
            "load-project",
            "apply-edits",
            "repair-retry",
        ] {
            assert!(publication_request(&format!(
                " ; leading comment\n( ; before tag\nreq ; before id\n1 ; before op\n{operation} {tail}"
            )), "{operation}");
        }
        assert!(!publication_request(&format!("(req 1 status {tail}")));
        for request in [
            "",
            "; no request",
            "(",
            "(req",
            "(req 1)",
            "(other 1 load-project)",
        ] {
            assert!(!publication_request(request), "{request:?}");
        }
    }
}
