//! Sequential, newline-framed transports for a single live session.
use super::{protocol, LiveSession, ManifestStore};
use std::{
    io::{self, BufRead, BufReader, Write},
    net::{Shutdown, SocketAddr, TcpListener},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
};

pub struct LiveServer {
    pub session: LiveSession,
    pub manifest: Option<ManifestStore>,
    shutdown: bool,
    cancel: Arc<AtomicBool>,
    in_flight: Arc<AtomicBool>,
    last_interrupted: bool,
    cancel_gate: Arc<Mutex<()>>,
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
            cancel: Arc::new(AtomicBool::new(false)),
            in_flight: Arc::new(AtomicBool::new(false)),
            last_interrupted: false,
            cancel_gate: Arc::new(Mutex::new(())),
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
        self.handle_line_pending(line, || false)
    }

    fn handle_line_pending(
        &mut self,
        line: &str,
        pending: impl FnOnce() -> bool,
    ) -> (String, bool) {
        let interrupt = request_operation(line) == "interrupt";
        let gate = Arc::clone(&self.cancel_gate);
        let guard = gate.lock().expect("cancellation gate");
        self.cancel.store(false, Ordering::SeqCst);
        if !interrupt {
            self.last_interrupted = false;
            self.in_flight.store(true, Ordering::SeqCst);
            // Cover reader lookahead before in_flight became visible. Reset first,
            // publish in_flight, then check: neither side can lose an interrupt.
            if pending() {
                self.cancel.store(true, Ordering::SeqCst);
            }
        }
        drop(guard);
        self.session.vm.cancel = Some(Arc::clone(&self.cancel));
        let result = self.dispatch_line(line);
        if !interrupt {
            let _guard = gate.lock().expect("cancellation gate");
            self.in_flight.store(false, Ordering::SeqCst);
            let was_cancelled = self.cancel.swap(false, Ordering::SeqCst);
            self.last_interrupted = was_cancelled
                && (result
                    .0
                    .contains("(err runtime-trap \"execution interrupted\"")
                    || result
                        .0
                        .contains("(reason \"execution interrupted\")"));
        }
        result
    }

    fn dispatch_line(&mut self, line: &str) -> (String, bool) {
        self.session
            .vm
            .set_host_io(std::rc::Rc::new(crate::vm::host_io::LiveHostIo));
        let previous = self
            .manifest
            .as_ref()
            .filter(|_| publication_request(line))
            .map(|_| self.session.clone());
        let (response, shutdown) =
            protocol::handle_with_interrupt(&mut self.session, line, &mut self.last_interrupted);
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

    /// Reader owns only transport bytes and cancellation signals, never live state.
    fn spawn_reader(&self, mut reader: impl BufRead + Send + 'static) -> Reader {
        let (sender, requests) = mpsc::channel();
        let signals = Arc::new(ReaderSignals::default());
        let observed = Arc::clone(&signals);
        let cancel = Arc::clone(&self.cancel);
        let in_flight = Arc::clone(&self.in_flight);
        let gate = Arc::clone(&self.cancel_gate);
        let thread = thread::spawn(move || {
            let mut sequence = 0;
            loop {
                let mut bytes = Vec::new();
                match reader.read_until(b'\n', &mut bytes) {
                    Ok(0) | Err(_) => {
                        let _guard = gate.lock().expect("cancellation gate");
                        observed.disconnected.store(true, Ordering::SeqCst);
                        cancel.store(true, Ordering::SeqCst);
                        break;
                    }
                    Ok(_) => {
                        sequence += 1;
                        if std::str::from_utf8(&bytes)
                            .is_ok_and(|line| request_operation(line) == "interrupt")
                        {
                            // Serialize signaling with request boundaries so a delayed
                            // reader store cannot cancel a subsequent request.
                            let _guard = gate.lock().expect("cancellation gate");
                            observed.interrupt.store(sequence, Ordering::SeqCst);
                            if in_flight.load(Ordering::SeqCst) {
                                cancel.store(true, Ordering::SeqCst);
                            }
                        }
                        if sender.send((sequence, bytes)).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        Reader {
            requests,
            signals,
            thread,
        }
    }

    fn serve_reader(&mut self, reader: &Reader, mut writer: impl Write) -> io::Result<()> {
        while !self.shutdown {
            let Ok((sequence, bytes)) = reader.requests.recv() else {
                break;
            };
            let response = match std::str::from_utf8(&bytes) {
                Ok(line) if line.trim().is_empty() => continue,
                Ok(line) => {
                    self.handle_line_pending(line, || {
                        reader.signals.interrupt.load(Ordering::SeqCst) > sequence
                            || reader.signals.disconnected.load(Ordering::SeqCst)
                    })
                    .0
                }
                Err(_) => protocol::error_response_for("", "parse-error", "request is not UTF-8"),
            };
            writer.write_all(response.as_bytes())?;
            writer.flush()?;
        }
        Ok(())
    }

    pub fn serve_stdio(&mut self) -> io::Result<()> {
        // Detached deliberately: shutdown must return even with stdin still open.
        let reader = self.spawn_reader(BufReader::new(io::stdin()));
        self.serve_reader(&reader, io::stdout().lock())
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
            let reader = self.spawn_reader(BufReader::new(stream.try_clone()?));
            let result = self.serve_reader(&reader, &mut stream);
            let _ = stream.shutdown(Shutdown::Both);
            let _ = reader.thread.join();
            self.cancel.store(false, Ordering::SeqCst);
            self.last_interrupted = false;
            match result {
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

#[derive(Default)]
struct ReaderSignals {
    // Latest wire sequence covers interrupts read before a queued request starts.
    interrupt: AtomicUsize,
    disconnected: AtomicBool,
}
struct Reader {
    requests: Receiver<(usize, Vec<u8>)>,
    signals: Arc<ReaderSignals>,
    thread: JoinHandle<()>,
}

/// Only operations which can publish a generation need a persistence rollback
/// snapshot. Invalid requests and read-only queries do not copy the heap.
fn publication_request(line: &str) -> bool {
    matches!(
        request_operation(line),
        "define-form"
            | "undefine"
            | "load-module"
            | "load-project"
            | "apply-edits"
            | "repair-retry"
    )
}

fn request_operation(line: &str) -> &str {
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
        return "";
    };
    let (tag, input) = atom(input);
    if tag != "req" {
        return "";
    }
    let (_, input) = atom(input);
    let (operation, _) = atom(input);
    operation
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
