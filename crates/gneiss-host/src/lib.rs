#![forbid(unsafe_code)]
//! Owned process authorities. Run jobs off the scheduler; dropping the last
//! handle (including in-flight jobs) releases the underlying resource.

use cap_std::fs::{Dir, OpenOptions};
use rustix::event::{poll, PollFd, PollFlags};
use rustix::net::{self, AddressFamily, SocketType};
use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

mod framing;
pub use framing::{ReadBuffer, ReadStep};
const CHUNK: usize = 16 * 1024;
const TICK: Duration = Duration::from_millis(20);

#[derive(Clone, Debug)]
pub struct Fs(Result<Arc<Dir>, String>);

impl Fs {
    pub fn denied() -> Self {
        Self(Err("filesystem denied".into()))
    }

    /// Capture once per host, then clone for each environment.
    pub fn cwd() -> Self {
        Self(
            Dir::open_ambient_dir(".", cap_std::ambient_authority())
                .map(Arc::new)
                .map_err(message),
        )
    }

    fn relative(self, path: &str) -> Result<Arc<Dir>, String> {
        let dir = self.0?;
        if Path::new(path)
            .components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return Err("invalid relative path".into());
        }
        Ok(dir)
    }
}

#[derive(Clone, Debug)]
pub struct Net(Authority);

#[derive(Clone, Debug)]
enum Authority {
    Denied,
    Grant,
    Listener(Arc<Mutex<Option<Arc<TcpListener>>>>),
}

impl Net {
    pub fn denied() -> Self {
        Self(Authority::Denied)
    }

    pub fn live() -> Self {
        Self(Authority::Grant)
    }

    fn address(&self, address: &str, bind: bool) -> Result<SocketAddr, String> {
        if !matches!(self.0, Authority::Grant) {
            return Err("network denied".into());
        }
        address
            .parse::<SocketAddr>()
            .ok()
            .filter(|addr| bind || addr.port() != 0)
            .ok_or_else(|| "invalid socket address".into())
    }

    fn slot(&self) -> Result<std::sync::MutexGuard<'_, Option<Arc<TcpListener>>>, String> {
        match &self.0 {
            Authority::Denied => Err("network denied".into()),
            Authority::Grant => Err("expected listener".into()),
            Authority::Listener(slot) => Ok(slot.lock().unwrap()),
        }
    }

    fn listener(&self) -> Result<Arc<TcpListener>, String> {
        self.slot()?.clone().ok_or_else(|| "listener closed".into())
    }

    pub fn local_addr(&self) -> Result<String, String> {
        Ok(self.listener()?.local_addr().map_err(message)?.to_string())
    }

    pub fn close(&self) -> Result<(), String> {
        self.slot()?.take();
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Stream(Arc<Connection>);

#[derive(Debug)]
struct Connection {
    socket: TcpStream,
    read_closed: AtomicBool,
    write_closed: AtomicBool,
    reads: Queue,
    writes: Queue,
}

type Task = Box<dyn FnOnce() + Send>;

// Pending tasks own their Stream. The worker must not keep its own sender alive.
#[derive(Debug, Default, Clone)]
struct Queue(Arc<Mutex<Option<mpsc::Sender<Task>>>>);

impl Queue {
    fn submit(self, task: Task) -> Result<(), String> {
        let mut slot = self.0.lock().unwrap();
        if let Some(sender) = slot.as_ref() {
            return sender.send(task).map_err(message);
        }
        let (sender, receiver) = mpsc::channel::<Task>();
        let queue = Arc::downgrade(&self.0);
        std::thread::Builder::new()
            .spawn(move || {
                task();
                loop {
                    let next = match receiver.recv_timeout(Duration::from_secs(1)) {
                        Ok(next) => next,
                        Err(mpsc::RecvTimeoutError::Disconnected) => return,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            // Serialize retirement with submission, checking for
                            // arrivals between the timeout and taking the lock.
                            let Some(queue) = queue.upgrade() else {
                                return;
                            };
                            let mut slot = queue.lock().unwrap();
                            let Ok(next) = receiver.try_recv() else {
                                *slot = None;
                                return;
                            };
                            next
                        }
                    };
                    next();
                }
            })
            .map_err(message)?;
        *slot = Some(sender);
        Ok(())
    }
}

impl Stream {
    fn from_socket(socket: TcpStream) -> Result<Reply, String> {
        // TcpStream::write already uses MSG_NOSIGNAL on Linux.
        #[cfg(target_vendor = "apple")]
        net::sockopt::set_socket_nosigpipe(&socket, true).map_err(message)?;
        socket.set_nodelay(true).map_err(message)?;
        socket.set_nonblocking(true).map_err(message)?;
        Ok(Reply::Stream(Self(Arc::new(Connection {
            socket,
            read_closed: AtomicBool::new(false),
            write_closed: AtomicBool::new(false),
            reads: Queue::default(),
            writes: Queue::default(),
        }))))
    }

    pub fn close_read(&self) -> Result<(), String> {
        self.close(&self.0.read_closed, Shutdown::Read)
    }

    pub fn close_write(&self) -> Result<(), String> {
        self.close(&self.0.write_closed, Shutdown::Write)
    }

    fn close(&self, closed: &AtomicBool, how: Shutdown) -> Result<(), String> {
        if !closed.swap(true, Ordering::AcqRel) {
            match self.0.socket.shutdown(how) {
                Err(e) if e.kind() != ErrorKind::NotConnected => return Err(message(e)),
                _ => {}
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum Job {
    Subdir(Fs, String),
    FsRead(Fs, String, i64),
    FsWrite(Fs, String, Vec<u8>),
    Listen(Net, String),
    Accept(Net, i64),
    Connect(Net, String, i64),
    Read(Stream, i64),
    Write(Stream, Vec<u8>),
}

#[derive(Debug)]
pub enum Reply {
    Fs(Fs),
    Net(Net),
    Stream(Stream),
    Bytes(Vec<u8>),
    Unit,
}

fn message(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn check(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Acquire) {
        Err("cancelled".into())
    } else {
        Ok(())
    }
}

struct Timeout(Instant, Duration);

impl Timeout {
    fn new(ms: i64) -> Result<Self, String> {
        if ms <= 0 {
            return Err("invalid timeout".into());
        }
        Ok(Self(Instant::now(), Duration::from_millis(ms as u64)))
    }

    fn tick(&self) -> Result<Duration, String> {
        let left = self.1.saturating_sub(self.0.elapsed());
        if left.is_zero() {
            return Err("timed out".into());
        }
        Ok(left.min(TICK))
    }
}

// Never wait with a listener lock held. Readiness is advisory: another
// job can consume it first, so the actual operations are nonblocking too.
fn ready(fd: &impl rustix::fd::AsFd, flags: PollFlags, wait: Duration) -> Result<bool, String> {
    let mut fds = [PollFd::new(fd, flags)];
    match poll(&mut fds, Some(&wait.try_into().unwrap())) {
        Ok(n) => Ok(n != 0),
        Err(rustix::io::Errno::INTR) => Ok(false),
        Err(e) => Err(message(e)),
    }
}

fn connect(addr: SocketAddr, timeout: Timeout, cancel: &AtomicBool) -> Result<Reply, String> {
    let family = if addr.is_ipv4() {
        AddressFamily::INET
    } else {
        AddressFamily::INET6
    };
    let socket = TcpStream::from(net::socket(family, SocketType::STREAM, None).map_err(message)?);
    #[cfg(unix)]
    rustix::io::fcntl_setfd(&socket, rustix::io::FdFlags::CLOEXEC).map_err(message)?;
    socket.set_nonblocking(true).map_err(message)?;
    match net::connect(&socket, &addr) {
        Ok(()) => {}
        Err(rustix::io::Errno::INPROGRESS | rustix::io::Errno::WOULDBLOCK) => loop {
            check(cancel)?;
            if ready(&socket, PollFlags::OUT, timeout.tick()?)? {
                if let Some(e) = socket.take_error().map_err(message)? {
                    return Err(message(e));
                }
                break;
            }
        },
        Err(e) => return Err(message(e)),
    }
    Stream::from_socket(socket)
}

fn retryable(e: &io::Error) -> bool {
    matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted)
}

fn transfer(
    stream: &Stream,
    closed: &AtomicBool,
    flags: PollFlags,
    cancel: &AtomicBool,
    mut op: impl FnMut(&TcpStream) -> io::Result<usize>,
) -> Result<usize, String> {
    loop {
        check(cancel)?;
        if closed.load(Ordering::Acquire) {
            return Err("flow closed".into());
        }
        match op(&stream.0.socket) {
            Ok(n) => return Ok(n),
            Err(e) if retryable(&e) => {
                ready(&stream.0.socket, flags, TICK)?;
            }
            Err(e) => return Err(message(e)),
        }
    }
}

fn options() -> OpenOptions {
    let mut opts = OpenOptions::new();
    #[cfg(unix)]
    {
        use cap_std::fs::OpenOptionsExt;
        opts.custom_flags(rustix::fs::OFlags::NONBLOCK.bits() as i32);
    }
    opts
}

impl Job {
    /// Run off-thread, in submission order per stream direction. The callback
    /// never runs inline and may be discarded on cancellation.
    pub fn submit(
        self,
        cancel: Arc<AtomicBool>,
        done: impl FnOnce(Result<Reply, String>) + Send + 'static,
    ) -> Result<(), String> {
        let queue = match &self {
            Self::Read(stream, _) => Some(stream.0.reads.clone()),
            Self::Write(stream, _) => Some(stream.0.writes.clone()),
            _ => None,
        };
        let task = move || {
            let result = self.run(&cancel);
            if !cancel.load(Ordering::Acquire) {
                done(result);
            }
        };
        match queue {
            Some(queue) => queue.submit(Box::new(task)),
            None => std::thread::Builder::new()
                .spawn(task)
                .map(drop)
                .map_err(message),
        }
    }

    pub fn run(self, cancel: &AtomicBool) -> Result<Reply, String> {
        check(cancel)?;
        match self {
            Self::Subdir(fs, path) => {
                let dir = fs.relative(&path)?.open_dir(path).map_err(message)?;
                Ok(Reply::Fs(Fs(Ok(Arc::new(dir)))))
            }
            Self::FsRead(fs, path, limit) => {
                let dir = fs.relative(&path)?;
                if limit < 0 {
                    return Err("negative byte count".into());
                }
                let mut file = dir.open_with(path, options().read(true)).map_err(message)?;
                let mut bytes = Vec::new();
                let mut buf = [0; CHUNK];
                loop {
                    check(cancel)?;
                    let left = limit as u64 - bytes.len() as u64;
                    let size = (left + 1).min(CHUNK as u64) as usize;
                    let n = match file.read(&mut buf[..size]) {
                        Ok(0) => return Ok(Reply::Bytes(bytes)),
                        Ok(n) => n,
                        Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                        Err(e) => return Err(message(e)),
                    };
                    if n as u64 > left {
                        return Err("input too large".into());
                    }
                    bytes.try_reserve(n).map_err(message)?;
                    bytes.extend_from_slice(&buf[..n]);
                }
            }
            Self::FsWrite(fs, path, bytes) => {
                let mut file = fs
                    .relative(&path)?
                    .open_with(path, options().write(true).create(true).truncate(true))
                    .map_err(message)?;
                for chunk in bytes.chunks(CHUNK) {
                    check(cancel)?;
                    file.write_all(chunk).map_err(message)?;
                }
                Ok(Reply::Unit)
            }
            Self::Listen(net, address) => {
                let socket = TcpListener::bind(net.address(&address, true)?).map_err(message)?;
                socket.set_nonblocking(true).map_err(message)?;
                let slot = Arc::new(Mutex::new(Some(Arc::new(socket))));
                Ok(Reply::Net(Net(Authority::Listener(slot))))
            }
            Self::Accept(net, ms) => {
                let listener = net.listener()?;
                let timeout = Timeout::new(ms)?;
                loop {
                    check(cancel)?;
                    net.listener()?;
                    if ready(&*listener, PollFlags::IN, timeout.tick()?)? {
                        match net.listener()?.accept() {
                            Ok((socket, _)) => return Stream::from_socket(socket),
                            Err(e) if retryable(&e) => continue,
                            Err(e) => return Err(message(e)),
                        }
                    }
                }
            }
            Self::Connect(net, address, ms) => {
                connect(net.address(&address, false)?, Timeout::new(ms)?, cancel)
            }
            Self::Read(stream, limit) => {
                if limit <= 0 {
                    return Err("nonpositive read limit".into());
                }
                let mut buf = vec![0; limit.min(CHUNK as i64) as usize];
                let n = transfer(
                    &stream,
                    &stream.0.read_closed,
                    PollFlags::IN,
                    cancel,
                    |mut socket| socket.read(&mut buf),
                )?;
                buf.truncate(n);
                Ok(Reply::Bytes(buf))
            }
            Self::Write(stream, bytes) => {
                let mut left = bytes.as_slice();
                loop {
                    let n = transfer(
                        &stream,
                        &stream.0.write_closed,
                        PollFlags::OUT,
                        cancel,
                        |mut socket| socket.write(left),
                    )?;
                    if n == left.len() {
                        return Ok(Reply::Unit);
                    }
                    if n == 0 {
                        return Err("failed to write whole buffer".into());
                    }
                    left = &left[n..];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_releases_the_sender_before_waiting_for_more_work() {
        let queue = Queue::default();
        let slot = Arc::downgrade(&queue.0);
        let (started, running) = mpsc::channel();
        let (resume, paused) = mpsc::channel();
        queue
            .clone()
            .submit(Box::new(move || {
                started.send(()).unwrap();
                paused.recv().unwrap();
            }))
            .unwrap();
        running.recv().unwrap();
        // Hold the worker in its callback so an idle timeout can't mask a leak.
        drop(queue);
        assert!(slot.upgrade().is_none());
        resume.send(()).unwrap();
    }

    #[test]
    fn tcp_stream_options() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        for socket in [client, server] {
            #[cfg(target_vendor = "apple")]
            net::sockopt::set_socket_nosigpipe(&socket, false).unwrap();
            let Reply::Stream(stream) = Stream::from_socket(socket).unwrap() else {
                panic!()
            };
            assert!(stream.0.socket.nodelay().unwrap());
            #[cfg(target_vendor = "apple")]
            assert!(net::sockopt::socket_nosigpipe(&stream.0.socket).unwrap());
        }
    }
}
