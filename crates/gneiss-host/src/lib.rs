#![forbid(unsafe_code)]
//! Owned process authorities. Run jobs off the scheduler; dropping the last
//! handle (including in-flight jobs) releases the underlying resource.

use cap_std::fs::{Dir, OpenOptions};
use mio::{
    net::{TcpListener, TcpStream},
    Interest,
};
use reactor::Registered;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr};
use std::path::{Component, Path};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};

mod framing;
mod reactor;
pub use framing::{ReadBuffer, ReadStep};
pub use reactor::CancelHandle;
const CHUNK: usize = 16 * 1024;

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
    Listener(Arc<Mutex<Option<Registered<TcpListener>>>>),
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

    fn slot(&self) -> Result<std::sync::MutexGuard<'_, Option<Registered<TcpListener>>>, String> {
        match &self.0 {
            Authority::Denied => Err("network denied".into()),
            Authority::Grant => Err("expected listener".into()),
            Authority::Listener(slot) => Ok(slot.lock().unwrap()),
        }
    }

    fn listener<T>(&self, f: impl FnOnce(&Registered<TcpListener>) -> T) -> Result<T, String> {
        self.slot()?
            .as_ref()
            .map(f)
            .ok_or_else(|| "listener closed".into())
    }

    pub fn local_addr(&self) -> Result<String, String> {
        Ok(self
            .listener(|s| s.socket.local_addr())?
            .map_err(message)?
            .to_string())
    }

    pub fn close(&self) -> Result<(), String> {
        if let Some(listener) = self.slot()?.take() {
            listener.changed();
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Stream(Arc<Connection>);

#[derive(Debug)]
struct Connection {
    registration: Registered<TcpStream>,
    read_closed: AtomicBool,
    write_closed: AtomicBool,
}

type Task = Box<dyn FnOnce() + Send>;

fn blocking(task: Task) -> Result<(), String> {
    static POOL: OnceLock<Result<mpsc::Sender<Task>, String>> = OnceLock::new();
    let sender = POOL
        .get_or_init(|| {
            let (tx, rx) = mpsc::channel::<Task>();
            let rx = Arc::new(Mutex::new(rx));
            for _ in 0..4 {
                let rx = rx.clone();
                std::thread::Builder::new()
                    .name("gneiss-blocking".into())
                    .spawn(move || loop {
                        let task = rx.lock().unwrap().recv();
                        let Ok(task) = task else { break };
                        task();
                    })
                    .map_err(message)?;
            }
            Ok(tx)
        })
        .as_ref()
        .map_err(Clone::clone)?;
    sender.send(task).map_err(message)
}

impl Stream {
    fn from_socket(socket: TcpStream) -> Result<Self, String> {
        // TcpStream::write already uses MSG_NOSIGNAL on Linux.
        #[cfg(target_vendor = "apple")]
        rustix::net::sockopt::set_socket_nosigpipe(&socket, true).map_err(message)?;
        socket.set_nodelay(true).map_err(message)?;
        Ok(Self(Arc::new(Connection {
            registration: Registered::new(socket, Interest::READABLE | Interest::WRITABLE)?,
            read_closed: AtomicBool::new(false),
            write_closed: AtomicBool::new(false),
        })))
    }

    pub fn close_read(&self) -> Result<(), String> {
        self.close(&self.0.read_closed, Shutdown::Read)
    }

    pub fn close_write(&self) -> Result<(), String> {
        self.close(&self.0.write_closed, Shutdown::Write)
    }

    fn close(&self, closed: &AtomicBool, how: Shutdown) -> Result<(), String> {
        if !closed.swap(true, Ordering::AcqRel) {
            self.0.registration.changed();
            match self.0.registration.socket.shutdown(how) {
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
    /// never runs inline and may be discarded on cancellation. Use a fresh
    /// handle per job. Network callbacks must only enqueue their result.
    pub fn submit(
        self,
        cancel: CancelHandle,
        done: impl FnOnce(Result<Reply, String>) + Send + 'static,
    ) -> Result<(), String> {
        match self {
            Self::Subdir(..) | Self::FsRead(..) | Self::FsWrite(..) | Self::Listen(..) => {
                blocking(Box::new(move || {
                    let result = self.blocking(cancel.flag());
                    if !cancel.is_cancelled() {
                        done(result);
                    }
                }))
            }
            _ => reactor::submit(self, cancel, Box::new(done)),
        }
    }

    /// Synchronous convenience for callers with a preflight cancellation
    /// flag. Use `submit` for waits that can be cancelled in flight.
    pub fn run(self, cancel: &AtomicBool) -> Result<Reply, String> {
        check(cancel)?;
        let (tx, rx) = mpsc::channel();
        self.submit(CancelHandle::default(), move |result| {
            let _ = tx.send(result);
        })?;
        rx.recv().map_err(message)?
    }

    fn blocking(self, cancel: &AtomicBool) -> Result<Reply, String> {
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
                let slot = Arc::new(Mutex::new(Some(Registered::new(
                    socket,
                    Interest::READABLE,
                )?)));
                Ok(Reply::Net(Net(Authority::Listener(slot))))
            }
            _ => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tcp_stream_options() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        for socket in [client, server] {
            #[cfg(target_vendor = "apple")]
            rustix::net::sockopt::set_socket_nosigpipe(&socket, false).unwrap();
            socket.set_nonblocking(true).unwrap();
            let stream = Stream::from_socket(TcpStream::from_std(socket)).unwrap();
            assert!(stream.0.registration.socket.nodelay().unwrap());
            #[cfg(target_vendor = "apple")]
            assert!(rustix::net::sockopt::socket_nosigpipe(&stream.0.registration.socket).unwrap());
        }
    }
}
