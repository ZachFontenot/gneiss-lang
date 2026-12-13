//! One poller, independent FIFO lanes, and no idle socket ownership.
use super::{get_or_start, message, Job, Net, Reply, Stream, CHUNK};
use mio::{event::Source, net::TcpStream, Events, Interest, Poll, Registry, Token, Waker};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{self, ErrorKind, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const WAKE: Token = Token(0);
const BATCH: usize = 64;
type Done = Box<dyn FnOnce(Result<Reply, String>) + Send>;

fn fresh() -> Result<usize, String> {
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .map_err(|_| "reactor identity exhausted".into())
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct OperationId(usize);

#[derive(Default)]
struct Cancellation {
    cancelled: AtomicBool,
    operation: OnceLock<OperationId>,
}

/// One per wait. Clones invalidate the same wait, including a completion
/// already enqueued for delivery to the scheduler.
#[derive(Clone, Default)]
pub struct CancelHandle(Arc<Cancellation>);

impl CancelHandle {
    pub(super) fn flag(&self) -> &AtomicBool {
        &self.0.cancelled
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag().load(Ordering::Acquire)
    }

    pub fn cancel(&self) {
        if !self.flag().swap(true, Ordering::AcqRel) {
            if let Some(&id) = self.0.operation.get() {
                let _ = send(Command::Cancel(id));
            }
        }
    }
}

// Each registration lasts exactly as long as its socket. No token reuse,
// even if an old event is still in the batch when the fd is recycled.
#[derive(Debug)]
pub(super) struct Registered<S: Source> {
    pub socket: S,
    token: Token,
    registry: Arc<Registry>,
}

impl<S: Source> Registered<S> {
    pub fn new(mut socket: S, interest: Interest) -> Result<Self, String> {
        let registry = get_or_start(&mut PORT.lock().unwrap(), Port::start)?
            .registry
            .clone();
        let token = Token(fresh()?);
        registry
            .register(&mut socket, token, interest)
            .map_err(message)?;
        Ok(Self {
            socket,
            token,
            registry,
        })
    }

    pub fn changed(&self, interest: Interest) {
        let _ = send(Command::Changed(self.token, interest));
    }

    fn token(&self, registry: &Arc<Registry>) -> Result<Token, String> {
        // A replacement poller cannot receive edges for an old registration.
        Arc::ptr_eq(&self.registry, registry)
            .then_some(self.token)
            .ok_or_else(|| "reactor disconnected".into())
    }
}

impl<S: Source> Drop for Registered<S> {
    fn drop(&mut self) {
        let _ = self.registry.deregister(&mut self.socket);
    }
}

enum Command {
    Submit(OperationId, Instant, Job, CancelHandle, Done),
    Cancel(OperationId),
    Changed(Token, Interest),
}

// The slot owns the only sender. Taking it under the submission lock cuts
// off all producers before we drain a failed reactor's queue.
static PORT: Mutex<Option<Port>> = Mutex::new(None);

struct Port {
    registry: Arc<Registry>,
    wake: Waker,
    tx: mpsc::Sender<Command>,
}

impl Port {
    fn start() -> io::Result<Self> {
        let poll = Poll::new()?;
        let registry = Arc::new(poll.registry().try_clone()?);
        let wake = Waker::new(poll.registry(), WAKE)?;
        let (tx, rx) = mpsc::channel();
        let owner = registry.clone();
        std::thread::Builder::new()
            .name("gneiss-reactor".into())
            .spawn(move || Reactor::default().run(poll, rx, owner))?;
        Ok(Self { registry, wake, tx })
    }

    fn notify(&self) -> Result<(), String> {
        loop {
            match self.wake.wake() {
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                result => return result.map_err(message),
            }
        }
    }
}

fn send(cmd: Command) -> Result<(), String> {
    let mut slot = PORT.lock().unwrap();
    let port = match cmd {
        Command::Submit(..) => get_or_start(&mut slot, Port::start)?,
        _ => slot.as_ref().ok_or("reactor disconnected")?,
    };
    if let Err(error) = port.tx.send(cmd) {
        *slot = None;
        drop(slot);
        return Err(message(error));
    }
    port.notify()
}

pub(super) fn submit(job: Job, cancel: CancelHandle, done: Done) -> Result<(), String> {
    let id = OperationId(fresh()?);
    cancel
        .0
        .operation
        .set(id)
        .map_err(|_| "cancel handle already used")?;
    // A wake failure can follow a successful enqueue. Invalidate that
    // request too, so it cannot later claim a replacement scheduler wait.
    send(Command::Submit(
        id,
        Instant::now(),
        job,
        cancel.clone(),
        done,
    ))
    .inspect_err(|_| cancel.cancel())
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Lane {
    Read(Token),
    Write(Token),
}

struct PendingWrite {
    bytes: Vec<u8>,
    offset: usize,
}

enum Action {
    Accept(Net),
    Connect(Stream),
    Read(Stream, usize),
    Write(Stream, PendingWrite),
}

enum Step {
    Blocked,
    Again,
    Done(Reply),
}

fn deadline(start: Instant, ms: i64) -> Result<Option<Instant>, String> {
    if ms <= 0 {
        return Err("invalid timeout".into());
    }
    // An unrepresentably distant deadline cannot expire in this process.
    Ok(start.checked_add(Duration::from_millis(ms as u64)))
}

impl Action {
    fn start(
        job: Job,
        start: Instant,
        registry: &Arc<Registry>,
    ) -> Result<(Lane, Self, Option<Instant>), String> {
        match job {
            Job::Accept(net, ms) => {
                let token = net.listener(|s| s.token(registry))??;
                Ok((Lane::Read(token), Self::Accept(net), deadline(start, ms)?))
            }
            Job::Connect(net, address, ms) => {
                let addr = net.address(&address, false)?;
                let at = deadline(start, ms)?;
                let socket = loop {
                    if at.is_some_and(|at| Instant::now() >= at) {
                        return Err("timed out".into());
                    }
                    match TcpStream::connect(addr) {
                        Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                        result => break result.map_err(message)?,
                    }
                };
                let stream = Stream::from_socket(socket)?;
                Ok((
                    Lane::Write(stream.0.registration.token),
                    Self::Connect(stream),
                    at,
                ))
            }
            Job::Read(stream, limit) => {
                if limit <= 0 {
                    return Err("nonpositive read limit".into());
                }
                let size = limit.min(CHUNK as i64) as usize;
                Ok((
                    Lane::Read(stream.0.registration.token(registry)?),
                    Self::Read(stream, size),
                    None,
                ))
            }
            Job::Write(stream, bytes) => Ok((
                Lane::Write(stream.0.registration.token(registry)?),
                Self::Write(stream, PendingWrite { bytes, offset: 0 }),
                None,
            )),
            _ => unreachable!(),
        }
    }

    fn step(&mut self, buf: &mut [u8; CHUNK]) -> Result<Step, String> {
        let result = match self {
            Self::Accept(net) => match net.listener(|s| s.socket.accept())? {
                Ok((socket, _)) => {
                    return Stream::from_socket(socket)
                        .map(Reply::Stream)
                        .map(Step::Done)
                }
                Err(e) => Err(e),
            },
            Self::Connect(stream) => {
                let socket = &stream.0.registration.socket;
                match socket.take_error() {
                    Ok(Some(e)) => return Err(message(e)),
                    Err(e) => Err(e),
                    Ok(None) => match socket.peer_addr() {
                        Ok(_) => Ok(Step::Done(Reply::Stream(stream.clone()))),
                        Err(e)
                            if e.kind() == ErrorKind::NotConnected
                                || e.raw_os_error()
                                    == Some(rustix::io::Errno::INPROGRESS.raw_os_error()) =>
                        {
                            Ok(Step::Blocked)
                        }
                        Err(e) => Err(e),
                    },
                }
            }
            Self::Read(stream, size) => {
                if stream.0.read_closed.load(Ordering::Acquire) {
                    return Err("flow closed".into());
                }
                (&stream.0.registration.socket)
                    .read(&mut buf[..*size])
                    .map(|n| Step::Done(Reply::Bytes(buf[..n].to_vec())))
            }
            Self::Write(stream, pending) => {
                if stream.0.write_closed.load(Ordering::Acquire) {
                    return Err("flow closed".into());
                }
                let left = &pending.bytes[pending.offset..];
                match (&stream.0.registration.socket).write(&left[..left.len().min(64 * 1024)]) {
                    Ok(n) if n == left.len() => Ok(Step::Done(Reply::Unit)),
                    Ok(0) => return Err("failed to write whole buffer".into()),
                    Ok(n) => {
                        pending.offset += n;
                        Ok(Step::Again)
                    }
                    Err(e) => Err(e),
                }
            }
        };
        match result {
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(Step::Blocked),
            Err(e) if e.kind() == ErrorKind::Interrupted => Ok(Step::Again),
            other => other.map_err(message),
        }
    }
}

struct Pending {
    lane: Lane,
    action: Action,
    deadline: Option<Instant>,
    cancel: CancelHandle,
    done: Done,
}

#[derive(Default)]
struct Queue {
    fifo: VecDeque<OperationId>,
    scheduled: bool,
}

#[derive(Default)]
struct Reactor {
    jobs: BTreeMap<OperationId, Pending>,
    deadlines: BTreeSet<(Instant, OperationId)>,
    lanes: BTreeMap<Lane, Queue>,
    ready: VecDeque<Lane>,
}

impl Reactor {
    fn schedule(&mut self, lane: Lane) {
        if let Some(q) = self.lanes.get_mut(&lane) {
            if !q.scheduled {
                q.scheduled = true;
                self.ready.push_back(lane);
            }
        }
    }

    fn changed(&mut self, token: Token, interest: Interest) {
        if interest.is_readable() {
            self.schedule(Lane::Read(token));
        }
        if interest.is_writable() {
            self.schedule(Lane::Write(token));
        }
    }

    fn command(&mut self, cmd: Command, registry: &Arc<Registry>) {
        match cmd {
            Command::Changed(token, interest) => self.changed(token, interest),
            Command::Cancel(id) => self.finish(id, None),
            Command::Submit(id, start, job, cancel, done) => {
                if cancel.is_cancelled() {
                    return;
                }
                let (lane, action, deadline) = match Action::start(job, start, registry) {
                    Ok(request) => request,
                    Err(e) => {
                        if !cancel.is_cancelled() {
                            done(Err(e));
                        }
                        return;
                    }
                };
                if let Some(at) = deadline {
                    self.deadlines.insert((at, id));
                }
                let connect = matches!(action, Action::Connect(_));
                self.jobs.insert(
                    id,
                    Pending {
                        lane,
                        action,
                        deadline,
                        cancel,
                        done,
                    },
                );
                let q = self.lanes.entry(lane).or_default();
                q.fifo.push_back(id);
                // A connect registers here on this thread, so its first
                // writable edge is still pending. Other edges may be old.
                if !connect && q.fifo.len() == 1 {
                    self.schedule(lane);
                }
            }
        }
    }

    fn finish(&mut self, id: OperationId, reply: Option<Result<Reply, String>>) {
        let Some(job) = self.jobs.remove(&id) else {
            return;
        };
        if let Some(at) = job.deadline {
            self.deadlines.remove(&(at, id));
        }
        let q = self.lanes.get_mut(&job.lane).unwrap();
        let head = q.fifo.front() == Some(&id);
        if head {
            q.fifo.pop_front();
        } else {
            q.fifo.retain(|&other| other != id);
        }
        if q.fifo.is_empty() {
            self.lanes.remove(&job.lane);
        } else if head {
            self.schedule(job.lane);
        }
        drop(job.action);
        if let Some(reply) = reply {
            if !job.cancel.is_cancelled() {
                (job.done)(reply);
            }
        }
    }

    fn drive(&mut self, lane: Lane, buf: &mut [u8; CHUNK]) {
        let Some(q) = self.lanes.get_mut(&lane) else {
            return;
        };
        q.scheduled = false;
        let id = q.fifo[0];
        let job = self.jobs.get_mut(&id).unwrap();
        if job.cancel.is_cancelled() {
            self.finish(id, None);
        } else if job.deadline.is_some_and(|at| at <= Instant::now()) {
            self.finish(id, Some(Err("timed out".into())));
        } else {
            match job.action.step(buf) {
                Ok(Step::Blocked) => {}
                Ok(Step::Again) => self.schedule(lane),
                Ok(Step::Done(reply)) => self.finish(id, Some(Ok(reply))),
                Err(e) => self.finish(id, Some(Err(e))),
            }
        }
    }

    fn fail(self, slot: &Mutex<Option<Port>>, rx: mpsc::Receiver<Command>, error: String) {
        slot.lock().unwrap().take();
        for cmd in rx {
            if let Command::Submit(_, _, _, cancel, done) = cmd {
                if !cancel.is_cancelled() {
                    done(Err(error.clone()));
                }
            }
        }
        for job in self.jobs.into_values() {
            if !job.cancel.is_cancelled() {
                (job.done)(Err(error.clone()));
            }
        }
    }

    fn run(mut self, mut poll: Poll, rx: mpsc::Receiver<Command>, registry: Arc<Registry>) {
        let mut events = Events::with_capacity(512);
        let mut buf = [0; CHUNK];
        loop {
            // Bound both producers and consumers. A yielded lane stays
            // runnable until WouldBlock; never depend on a second edge.
            let mut commands = 0;
            for cmd in rx.try_iter().take(BATCH) {
                self.command(cmd, &registry);
                commands += 1;
            }
            for _ in 0..BATCH {
                let Some(&(at, id)) = self.deadlines.first() else {
                    break;
                };
                if at > Instant::now() {
                    break;
                }
                self.finish(id, Some(Err("timed out".into())));
            }
            for _ in 0..BATCH {
                let Some(lane) = self.ready.pop_front() else {
                    break;
                };
                self.drive(lane, &mut buf);
            }
            let timeout = if commands == BATCH || !self.ready.is_empty() {
                Some(Duration::ZERO)
            } else {
                self.deadlines
                    .first()
                    .map(|(at, _)| at.saturating_duration_since(Instant::now()))
            };
            match poll.poll(&mut events, timeout) {
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    return self.fail(&PORT, rx, message(e));
                }
                Ok(()) => {}
            }
            for event in &events {
                if event.token() != WAKE {
                    // HUP/error can accompany data. Let the syscall decide EOF.
                    if event.is_readable() || event.is_read_closed() || event.is_error() {
                        self.schedule(Lane::Read(event.token()));
                    }
                    if event.is_writable() || event.is_write_closed() || event.is_error() {
                        self.schedule(Lane::Write(event.token()));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_close_only_schedules_its_lane() {
        let token = Token(1);
        for (interest, expected) in [
            (Interest::READABLE, Lane::Read(token)),
            (Interest::WRITABLE, Lane::Write(token)),
        ] {
            let mut reactor = Reactor::default();
            reactor.lanes.entry(Lane::Read(token)).or_default();
            reactor.lanes.entry(Lane::Write(token)).or_default();
            reactor.changed(token, interest);
            assert_eq!(reactor.ready.len(), 1);
            assert!(reactor.ready[0] == expected);
        }
    }

    #[test]
    fn fatal_poll_disconnects_and_fails_active_and_queued_submissions() {
        let poll = Poll::new().unwrap();
        let registry = Arc::new(poll.registry().try_clone().unwrap());
        let (tx, rx) = mpsc::channel();
        let port = Port {
            registry: registry.clone(),
            wake: Waker::new(poll.registry(), WAKE).unwrap(),
            tx,
        };
        let listener = Registered {
            socket: mio::net::TcpListener::bind("127.0.0.1:0".parse().unwrap()).unwrap(),
            token: Token(1),
            registry: registry.clone(),
        };
        let net = Net(crate::Authority::Listener(Arc::new(Mutex::new(Some(
            listener,
        )))));
        let (done, replies) = mpsc::channel();
        for n in 0..=BATCH {
            let done = done.clone();
            port.tx
                .send(Command::Submit(
                    OperationId(n),
                    Instant::now(),
                    Job::Accept(net.clone(), 1000),
                    CancelHandle::default(),
                    Box::new(move |reply| done.send((n, reply)).unwrap()),
                ))
                .unwrap();
        }
        let slot = Mutex::new(Some(port));
        let mut reactor = Reactor::default();
        for cmd in rx.try_iter().take(BATCH) {
            reactor.command(cmd, &registry);
        }
        assert_eq!(reactor.jobs.len(), BATCH);
        reactor.fail(&slot, rx, "poll failed".into());
        assert!(slot.lock().unwrap().is_none());
        let mut seen = BTreeSet::new();
        for (n, reply) in replies.try_iter() {
            assert_eq!(reply.unwrap_err(), "poll failed");
            assert!(seen.insert(n));
        }
        assert_eq!(seen.len(), BATCH + 1);
        let replacement = Arc::new(Poll::new().unwrap().registry().try_clone().unwrap());
        assert_eq!(
            net.listener(|s| s.token(&replacement))
                .unwrap()
                .unwrap_err(),
            "reactor disconnected"
        );
    }
}
