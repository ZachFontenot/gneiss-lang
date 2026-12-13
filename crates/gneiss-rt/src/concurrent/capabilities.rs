use super::*;
use gneiss_host::{
    CancelHandle, Fs, Job as HostJob, Net, ReadBuffer, ReadStep, Reply as HostReply, Stream,
};
use std::io::{self, Read, Write};
use std::sync::OnceLock;

fn string(v: RtVal) -> String {
    let Body::String(s) = body(&v) else {
        unreachable!()
    };
    s.clone()
}

enum Clock {
    Live(Instant),
    Mock(i64),
}
impl Clock {
    fn now(&self) -> i64 {
        match self {
            Self::Live(start) => start.elapsed().as_millis() as i64,
            Self::Mock(now) => *now,
        }
    }
}
#[derive(Default)]
struct Flow {
    reader: Option<ReadBuffer>,
    data: Option<Vec<u8>>,
    stream: Option<Stream>,
    offset: usize,
    closed: bool,
}
pub(super) enum Timer {
    Live(Instant, Id),
    Mock(Id, i64, Id),
}
enum Work {
    Cwd(Arc<OnceLock<Fs>>),
    Read(usize),
    Write(Vec<u8>),
}
struct Job {
    key: Id,
    work: Work,
    cancelled: CancelHandle,
    pool: std::sync::Weak<Pool>,
}
impl Work {
    fn run(self) -> io::Result<HostReply> {
        match self {
            Self::Cwd(root) => Ok(HostReply::Fs(root.get_or_init(Fs::cwd).clone())),
            Self::Read(limit) => {
                let mut buf = vec![0; limit.min(8192)];
                let n = io::stdin().read(&mut buf)?;
                buf.truncate(n);
                Ok(HostReply::Bytes(buf))
            }
            Self::Write(bytes) => {
                let mut out = io::stdout().lock();
                out.write_all(&bytes)?;
                out.flush()?;
                Ok(HostReply::Unit)
            }
        }
    }
}
// Claim the wait before allocating native values. A detached host call
// never owns a stack, native handle or strong pool reference.
fn complete(
    pool: std::sync::Weak<Pool>,
    key: Id,
    cancelled: &CancelHandle,
    reply: Result<HostReply, String>,
    cwd: bool,
) {
    let Some(pool) = pool.upgrade() else { return };
    let mut s = pool.state.lock().unwrap();
    // A closed/cancelled wait may already have been replaced on this task.
    if !cancelled.is_cancelled() && s.caps.io.remove(&key).is_some() {
        let reply = if let Some(source) = s.caps.readers.remove(&key) {
            let buffer = s.caps.reader(source);
            let step = match reply {
                Ok(HostReply::Bytes(bytes)) => buffer.refill(bytes),
                Err(error) => {
                    buffer.cancel();
                    ReadStep::Done(Err(error))
                }
                _ => unreachable!(),
            };
            let Some(value) = s.drive_read(&pool, key, source, step) else {
                return;
            };
            Ok(value)
        } else {
            match reply {
                Ok(HostReply::Fs(fs)) if cwd => s.live_env(fs),
                other => s.host_reply(other),
            }
        };
        s.wake(key, reply);
    }
}

// Separate ordered adapters: a blocked read must not hold up output.
fn adapter() -> mpsc::Sender<Job> {
    let (tx, rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        for job in rx {
            if job.cancelled.is_cancelled() {
                continue;
            }
            let cwd = matches!(job.work, Work::Cwd(_));
            let reply = job.work.run().map_err(|e| e.to_string());
            complete(job.pool, job.key, &job.cancelled, reply, cwd);
        }
    });
    tx
}

#[derive(Default)]
pub(super) struct Capabilities {
    cwd: Arc<OnceLock<Fs>>,
    fs: BTreeMap<Id, Fs>,
    net: BTreeMap<Id, Net>,
    clocks: BTreeMap<Id, Clock>,
    live: BTreeMap<(Instant, Id), Id>,
    virtual_time: BTreeMap<Id, BTreeMap<(i64, Id), Id>>,
    flows: BTreeMap<Id, Flow>,
    io: BTreeMap<Id, CancelHandle>,
    readers: BTreeMap<Id, Id>,
    input: Option<mpsc::Sender<Job>>,
    output: Option<mpsc::Sender<Job>>,
}
impl Capabilities {
    // The suspended operation retains its source until it resumes.
    fn reader(&mut self, source: Id) -> &mut ReadBuffer {
        self.flows
            .get_mut(&source)
            .unwrap()
            .reader
            .as_mut()
            .unwrap()
    }
    pub(super) fn remove(&mut self, key: Id) {
        self.fs.remove(&key);
        self.net.remove(&key);
        self.flows.remove(&key);
        self.clocks.remove(&key);
    }
    pub(super) fn pending(&self) -> bool {
        !self.live.is_empty() || !self.virtual_time.is_empty() || !self.io.is_empty()
    }
    pub(super) fn cancel_io(&mut self, key: Id) {
        self.io.remove(&key).unwrap().cancel();
        if let Some(source) = self.readers.remove(&key) {
            self.reader(source).cancel();
        }
    }
    pub(super) fn delay(&self) -> Duration {
        self.live
            .first_key_value()
            .map_or(Duration::MAX, |(&(at, _), _)| {
                at.saturating_duration_since(Instant::now())
            })
    }
    fn schedule(
        &mut self,
        key: Id,
        clock: Id,
        ticket: Id,
        delay: i64,
    ) -> Result<Timer, &'static str> {
        let c = &self.clocks[&clock];
        let at = c.now().checked_add(delay).ok_or("Int overflow")?;
        match c {
            Clock::Live(origin) => {
                let deadline = origin
                    .checked_add(Duration::from_millis(at as u64))
                    .ok_or("Int overflow")?;
                self.live.insert((deadline, ticket), key);
                Ok(Timer::Live(deadline, ticket))
            }
            Clock::Mock(_) => {
                self.virtual_time
                    .entry(clock)
                    .or_default()
                    .insert((at, ticket), key);
                Ok(Timer::Mock(clock, at, ticket))
            }
        }
    }
}

#[cfg(test)]
#[test]
fn last_native_listener_owner_releases_bound_port() {
    let _guard = STATS_LOCK.lock().unwrap();
    let job = HostJob::Listen(Net::live(), "127.0.0.1:0".into());
    let HostReply::Net(listener) = job.run(&AtomicBool::new(false)).unwrap() else {
        panic!("expected listener");
    };
    let addr = listener.local_addr().unwrap();
    let mut caps = Capabilities::default();
    let (release, dropped) = mpsc::channel();
    let handle = Owned(alloc(Body::Handle(Handle(1, release))));
    caps.net.insert(id(handle.0), listener);
    let alias = handle.clone();
    drop(handle);
    assert_eq!(dropped.try_recv(), Err(mpsc::TryRecvError::Empty));
    assert_eq!(caps.net[&id(alias.0)].local_addr().unwrap(), addr);
    drop(alias);
    caps.remove(dropped.try_recv().unwrap());
    std::net::TcpListener::bind(addr).expect("last native owner releases listener");
}

// Only the delivery thread may contend for pool.state on behalf of the
// network reactor. Keep the wait identity until after acquiring that lock.
struct Completion {
    pool: std::sync::Weak<Pool>,
    key: Id,
    token: CancelHandle,
    reply: Result<HostReply, String>,
}

fn inbox() -> &'static mpsc::Sender<Completion> {
    static TX: OnceLock<mpsc::Sender<Completion>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Completion>();
        thread::spawn(move || {
            for c in rx {
                complete(c.pool, c.key, &c.token, c.reply, false);
            }
        });
        tx
    })
}

impl State {
    fn fs(&mut self, fs: Fs) -> Reply {
        let k = self.fresh()?;
        self.caps.fs.insert(k, fs);
        Ok(self.handle(k))
    }
    fn net(&mut self, net: Net) -> Reply {
        let k = self.fresh()?;
        self.caps.net.insert(k, net);
        Ok(self.handle(k))
    }
    fn env(&mut self, clock: Owned, fs: Fs, net: Net, src: Owned, sink: Owned) -> Reply {
        let fs = self.fs(fs)?;
        let net = self.net(net)?;
        Ok(Owned(adt(
            0,
            vec![clock.take(), fs.take(), net.take(), src.take(), sink.take()],
        )))
    }
    fn live_env(&mut self, fs: Fs) -> Reply {
        let k = self.fresh()?;
        self.caps.clocks.insert(k, Clock::Live(Instant::now()));
        let src = self.flow(Flow {
            reader: Some(ReadBuffer::default()),
            ..Default::default()
        })?;
        let sink = self.flow(Flow::default())?;
        self.env(self.handle(k), fs, Net::live(), src, sink)
    }
    fn host_reply(&mut self, reply: Result<HostReply, String>) -> Reply {
        let value = match reply {
            Err(e) => return Ok(Owned(result(Err(e)))),
            Ok(HostReply::Unit) => encode_unit(),
            Ok(HostReply::Bytes(b)) => encode_bytes(b),
            Ok(HostReply::Fs(fs)) => self.fs(fs)?.take(),
            Ok(HostReply::Net(net)) => self.net(net)?.take(),
            Ok(HostReply::Stream(stream)) => {
                let endpoint = |s| Flow {
                    stream: Some(s),
                    ..Default::default()
                };
                let src = self.flow(Flow {
                    reader: Some(ReadBuffer::default()),
                    ..endpoint(stream.clone())
                })?;
                let sink = self.flow(endpoint(stream))?;
                adt(0, vec![src.take(), sink.take()])
            }
        };
        Ok(Owned(result(Ok(value))))
    }
    fn submit(&mut self, pool: &Arc<Pool>, key: Id, job: HostJob) -> Option<Owned> {
        let pool = Arc::downgrade(pool);
        let cancelled = CancelHandle::default();
        let token = cancelled.clone();
        let tx = inbox();
        let submitted = job.submit(cancelled.clone(), move |reply| {
            let _ = tx.send(Completion {
                pool,
                key,
                token,
                reply,
            });
        });
        if let Err(e) = submitted {
            return Some(Owned(result(Err(e))));
        }
        self.caps.io.insert(key, cancelled);
        self.task(key).wait = Some(Wait::Io);
        None
    }
    fn stdio(&mut self, pool: &Arc<Pool>, key: Id, work: Work) {
        let cancelled = CancelHandle::default();
        self.caps.io.insert(key, cancelled.clone());
        let port = match work {
            Work::Write(_) => &mut self.caps.output,
            _ => &mut self.caps.input,
        };
        port.get_or_insert_with(adapter)
            .send(Job {
                key,
                work,
                cancelled,
                pool: Arc::downgrade(pool),
            })
            .unwrap();
        self.task(key).wait = Some(Wait::Io);
    }
    fn notify_poller(&mut self) {
        if let Some(w) = self.poller {
            self.notify_worker(w);
        }
    }
    fn publish_live_timers(&self) {
        self.signals
            .has_live_timers
            .store(!self.caps.live.is_empty(), Relaxed);
    }
    pub(super) fn cancel_timer(&mut self, timer: Timer) {
        match timer {
            Timer::Live(at, ticket) => {
                self.caps.live.remove(&(at, ticket));
                self.publish_live_timers();
            }
            Timer::Mock(clock, at, ticket) => {
                let q = self.caps.virtual_time.get_mut(&clock).unwrap();
                q.remove(&(at, ticket));
                if q.is_empty() {
                    self.caps.virtual_time.remove(&clock);
                }
            }
        }
    }
    pub(super) fn timers(&mut self, idle: bool) {
        let mut ready = vec![];
        let caps = &mut self.caps;
        let now = Instant::now();
        while caps
            .live
            .first_key_value()
            .is_some_and(|(&(at, _), _)| at <= now)
        {
            let ((_, ticket), key) = caps.live.pop_first().unwrap();
            ready.push((ticket, key));
        }
        if idle && ready.is_empty() && !caps.virtual_time.is_empty() {
            // Independent origins, shared elapsed delay. Only clocks with
            // a pending timer advance. Never scan the full set of sleepers.
            let delta = caps
                .virtual_time
                .iter()
                .map(|(clock, q)| {
                    let (&(at, _), _) = q.first_key_value().unwrap();
                    at - caps.clocks[clock].now()
                })
                .min()
                .unwrap();
            caps.virtual_time.retain(|clock, q| {
                let Clock::Mock(now) = caps.clocks.get_mut(clock).unwrap() else {
                    unreachable!()
                };
                *now += delta;
                while q.first_key_value().is_some_and(|(&(at, _), _)| at <= *now) {
                    let ((_, ticket), key) = q.pop_first().unwrap();
                    ready.push((ticket, key));
                }
                !q.is_empty()
            });
        }
        if !ready.is_empty() {
            self.publish_live_timers();
        }
        ready.sort_unstable();
        for (_, key) in ready {
            self.wake(key, Ok(unit()));
        }
    }
    fn flow(&mut self, flow: Flow) -> Reply {
        let key = self.fresh()?;
        self.caps.flows.insert(key, flow);
        Ok(self.handle(key))
    }
    fn drive_read(
        &mut self,
        pool: &Arc<Pool>,
        key: Id,
        source: Id,
        step: ReadStep,
    ) -> Option<Owned> {
        let n = match step {
            ReadStep::Done(bytes) => return Some(Owned(result(bytes.map(encode_bytes)))),
            ReadStep::Refill(n) => n,
        };
        if let Some(stream) = &self.caps.flows[&source].stream {
            let job = HostJob::Read(stream.clone(), n as i64);
            if let Some(error) = self.submit(pool, key, job) {
                self.caps.reader(source).cancel();
                return Some(error);
            }
        } else {
            self.stdio(pool, key, Work::Read(n));
        }
        self.caps.readers.insert(key, source);
        None
    }
    pub(super) fn capability(
        &mut self,
        pool: &Arc<Pool>,
        key: Id,
        req: Request,
    ) -> Result<Option<Owned>, &'static str> {
        let value = match req.op {
            Op::Env(_) => {
                // No stdin request is possible until the first env is ready.
                // Concurrent first requests queue behind the same capture.
                let Some(fs) = self.caps.cwd.get() else {
                    self.stdio(pool, key, Work::Cwd(self.caps.cwd.clone()));
                    return Ok(None);
                };
                self.live_env(fs.clone())?
            }
            Op::MockEnv(c, src, sink) => self.env(
                Owned(dup(c)),
                Fs::denied(),
                Net::denied(),
                Owned(dup(src)),
                Owned(dup(sink)),
            )?,
            Op::NetLocalAddr(net) => Owned(result(
                self.caps.net[&id(net)].local_addr().map(encode_string),
            )),
            Op::NetClose(net) => Owned(result(
                self.caps.net[&id(net)].close().map(|()| encode_unit()),
            )),
            Op::FsSubdir(fs, path) => {
                let job = HostJob::Subdir(self.caps.fs[&id(fs)].clone(), string(path));
                return Ok(self.submit(pool, key, job));
            }
            Op::FsRead(fs, path, n) => {
                let job = HostJob::FsRead(self.caps.fs[&id(fs)].clone(), string(path), int(n));
                return Ok(self.submit(pool, key, job));
            }
            Op::FsWrite(fs, path, b) => {
                let job = HostJob::FsWrite(
                    self.caps.fs[&id(fs)].clone(),
                    string(path),
                    bytes(&b).to_vec(),
                );
                return Ok(self.submit(pool, key, job));
            }
            Op::NetListen(net, addr) => {
                let job = HostJob::Listen(self.caps.net[&id(net)].clone(), string(addr));
                return Ok(self.submit(pool, key, job));
            }
            Op::NetAccept(net, ms) => {
                let job = HostJob::Accept(self.caps.net[&id(net)].clone(), int(ms));
                return Ok(self.submit(pool, key, job));
            }
            Op::NetConnect(net, addr, ms) => {
                let job = HostJob::Connect(self.caps.net[&id(net)].clone(), string(addr), int(ms));
                return Ok(self.submit(pool, key, job));
            }
            Op::Clock(n) => {
                let start = int(n);
                if start < 0 {
                    return Err("negative clock start");
                }
                let k = self.fresh()?;
                self.caps.clocks.insert(k, Clock::Mock(start));
                self.handle(k)
            }
            Op::Now(c) => Owned(encode_int(self.caps.clocks[&id(c)].now())),
            Op::Sleep(c, n) => {
                let delay = int(n);
                if delay < 0 {
                    return Err("negative sleep duration");
                }
                if delay == 0 {
                    self.wake(key, Ok(unit()));
                } else {
                    // The parked request retains its clock until resume.
                    let ticket = self.fresh()?;
                    let timer = self.caps.schedule(key, id(c), ticket, delay)?;
                    if let Timer::Live(at, _) = timer {
                        self.publish_live_timers();
                        if self.caps.live.first_key_value().unwrap().0 == &(at, ticket) {
                            self.notify_poller();
                        }
                    }
                    self.task(key).wait = Some(Wait::Timer(timer));
                }
                return Ok(None);
            }
            Op::Source(b) => self.flow(Flow {
                reader: Some(ReadBuffer::default()),
                data: Some(bytes(&b).to_vec()),
                ..Default::default()
            })?,
            Op::Sink(u) => {
                debug_assert_eq!(u, encode_unit());
                self.flow(Flow {
                    data: Some(vec![]),
                    ..Default::default()
                })?
            }
            Op::Contents(f) => Owned(encode_bytes(
                self.caps.flows[&id(f)]
                    .data
                    .as_deref()
                    .ok_or("expected mock sink")?,
            )),
            Op::CloseSource(f) | Op::CloseSink(f) => {
                if let Some((&key, _)) = self
                    .caps
                    .readers
                    .iter()
                    .find(|(_, source)| **source == id(f))
                {
                    self.caps.cancel_io(key);
                    self.wake(key, Ok(Owned(result(Err("flow closed".into())))));
                }
                let flow = self.caps.flows.get_mut(&id(f)).unwrap();
                flow.reader = flow.reader.as_ref().map(|_| ReadBuffer::default());
                flow.closed = true;
                let closed = match flow.stream.take() {
                    Some(s) if matches!(req.op, Op::CloseSource(_)) => s.close_read(),
                    Some(s) => s.close_write(),
                    None => Ok(()),
                };
                Owned(result(closed.map(|()| encode_unit())))
            }
            Op::Read(f, x) | Op::FlowReadUntil(f, _, x) => {
                if !is_heap(f) {
                    return Err("expected flow endpoint");
                }
                let Body::Handle(handle) = body(&f) else {
                    return Err("expected flow endpoint");
                };
                let source = handle.0;
                let flow = self
                    .caps
                    .flows
                    .get_mut(&source)
                    .ok_or("expected flow endpoint")?;
                let reader = flow.reader.as_mut().ok_or("expected flow endpoint")?;
                let limit = int(x);
                if limit <= 0 {
                    return Err("nonpositive read limit");
                }
                let delimiter = if let Op::FlowReadUntil(_, ref delim, _) = req.op {
                    let delimiter = bytes(delim);
                    if delimiter.is_empty() {
                        return Err("empty delimiter");
                    }
                    Some(delimiter)
                } else {
                    None
                };
                if flow.closed {
                    Owned(result(Err("flow closed".into())))
                } else if let Some(data) = &flow.data {
                    let bytes = reader.finite(data, &mut flow.offset, limit, delimiter);
                    Owned(result(bytes.map(encode_bytes)))
                } else {
                    let step = reader.begin(limit, delimiter);
                    return Ok(self.drive_read(pool, key, source, step));
                }
            }
            Op::Write(f, x) => {
                let flow = self.caps.flows.get_mut(&id(f)).unwrap();
                if flow.closed {
                    Owned(result(Err("flow closed".into())))
                } else if let Some(data) = &mut flow.data {
                    data.extend_from_slice(bytes(&x));
                    Owned(result(Ok(encode_unit())))
                } else if let Some(stream) = &flow.stream {
                    let job = HostJob::Write(stream.clone(), bytes(&x).to_vec());
                    return Ok(self.submit(pool, key, job));
                } else {
                    self.stdio(pool, key, Work::Write(bytes(&x).to_vec()));
                    return Ok(None);
                }
            }
            _ => unreachable!(),
        };
        Ok(Some(value))
    }
}
