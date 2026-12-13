use super::*;
use std::io::{self, Read, Write};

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
    data: Option<Vec<u8>>,
    offset: usize,
    closed: bool,
}
pub(super) enum Timer {
    Live(Instant, Id),
    Mock(Id, i64, Id),
}
enum Work {
    Read(usize),
    Write(Vec<u8>),
}
struct Job {
    key: Id,
    work: Work,
    cancelled: Arc<AtomicBool>,
    pool: std::sync::Weak<Pool>,
}
impl Work {
    fn run(self) -> io::Result<Option<Vec<u8>>> {
        match self {
            Self::Read(limit) => {
                let mut buf = vec![0; limit.min(8192)];
                let n = io::stdin().read(&mut buf)?;
                buf.truncate(n);
                Ok(Some(buf))
            }
            Self::Write(bytes) => {
                let mut out = io::stdout().lock();
                out.write_all(&bytes)?;
                out.flush()?;
                Ok(None)
            }
        }
    }
}
// Separate ordered adapters: a blocked read must not hold up output. A
// detached host call owns only bytes, never a stack, handle or strong pool.
fn adapter() -> mpsc::Sender<Job> {
    let (tx, rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        for job in rx {
            if job.cancelled.load(Acquire) {
                continue;
            }
            let reply = job.work.run();
            let Some(pool) = job.pool.upgrade() else {
                break;
            };
            let mut s = pool.state.lock().unwrap();
            if s.caps.io.remove(&job.key).is_some() {
                let value = result(
                    reply
                        .map(|b| b.map_or_else(encode_unit, encode_bytes))
                        .map_err(|e| e.to_string()),
                );
                s.wake(job.key, Ok(Owned(value)));
                s.notify_poller();
            }
        }
    });
    tx
}

#[derive(Default)]
pub(super) struct Capabilities {
    clocks: BTreeMap<Id, Clock>,
    live: BTreeMap<(Instant, Id), Id>,
    virtual_time: BTreeMap<Id, BTreeMap<(i64, Id), Id>>,
    flows: BTreeMap<Id, Flow>,
    io: BTreeMap<Id, Arc<AtomicBool>>,
    input: Option<mpsc::Sender<Job>>,
    output: Option<mpsc::Sender<Job>>,
}
impl Capabilities {
    pub(super) fn remove(&mut self, key: Id) {
        self.flows.remove(&key);
        self.clocks.remove(&key);
    }
    pub(super) fn pending(&self) -> bool {
        !self.live.is_empty() || !self.virtual_time.is_empty() || !self.io.is_empty()
    }
    pub(super) fn cancel_io(&mut self, key: Id) {
        self.io.remove(&key).unwrap().store(true, Release);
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
fn env(clock: Owned, src: Owned, sink: Owned, denied: bool) -> Owned {
    let authority = encode_bool(denied);
    Owned(adt(
        0,
        vec![clock.take(), authority, authority, src.take(), sink.take()],
    ))
}
impl State {
    fn notify_poller(&self) {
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
    fn flow(&mut self, data: Option<Vec<u8>>) -> Result<Owned, &'static str> {
        let key = self.fresh()?;
        self.caps.flows.insert(
            key,
            Flow {
                data,
                ..Default::default()
            },
        );
        Ok(self.handle(key))
    }
    pub(super) fn capability(
        &mut self,
        pool: &Arc<Pool>,
        key: Id,
        req: Request,
    ) -> Result<Option<Owned>, &'static str> {
        let value = match req.op {
            Op::Env(_) => {
                let k = self.fresh()?;
                self.caps.clocks.insert(k, Clock::Live(Instant::now()));
                env(self.handle(k), self.flow(None)?, self.flow(None)?, false)
            }
            Op::MockEnv(c, src, sink) => {
                env(Owned(dup(c)), Owned(dup(src)), Owned(dup(sink)), true)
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
            Op::Source(b) => self.flow(Some(bytes(&b).to_vec()))?,
            Op::Sink(u) => {
                debug_assert_eq!(u, encode_unit());
                self.flow(Some(vec![]))?
            }
            Op::Contents(f) => Owned(encode_bytes(
                self.caps.flows[&id(f)]
                    .data
                    .as_deref()
                    .ok_or("expected mock sink")?,
            )),
            Op::CloseSource(f) | Op::CloseSink(f) => {
                self.caps.flows.get_mut(&id(f)).unwrap().closed = true;
                Owned(result(Ok(encode_unit())))
            }
            Op::Read(f, x) | Op::Write(f, x) => {
                let read = matches!(req.op, Op::Read(..));
                if read && int(x) <= 0 {
                    return Err("nonpositive read limit");
                }
                let flow = self.caps.flows.get_mut(&id(f)).unwrap();
                if flow.closed {
                    Owned(result(Err("flow closed".into())))
                } else if let Some(data) = &mut flow.data {
                    let value = if read {
                        let start = flow.offset;
                        flow.offset = start.saturating_add(int(x) as usize).min(data.len());
                        encode_bytes(&data[start..flow.offset])
                    } else {
                        data.extend_from_slice(bytes(&x));
                        encode_unit()
                    };
                    Owned(result(Ok(value)))
                } else {
                    let cancelled = Arc::new(AtomicBool::new(false));
                    self.caps.io.insert(key, cancelled.clone());
                    let (port, work) = if read {
                        (&mut self.caps.input, Work::Read(int(x) as usize))
                    } else {
                        (&mut self.caps.output, Work::Write(bytes(&x).to_vec()))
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
                    return Ok(None);
                }
            }
            _ => unreachable!(),
        };
        Ok(Some(value))
    }
}
