//! Evaluation-local pool. Only unopened thunks are stealable; continuations
//! never leave their worker. All sleep decisions and publications share one
//! mutex, so an empty inbox cannot race the last worker going idle.
use super::{
    router::{Event, Request},
    LeaseTable, TransferGraph, WorkerId,
};
use crate::{
    span::Span,
    vm::vm::{RuntimeResult, Trap, Vm},
};
use std::{
    collections::VecDeque,
    sync::{atomic::AtomicBool, Arc, Condvar, Mutex},
    thread,
    time::Duration,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WorkerConfig {
    #[default]
    Single,
    Count(usize),
    Auto,
}
impl WorkerConfig {
    fn count(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Count(n) => n.max(1),
            Self::Auto => thread::available_parallelism().map_or(1, usize::from),
        }
    }
}

pub(in crate::vm) struct Worker {
    pub config: WorkerConfig,
    pub force_remote: bool,
    pub spawned: usize,
    pub id: WorkerId,
    pub leases: LeaseTable,
    pub pool: Option<Arc<Pool>>,
    pub running: bool,
    pub imported: bool,
    threads: Vec<thread::JoinHandle<()>>,
}
impl Default for Worker {
    fn default() -> Self {
        Self {
            config: WorkerConfig::Single,
            force_remote: false,
            spawned: 0,
            id: WorkerId(0),
            leases: LeaseTable::default(),
            pool: None,
            running: false,
            imported: false,
            threads: vec![],
        }
    }
}
// Live transactions clone quiescent VMs, never a running pool or its leases.
impl Clone for Worker {
    fn clone(&self) -> Self {
        assert!(self.pool.is_none());
        Self {
            config: self.config,
            force_remote: self.force_remote,
            spawned: self.spawned,
            ..Self::default()
        }
    }
}
impl Worker {
    pub fn is_peer(&self) -> bool {
        self.id.0 != 0
    }
    pub fn enabled(&self) -> bool {
        self.pool.is_some() || self.config.count() > 1
    }
}

pub(in crate::vm) struct Job {
    pub owner: WorkerId,
    pub task: u32,
    pub thunk: TransferGraph,
    pub span: Span,
    pub cancelled: Arc<AtomicBool>,
}
pub(in crate::vm) enum Work {
    Run(u32),
    Start(Job),
    Service(Request),
    Event(Event),
    Poll,
    Stop,
}
#[derive(Default)]
struct Inbox {
    requests: VecDeque<Request>,
    events: VecDeque<Event>,
    scan_pending: bool,
    idle: Option<Idle>,
    prefer_job: bool,
}
impl Inbox {
    fn scan(&mut self) {
        if !self.scan_pending {
            self.scan_pending = true;
            self.events.push_back(Event::Scan);
        }
    }
    fn pop_event(&mut self) -> Option<Event> {
        let event = self.events.pop_front()?;
        if matches!(event, Event::Scan) {
            self.scan_pending = false;
        }
        Some(event)
    }
}
#[test]
fn cancellation_scans_coalesce_until_dequeued() {
    let mut inbox = Inbox::default();
    for _ in 0..1000 {
        inbox.scan();
    }
    inbox.events.push_back(Event::HostReady);
    assert!(matches!(inbox.pop_event(), Some(Event::Scan)));
    inbox.scan();
    assert!(matches!(inbox.pop_event(), Some(Event::HostReady)));
    assert!(matches!(inbox.pop_event(), Some(Event::Scan)));
    assert!(inbox.pop_event().is_none());
}
#[derive(Clone, Copy)]
pub(in crate::vm) struct Idle {
    pub delay: Option<i64>,
    pub live: bool,
    pub host: bool,
}
struct State {
    inboxes: Vec<Inbox>,
    steal: VecDeque<Job>,
    turns: VecDeque<(WorkerId, Work)>,
    busy: bool,
    fuel: Option<u64>,
    reservations: usize,
    stop: bool,
    abort: Option<Trap>,
}
pub(in crate::vm) struct Pool {
    state: Mutex<State>,
    wake: Condvar,
    pub channels: Mutex<()>,
    serial: bool,
    limited: bool,
    count: u32,
}
impl Pool {
    pub fn cancel_cleanup(&self) {
        for inbox in self.state.lock().unwrap().inboxes.iter_mut().skip(1) {
            inbox.events.push_back(Event::Cleanup);
        }
        self.wake.notify_all();
    }
    pub fn request(&self, to: WorkerId, request: Request) {
        self.state.lock().unwrap().inboxes[to.0 as usize]
            .requests
            .push_back(request);
        self.wake.notify_all();
    }
    pub fn service(&self, id: WorkerId) -> Option<Request> {
        self.state.lock().unwrap().inboxes[id.0 as usize]
            .requests
            .pop_front()
    }
    pub fn event(&self, to: WorkerId, event: Event) {
        self.state.lock().unwrap().inboxes[to.0 as usize]
            .events
            .push_back(event);
        self.wake.notify_all();
    }
    pub fn scan(&self) {
        for inbox in &mut self.state.lock().unwrap().inboxes {
            inbox.scan();
        }
        self.wake.notify_all();
    }
    pub fn enqueue(&self, job: Job) {
        let mut state = self.state.lock().unwrap();
        if self.serial {
            let target = WorkerId((job.owner.0 + 1) % self.count);
            state.turns.push_back((target, Work::Start(job)));
        } else {
            state.steal.push_back(job);
        }
        self.wake.notify_all();
    }
    pub fn fail(&self, trap: Trap) {
        let mut s = self.state.lock().unwrap();
        if s.abort.is_none() {
            s.abort = Some(trap.clone());
            for inbox in &mut s.inboxes {
                inbox.events.push_back(Event::Abort(trap.clone()));
            }
        }
        self.wake.notify_all();
    }
    fn stop(&self) {
        self.state.lock().unwrap().stop = true;
        self.wake.notify_all();
    }
    // Reserve at most one slice. Only the last partial slice must wait for
    // other workers to refund unused instructions before reporting exhaustion.
    fn reserve(&self, limit: u64) -> Option<Option<u64>> {
        let mut s = self.state.lock().unwrap();
        let Some(fuel) = s.fuel else {
            return Some(None);
        };
        if s.abort.is_some() {
            return Some(None);
        }
        if fuel < limit && s.reservations != 0 {
            return None;
        }
        let grant = fuel.min(limit);
        s.fuel = Some(fuel - grant);
        s.reservations += 1;
        Some(Some(grant))
    }
    fn refund(&self, unused: u64) -> u64 {
        let mut s = self.state.lock().unwrap();
        s.reservations -= 1;
        let fuel = s.fuel.as_mut().unwrap();
        *fuel += unused;
        *fuel
    }
    fn next(&self, vm: &mut Vm, ready: &mut VecDeque<u32>, idle: Idle) -> Work {
        let id = vm.worker.id;
        let i = id.0 as usize;
        let mut s = self.state.lock().unwrap();
        if self.serial {
            // Only the forced-placement test hook orders turns across peers.
            if std::mem::take(&mut vm.worker.running) {
                s.busy = false;
            }
            s.turns.extend(ready.drain(..).map(|t| (id, Work::Run(t))));
            self.wake.notify_all();
        }
        loop {
            if s.stop {
                return Work::Stop;
            }
            if matches!(s.inboxes[i].events.front(), Some(Event::Advance(_))) {
                return Work::Event(s.inboxes[i].pop_event().unwrap());
            }
            if let Some(r) = s.inboxes[i].requests.pop_front() {
                return Work::Service(r);
            }
            if let Some(e) = s.inboxes[i].pop_event() {
                return Work::Event(e);
            }
            if self.serial {
                if !s.busy && s.turns.front().is_some_and(|(w, _)| *w == id) {
                    s.busy = true;
                    vm.worker.running = true;
                    return s.turns.pop_front().unwrap().1;
                }
            } else {
                // A CPU-bound local continuation and a stream of new forks
                // must each get turns even if every other peer is busy.
                if s.inboxes[i].prefer_job && !s.steal.is_empty() {
                    s.inboxes[i].prefer_job = false;
                    return Work::Start(s.steal.pop_front().unwrap());
                }
                if let Some(task) = ready.pop_front() {
                    s.inboxes[i].prefer_job = true;
                    return Work::Run(task);
                }
                if let Some(job) = s.steal.pop_front() {
                    return Work::Start(job);
                }
            }
            s.inboxes[i].idle = Some(idle);
            if !s.busy
                && s.turns.is_empty()
                && s.inboxes
                    .iter()
                    .all(|b| b.idle.is_some() && b.requests.is_empty() && b.events.is_empty())
            {
                let mut waits = s.inboxes.iter().map(|b| b.idle.unwrap());
                // Virtual timers can wake tasks that cancel pending host operations.
                if let Some(delta) = waits.clone().filter_map(|t| t.delay).min() {
                    for inbox in &mut s.inboxes {
                        if inbox.idle.unwrap().delay.is_some() {
                            inbox.events.push_back(Event::Advance(delta));
                        }
                    }
                    self.wake.notify_all();
                } else if !waits.any(|t| t.live || t.host) {
                    s.inboxes[0].events.push_back(Event::Deadlock);
                    self.wake.notify_all();
                }
            }
            if !s.inboxes[i].events.is_empty() {
                s.inboxes[i].idle = None;
                continue;
            }
            let (mut guard, timeout) = self.wake.wait_timeout(s, Duration::from_millis(2)).unwrap();
            guard.inboxes[i].idle = None;
            s = guard;
            if timeout.timed_out() {
                return Work::Poll;
            }
        }
    }
}
impl Vm {
    pub(in crate::vm) fn start_pool(&mut self) -> RuntimeResult<()> {
        if self.worker.pool.is_some() {
            return Ok(());
        }
        let count = u32::try_from(self.worker.config.count())
            .map_err(|_| self.trap("worker count overflow"))?;
        let serial = self.worker.force_remote;
        let pool = Arc::new(Pool {
            count,
            serial,
            limited: self.fuel.is_some(),
            channels: Mutex::new(()),
            wake: Condvar::new(),
            state: Mutex::new(State {
                inboxes: vec![Inbox::default()],
                steal: VecDeque::new(),
                turns: VecDeque::new(),
                busy: serial,
                fuel: self.fuel,
                reservations: 0,
                stop: false,
                abort: None,
            }),
        });
        let metadata = self.worker_metadata();
        self.worker.pool = Some(pool.clone());
        self.worker.running = serial;
        for n in 1..count {
            let pool = pool.clone();
            pool.state.lock().unwrap().inboxes.push(Inbox::default());
            let image = metadata.clone();
            let cancel = self.cancel.clone();
            let thread = thread::Builder::new()
                .name(format!("gneiss-{n}"))
                .spawn(move || {
                    let mut vm = Vm::from_worker_metadata(image);
                    vm.worker.id = WorkerId(n);
                    vm.worker.pool = Some(pool);
                    vm.cancel = cancel;
                    vm.peer_loop();
                })
                .map_err(|e| {
                    self.stop_pool();
                    self.trap(format!("worker startup: {e}"))
                })?;
            self.worker.threads.push(thread);
            self.worker.spawned += 1;
        }
        Ok(())
    }
    pub(in crate::vm) fn budgeted_slice(
        &mut self,
        remaining: &mut u64,
    ) -> RuntimeResult<Option<super::super::heap::Value>> {
        let Some(pool) = self.worker.pool.as_ref().filter(|p| p.limited).cloned() else {
            return self.run_slice(remaining);
        };
        let grant = loop {
            match pool.reserve(*remaining) {
                Some(Some(n)) => break n,
                Some(None) => return self.run_slice(remaining),
                None => self.pump(),
            }
        };
        self.fuel = Some(grant);
        let result = self.run_slice(remaining);
        self.fuel = Some(pool.refund(self.fuel.unwrap()));
        result
    }
    pub(in crate::vm) fn pool_work(&mut self, ready: &mut VecDeque<u32>, idle: Idle) -> Work {
        self.worker.pool.clone().unwrap().next(self, ready, idle)
    }
    pub(in crate::vm) fn stop_pool(&mut self) {
        if let Some(pool) = self.worker.pool.take() {
            pool.stop();
            for thread in self.worker.threads.drain(..) {
                thread.join().expect("worker failed");
            }
            self.fuel = pool.state.lock().unwrap().fuel;
            self.worker.leases = LeaseTable::default();
            self.worker.running = false;
        }
    }
}
