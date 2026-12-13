//! One scheduler lock serializes ticket commits, never user code. Workers
//! steal unstarted closures; after first dispatch a stack stays on its owner.
//! An ABI request borrows operands from that stack until the reply, including
//! cancellation. Only values retained beyond the reply need another RC owner.
use super::*;
use corosensei::{stack::DefaultStack, Coroutine, CoroutineResult, Yielder};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{atomic::AtomicBool, mpsc, Arc, Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};
mod capabilities;
mod channel;
mod switch;
use capabilities::Capabilities;
use channel::Channel;
use switch::{Role, Scope};

const SLICE: u64 = 1024;
const PARALLEL_SLICE: u64 = 4096;
const SOLO_SLICE: u64 = 1 << 20;
const MAX_LOCAL_STACKS: usize = 8;
// Root and spawned calls can recurse equally deeply. DefaultStack reserves
// virtual address space; only pages touched by the fiber become resident.
const STACK_BYTES: usize = 16 << 20;
type Id = u64;
type Entry = unsafe extern "C" fn(*mut RtCtx) -> RtVal;
type Reply = Result<Owned, &'static str>;
type Stack = Coroutine<Reply, Request, Outcome>;

struct Owned(RtVal);
impl Owned {
    fn take(mut self) -> RtVal {
        std::mem::take(&mut self.0)
    }
}
impl Clone for Owned {
    fn clone(&self) -> Self {
        Self(dup(self.0))
    }
}
impl Drop for Owned {
    fn drop(&mut self) {
        dec(self.0)
    }
}
fn unit() -> Owned {
    Owned(encode_unit())
}

// Handles never directly own mutable graphs. Last-drop notifications let
// the scheduler reclaim state without re-entering its lock from dec().
pub(super) struct Handle(Id, mpsc::Sender<Id>);
impl Drop for Handle {
    fn drop(&mut self) {
        let _ = self.1.send(self.0);
    }
}
fn id(v: RtVal) -> Id {
    let Body::Handle(h) = body(&v) else {
        unreachable!()
    };
    h.0
}

pub struct FiberPort {
    port: *const Yielder<Reply, Request>,
    signals: Arc<Signals>,
    task_cancelled: Arc<AtomicBool>,
    worker: usize,
    quantum: u64,
    armed: u64,
}
impl FiberPort {
    fn refill(&self) -> Option<u64> {
        let pool = &self.signals;
        if self.quantum == 1
            || pool.aborting.load(Relaxed)
            || pool.has_live_timers.load(Relaxed)
            || INTERRUPTED.load(Relaxed)
            || self.task_cancelled.load(Relaxed)
            || pool.has_ready[self.worker].load(Relaxed)
        {
            return None;
        }
        Some(if pool.solo_task.load(Relaxed) {
            SOLO_SLICE
        } else if pool.has_ready.len() > 1 {
            PARALLEL_SLICE
        } else {
            SLICE
        })
    }
}
struct Request {
    op: Op,
    span: u32,
}
fn request(ctx: *mut RtCtx, op: Op, span: u32) -> RtVal {
    let c = context(ctx);
    let port = c.fiber.as_ref().expect("outside scheduler").port;
    let req = Request { op, span };
    // SAFETY: only the currently executing coroutine installs its port;
    // the Yielder lives on its pinned stack for the entire callback.
    let reply = unsafe { (*port).suspend(req) };
    let port = c.fiber.as_mut().unwrap();
    // A suspended operation may start a peer or observe an abort. Only
    // discard an extended slice: regular slices still carry unpaid work.
    if port.armed > port.quantum {
        port.armed = port.quantum;
        c.slice_remaining = port.quantum;
    }
    match reply {
        Ok(value) => match op {
            Op::Env(f) => apply(ctx, dup(f), &[value.take()], span),
            _ => value.take(),
        },
        Err(msg) => {
            c.cancelled = msg == "execution cancelled";
            trap(ctx, msg, span)
        }
    }
}

macro_rules! operations {
    ($($op:ident $name:ident($($arg:ident),+);)*) => {
        #[derive(Clone, Copy)]
        enum Op { Poll { steps: u64, extended: bool }, $($op($(operations!(@type $arg)),+)),* }
        $(
            /// # Safety
            /// Consumes all typed operands on the active fiber.
            #[no_mangle]
            pub unsafe extern "C" fn $name(ctx:*mut RtCtx,$($arg:RtVal,)+span:u32)->RtVal {
                let result = request(ctx,Op::$op($($arg),+),span);
                $(dec($arg);)+
                result
            }
        )*
    };
    (@type $v:ident) => { RtVal };
}
operations! {
    Switch gneiss_rt_with_switch(f);
    Hook gneiss_rt_switch_on_release(s,f);
    Fork gneiss_rt_fiber_fork(s,f);
    Daemon gneiss_rt_fiber_fork_daemon(s,f);
    Await gneiss_rt_fiber_await(h);
    Cancel gneiss_rt_fiber_cancel(h);
    Yield gneiss_rt_fiber_yield(u);
    Make gneiss_rt_chan_make(n);
    Send gneiss_rt_chan_send(c,x);
    Recv gneiss_rt_chan_recv(c);
    TrySend gneiss_rt_chan_try_send(c,x);
    TryRecv gneiss_rt_chan_try_recv(c);
    Close gneiss_rt_chan_close(c);
    Select gneiss_rt_select(xs);
    Read gneiss_rt_flow_read(src,n);
    FlowReadUntil gneiss_rt_flow_read_until(f,delim,n);
    Write gneiss_rt_flow_write(out,b);
    CloseSink gneiss_rt_flow_close(out);
    CloseSource gneiss_rt_flow_close_source(src);
    Now gneiss_rt_clock_now_ms(c);
    Sleep gneiss_rt_clock_sleep_ms(c,n);
    Env gneiss_rt_with_env(f);
    Clock gneiss_rt_mock_clock(n);
    Source gneiss_rt_mock_source(b);
    Sink gneiss_rt_mock_sink(u);
    Contents gneiss_rt_mock_contents(out);
    MockEnv gneiss_rt_mock_env(c,src,out);
    FsSubdir gneiss_rt_fs_subdir(fs,path);
    FsRead gneiss_rt_fs_read(fs,path,n);
    FsWrite gneiss_rt_fs_write(fs,path,b);
    NetConnect gneiss_rt_net_connect(net,addr,ms);
    NetListen gneiss_rt_net_listen(net,addr);
    NetLocalAddr gneiss_rt_net_local_addr(net);
    NetAccept gneiss_rt_net_accept(net,ms);
    NetClose gneiss_rt_net_close(net);
}

/// # Safety
/// Exclusive context at a compiled safe point.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_safepoint(ctx: *mut RtCtx, span: u32) -> RtVal {
    let c = context(ctx);
    let port = c.fiber.as_mut().unwrap();
    if let Some(next) = port.refill() {
        port.armed = next;
        c.slice_remaining = next;
        return encode_unit();
    }
    // Generated code may have crossed zero between safe points.
    let steps = port.armed.wrapping_sub(c.slice_remaining);
    let extended = port.armed > port.quantum;
    port.armed = port.quantum;
    c.slice_remaining = port.quantum;
    request(ctx, Op::Poll { steps, extended }, span)
}

enum Start {
    Root(Entry, Vec<String>),
    Call(Owned, Owned, u32),
}
enum Outcome {
    Value(Owned),
    Failed(RtTrap),
    Cancelled,
}
fn stack(
    start: Start,
    pool: &Pool,
    memory: DefaultStack,
    worker: usize,
    task_cancelled: Arc<AtomicBool>,
) -> Stack {
    let spans = pool.spans;
    let quantum = pool.quantum;
    let signals = pool.signals.clone();
    Coroutine::with_stack(memory, move |port, first: Reply| {
        if matches!(first, Err("execution cancelled")) {
            return Outcome::Cancelled;
        }
        let mut ctx = RtCtx {
            fiber: Some(FiberPort {
                port,
                signals,
                worker,
                task_cancelled,
                quantum,
                armed: quantum,
            }),
            slice_remaining: quantum,
            spans,
            ..Default::default()
        };
        let result = match start {
            Start::Root(entry, args) => {
                ctx.args = args;
                // SAFETY: generated C-ABI root receives this exclusive context.
                unsafe { entry(&mut ctx) }
            }
            Start::Call(f, arg, span) => apply(&mut ctx, f.take(), &[arg.take()], span),
        };
        if ctx.cancelled {
            Outcome::Cancelled
        } else if let Some(t) = ctx.pending_trap {
            Outcome::Failed(t)
        } else {
            Outcome::Value(Owned(result))
        }
    })
}

enum Wait {
    Scope(Id),
    Await(Id),
    Channel(Vec<channel::Case>),
    Timer(capabilities::Timer),
    Io,
}
struct Task {
    scope: Id,
    role: Role,
    start: Option<Start>,
    worker: usize,
    reply: Reply,
    cancelled: Arc<AtomicBool>,
    wait: Option<Wait>,
    joiners: VecDeque<Id>,
    remaining: u64,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkerState {
    Running,
    Sleeping,
    // Notified, but has yet to reacquire the scheduler lock.
    Waking,
}
// Merge the two FIFO heads by enqueue order locally. Front insertions
// always precede either queue; thieves only ever touch the thunk tail.
#[derive(Default)]
struct ReadyLane {
    pinned: VecDeque<(u64, Id)>,
    thunks: VecDeque<(u64, Id)>,
    sequence: u64,
}
impl ReadyLane {
    fn push_back(&mut self, key: Id, stealable: bool) {
        self.sequence += 1;
        let queue = if stealable {
            &mut self.thunks
        } else {
            &mut self.pinned
        };
        queue.push_back((self.sequence, key));
    }
    fn pop_local(&mut self) -> Option<Id> {
        let queue = match (self.pinned.front(), self.thunks.front()) {
            (Some((p, _)), Some((t, _))) if p < t => &mut self.pinned,
            (_, Some(_)) => &mut self.thunks,
            _ => &mut self.pinned,
        };
        queue.pop_front().map(|(_, key)| key)
    }
    fn is_empty(&self) -> bool {
        self.pinned.is_empty() && self.thunks.is_empty()
    }
}
struct State {
    signals: Arc<Signals>,
    worker_states: Vec<WorkerState>,
    poller: Option<usize>,
    next: Id,
    dropped: mpsc::Receiver<Id>,
    release: mpsc::Sender<Id>,
    tasks: BTreeMap<Id, Task>,
    // FIFO per peer. Only unstarted thunks may be stolen from the back.
    ready: Vec<ReadyLane>,
    running: usize,
    scopes: BTreeMap<Id, Scope>,
    done: BTreeMap<Id, Owned>,
    channels: BTreeMap<Id, Channel>,
    caps: Capabilities,
    last_span: RtSpan,
    abort: Option<RtTrap>,
    fuel: Option<u64>,
    cleanup: u64,
    result: Option<Outcome>,
    workers: Vec<thread::JoinHandle<()>>,
    seeded: usize,
    active: BTreeSet<usize>,
}
// Published only under the state lock. Fibers read hints, never the
// underlying queues, so a concurrent change can cost at most one refill.
struct Signals {
    aborting: AtomicBool,
    has_live_timers: AtomicBool,
    solo_task: AtomicBool,
    has_ready: Vec<AtomicBool>,
    wake: Vec<Condvar>,
}
struct Pool {
    state: Mutex<State>,
    signals: Arc<Signals>,
    spans: &'static [RtSpan],
    count: usize,
    quantum: u64,
}

impl State {
    fn fresh(&mut self) -> Result<Id, &'static str> {
        self.next = self.next.checked_add(1).ok_or("scheduler IDs exhausted")?;
        Ok(self.next)
    }
    fn handle(&self, key: Id) -> Owned {
        Owned(alloc(Body::Handle(Handle(key, self.release.clone()))))
    }
    fn collect(&mut self) {
        while let Ok(key) = self.dropped.try_recv() {
            self.done.remove(&key);
            self.channels.remove(&key);
            self.caps.remove(key);
        }
    }
    fn task(&mut self, key: Id) -> &mut Task {
        self.tasks.get_mut(&key).unwrap()
    }
    fn update_solo(&self) {
        self.signals
            .solo_task
            .store(self.tasks.len() == 1 && self.fuel.is_none(), Relaxed);
    }
    fn notify_worker(&mut self, w: usize) {
        if self.worker_states[w] == WorkerState::Sleeping {
            self.worker_states[w] = WorkerState::Waking;
            self.signals.wake[w].notify_one();
        }
    }
    fn notify_sleeper(&mut self) {
        if let Some(w) = self
            .worker_states
            .iter()
            .position(|&s| s == WorkerState::Sleeping)
        {
            self.notify_worker(w);
        }
    }
    fn notify_all(&mut self) {
        for w in 0..self.worker_states.len() {
            self.notify_worker(w);
        }
    }
    fn push_ready_front(&mut self, w: usize, key: Id) {
        self.ready[w].pinned.push_front((0, key));
        self.signals.has_ready[w].store(true, Relaxed);
        self.notify_worker(w);
    }
    fn push_ready_back(&mut self, w: usize, key: Id, stealable: bool) {
        self.ready[w].push_back(key, stealable);
        self.signals.has_ready[w].store(true, Relaxed);
        if stealable && self.worker_states[w] != WorkerState::Sleeping {
            self.notify_sleeper();
        } else {
            self.notify_worker(w);
        }
    }
    fn wake(&mut self, key: Id, reply: Reply) {
        let t = self.task(key);
        t.wait = None;
        t.remaining = SLICE;
        t.reply = reply;
        let worker = t.worker;
        self.push_ready_back(worker, key, false);
    }
    fn next_ready(&mut self, worker: usize) -> Option<Id> {
        let (w, key) = if let Some(key) = self.ready[worker].pop_local() {
            (worker, key)
        } else {
            self.ready
                .iter_mut()
                .enumerate()
                .find_map(|(w, lane)| lane.thunks.pop_back().map(|(_, key)| (w, key)))?
        };
        self.signals.has_ready[w].store(!self.ready[w].is_empty(), Relaxed);
        Some(key)
    }
    fn idle(&self) -> bool {
        self.running == 0 && self.ready.iter().all(ReadyLane::is_empty)
    }
    fn dispatch(&mut self, pool: &Arc<Pool>, key: Id, req: Request) {
        use Op::*;
        self.last_span = pool
            .spans
            .get(req.span as usize)
            .copied()
            .unwrap_or_default();
        if INTERRUPTED.swap(false, Relaxed) {
            self.abort("execution interrupted");
        }
        let spent = if let Poll { steps, .. } = req.op {
            steps
        } else {
            1
        };
        if self.abort.is_some() {
            // An extended slice ran before abort, not as cleanup work.
            let cleanup_spent = if matches!(req.op, Poll { extended: true, .. }) {
                1
            } else {
                spent
            };
            self.cleanup = self.cleanup.saturating_sub(cleanup_spent);
            if self.cleanup == 0 {
                self.abort = Some(RtTrap {
                    message: "cleanup fuel exhausted".into(),
                    span: self.last_span,
                });
                self.wake(key, Err("cleanup fuel exhausted"));
                return;
            }
        } else if let Some(fuel) = &mut self.fuel {
            *fuel = fuel.saturating_sub(spent);
            if *fuel == 0 {
                self.abort("execution fuel exhausted");
            }
        }
        if self.tasks[&key].cancelled.load(Relaxed) {
            self.wake(key, Err("execution cancelled"));
            return;
        }
        let task = self.task(key);
        task.remaining = task.remaining.saturating_sub(spent);
        if let Yield(u) = req.op {
            debug_assert_eq!(u, encode_unit());
            task.remaining = 0;
        }
        let action = match req.op {
            Poll { .. } | Yield(_) if task.remaining == 0 => {
                self.wake(key, Ok(unit()));
                return;
            }
            Poll { .. } | Yield(_) => Ok(Some(unit())),
            Switch(_) | Fork(..) | Daemon(..) | Hook(..) | Await(_) | Cancel(_) => {
                self.switch(pool, key, req)
            }
            Make(_) | Send(..) | Recv(_) | TrySend(..) | TryRecv(_) | Close(_) | Select(_) => {
                self.channel(key, req.op)
            }
            _ => self.capability(pool, key, req),
        };
        if let Some(reply) = action.transpose() {
            if self.tasks[&key].remaining == 0 {
                self.wake(key, reply);
                return;
            }
            self.task(key).reply = reply;
            // Nonblocking primitives continue the current turn.
            let worker = self.tasks[&key].worker;
            self.push_ready_front(worker, key);
        }
    }
    fn abort(&mut self, message: &'static str) {
        if self.abort.is_none() {
            self.signals.aborting.store(true, Relaxed);
            self.abort = Some(RtTrap {
                message: message.into(),
                span: self.last_span,
            });
            self.cancel(vec![0]);
            self.notify_all();
        }
    }
}

static INTERRUPTED: AtomicBool = AtomicBool::new(false);
extern "C" fn interrupt(_: libc::c_int) {
    INTERRUPTED.store(true, Relaxed);
}
impl Pool {
    fn start_peers(self: &Arc<Self>, s: &mut State) {
        // Called under the scheduler lock when committing a fork or daemon,
        // including on a single worker where no peer threads will start.
        if s.workers.is_empty() {
            for i in 1..self.count {
                let pool = self.clone();
                let Ok(peer) = thread::Builder::new().spawn(move || pool.worker(i)) else {
                    break;
                };
                s.workers.push(peer);
                s.ready.push(ReadyLane::default());
                s.worker_states.push(WorkerState::Running);
            }
        }
    }
    fn worker(self: &Arc<Self>, worker: usize) {
        let mut stacks = BTreeMap::new();
        let mut stack_pool: Vec<DefaultStack> = Vec::new();
        let mut was_poller = false;
        let mut s = self.state.lock().unwrap();
        while s.result.is_none() {
            s.collect();
            if s.running == 0 && INTERRUPTED.swap(false, Relaxed) {
                s.abort("execution interrupted");
            }
            let idle = s.idle();
            s.timers(idle);
            let Some(key) = s.next_ready(worker) else {
                if s.idle() && !s.caps.pending() {
                    if s.abort.is_none() {
                        s.abort("scheduler deadlock");
                    } else {
                        let blocked = s
                            .tasks
                            .iter()
                            .filter_map(|(&k, t)| {
                                (!matches!(t.wait, Some(Wait::Scope(_)))).then_some(k)
                            })
                            .collect();
                        s.cancel(blocked);
                    }
                    continue;
                }
                s.worker_states[worker] = WorkerState::Sleeping;
                let wake = &self.signals.wake[worker];
                was_poller = s.poller.is_none();
                if was_poller {
                    s.poller = Some(worker);
                    let delay = s.caps.delay().min(Duration::from_millis(10));
                    s = wake.wait_timeout(s, delay).unwrap().0;
                    s.poller = None;
                } else {
                    s = wake.wait(s).unwrap();
                }
                s.worker_states[worker] = WorkerState::Running;
                continue;
            };
            // A timed waiter leaving to run work hands polling to a peer.
            if was_poller && s.poller.is_none() {
                s.notify_sleeper();
            }
            was_poller = false;
            let task = s.task(key);
            task.worker = worker;
            let start = task
                .start
                .take()
                .map(|start| (start, task.cancelled.clone()));
            let reply = if task.cancelled.load(Relaxed) {
                Err("execution cancelled")
            } else {
                std::mem::replace(&mut task.reply, Ok(unit()))
            };
            s.running += 1;
            s.active.insert(worker);
            drop(s);
            let mut fiber = match start {
                Some((start, cancelled)) => {
                    let memory = stack_pool
                        .pop()
                        .unwrap_or_else(|| DefaultStack::new(STACK_BYTES).unwrap());
                    stack(start, self, memory, worker, cancelled)
                }
                None => stacks.remove(&key).unwrap(),
            };
            let step = fiber.resume(reply);
            match step {
                CoroutineResult::Yield(_) => {
                    stacks.insert(key, fiber);
                }
                CoroutineResult::Return(_) => {
                    let memory = fiber.into_stack();
                    if stack_pool.len() < MAX_LOCAL_STACKS {
                        stack_pool.push(memory);
                    }
                }
            }
            s = self.state.lock().unwrap();
            s.running -= 1;
            match step {
                CoroutineResult::Yield(req) => s.dispatch(self, key, req),
                CoroutineResult::Return(outcome) => {
                    if matches!(s.tasks[&key].role, Role::Root)
                        && matches!(outcome, Outcome::Value(_))
                        && INTERRUPTED.swap(false, Relaxed)
                    {
                        s.abort("execution interrupted");
                    }
                    s.finish(key, outcome);
                }
            }
        }
        debug_assert!(stacks.is_empty());
    }
}

/// # Safety
/// Generated main supplies an exclusive context and matching C root entry.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_run(ctx: *mut RtCtx, entry: Entry) -> RtVal {
    let ctx = context(ctx);
    run(ctx, entry)
}
fn run(ctx: &mut RtCtx, entry: Entry) -> RtVal {
    let count = match std::env::var("GNEISS_WORKERS").as_deref() {
        Err(_) | Ok("auto") => thread::available_parallelism().map_or(1, usize::from),
        Ok(n) => match n.parse::<std::num::NonZeroUsize>() {
            Ok(n) => n.get(),
            Err(_) => return trap(ctx, "invalid GNEISS_WORKERS", 0),
        },
    };
    let fuel = match std::env::var("GNEISS_FUEL") {
        Err(std::env::VarError::NotPresent) => None,
        Ok(s) => match s.parse::<u64>() {
            Ok(n) => Some(n),
            Err(_) => return trap(ctx, "invalid GNEISS_FUEL", 0),
        },
        Err(_) => return trap(ctx, "invalid GNEISS_FUEL", 0),
    };
    let (release, dropped) = mpsc::channel();
    let signals = Arc::new(Signals {
        aborting: AtomicBool::new(false),
        has_live_timers: AtomicBool::new(false),
        solo_task: AtomicBool::new(false),
        has_ready: (0..count).map(|_| AtomicBool::new(false)).collect(),
        wake: (0..count).map(|_| Condvar::new()).collect(),
    });
    let mut state = State {
        signals: signals.clone(),
        worker_states: vec![WorkerState::Running],
        poller: None,
        next: 0,
        release,
        dropped,
        tasks: BTreeMap::new(),
        ready: vec![ReadyLane::default()],
        running: 0,
        scopes: BTreeMap::new(),
        done: BTreeMap::new(),
        channels: BTreeMap::new(),
        caps: Capabilities::default(),
        last_span: RtSpan::default(),
        abort: None,
        fuel,
        cleanup: 1_000_000,
        result: None,
        workers: vec![],
        seeded: 1,
        active: BTreeSet::new(),
    };
    state.spawn(
        0,
        0,
        0,
        Role::Root,
        Start::Root(entry, std::mem::take(&mut ctx.args)),
    );
    // In budgeted runs charge every native entry/back edge, including
    // short-lived fibers. Slice rotation stays independent of total fuel.
    let quantum = if state.fuel.is_some() { 1 } else { SLICE };
    let pool = Arc::new(Pool {
        quantum,
        signals,
        state: Mutex::new(state),
        spans: ctx.spans,
        count,
    });
    // SAFETY: process main installs a signal-safe atomic store for the run.
    let old = unsafe { libc::signal(libc::SIGINT, interrupt as *const () as libc::sighandler_t) };
    INTERRUPTED.store(false, Relaxed);
    pool.worker(0);
    let peers = std::mem::take(&mut pool.state.lock().unwrap().workers);
    for peer in peers {
        peer.join().unwrap();
    }
    // SAFETY: restore the disposition returned by signal above.
    unsafe {
        libc::signal(libc::SIGINT, old);
    }
    let mut state = pool.state.lock().unwrap();
    // Break even cyclic handle graphs before main reports RC stats. A
    // cancelled adapter may still be returning an ignored host completion.
    state.channels.clear();
    state.done.clear();
    if count > 1 && state.active.len() > 1 && std::env::var("GNEISS_RT_STATS").as_deref() == Ok("1")
    {
        eprintln!("active_workers={}", state.active.len());
    }
    let outcome = state.result.take().unwrap();
    if let Some(error) = state.abort.take() {
        ctx.pending_trap = Some(error);
        return 0;
    }
    match outcome {
        Outcome::Value(v) => v.take(),
        Outcome::Failed(t) => {
            ctx.pending_trap = Some(t);
            0
        }
        Outcome::Cancelled => trap(ctx, "execution cancelled", 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_fifo_survives_steals_and_front_resumes() {
        let mut lane = ReadyLane::default();
        for key in 1..=6 {
            lane.push_back(key, key % 2 == 1);
        }
        lane.pinned.push_front((0, 7));
        assert_eq!(lane.thunks.pop_back().unwrap().1, 5);
        for key in [7, 1, 2, 3, 4, 6] {
            assert_eq!(lane.pop_local(), Some(key));
        }
        assert!(lane.is_empty());
    }

    #[test]
    fn interrupt_at_root_return_and_stale_flag_on_reentry() {
        extern "C" fn interrupted(_: *mut RtCtx) -> RtVal {
            interrupt(libc::SIGINT);
            encode_unit()
        }
        extern "C" fn clean(_: *mut RtCtx) -> RtVal {
            encode_unit()
        }
        let mut ctx = RtCtx::default();
        assert_eq!(run(&mut ctx, interrupted), 0);
        let trap = ctx.pending_trap.take().unwrap();
        assert_eq!(trap.message, "execution interrupted");
        assert_eq!(trap.span, RtSpan::default());
        interrupt(libc::SIGINT);
        assert_eq!(run(&mut ctx, clean), encode_unit());
        assert_eq!(ctx.pending_trap, None);
    }
}
