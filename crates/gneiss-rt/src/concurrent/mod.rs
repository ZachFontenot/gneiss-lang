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
const SOLO_SLICE: u64 = 1 << 20;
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
    solo: *const AtomicBool,
    quantum: u64,
    armed: u64,
}
impl FiberPort {
    fn is_solo(&self) -> bool {
        // SAFETY: worker-local stacks are dropped before their worker releases
        // its Arc<Pool>. The flag is shared only through atomic accesses.
        unsafe { (*self.solo).load(Relaxed) }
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
    if port.armed == SOLO_SLICE && !port.is_solo() {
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
}

/// # Safety
/// Exclusive context at a compiled safe point.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_safepoint(ctx: *mut RtCtx, span: u32) -> RtVal {
    let c = context(ctx);
    let port = c.fiber.as_mut().unwrap();
    if port.is_solo() && !INTERRUPTED.load(Relaxed) {
        port.armed = SOLO_SLICE;
        c.slice_remaining = SOLO_SLICE;
        return encode_unit();
    }
    // Generated code may have crossed zero between safe points.
    let steps = port.armed.wrapping_sub(c.slice_remaining);
    let extended = port.armed == SOLO_SLICE;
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
fn stack(start: Start, pool: &Pool) -> Stack {
    let spans = pool.spans;
    let quantum = pool.quantum;
    let solo = &raw const pool.solo;
    Coroutine::with_stack(
        DefaultStack::new(STACK_BYTES).unwrap(),
        move |port, first: Reply| {
            if matches!(first, Err("execution cancelled")) {
                return Outcome::Cancelled;
            }
            let mut ctx = RtCtx {
                fiber: Some(FiberPort {
                    port,
                    solo,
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
        },
    )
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
    cancelled: bool,
    wait: Option<Wait>,
    joiners: VecDeque<Id>,
    remaining: u64,
}
struct State {
    next: Id,
    dropped: mpsc::Receiver<Id>,
    release: mpsc::Sender<Id>,
    tasks: BTreeMap<Id, Task>,
    // FIFO per peer. Only unstarted thunks may be stolen from the back.
    ready: Vec<VecDeque<(Id, bool)>>,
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
struct Pool {
    state: Mutex<State>,
    solo: AtomicBool,
    wake: Condvar,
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
    fn wake(&mut self, key: Id, reply: Reply) {
        let t = self.task(key);
        t.wait = None;
        t.remaining = SLICE;
        t.reply = reply;
        let worker = t.worker;
        self.ready[worker].push_back((key, false));
    }
    fn next_ready(&mut self, worker: usize) -> Option<Id> {
        if let Some((key, _)) = self.ready[worker].pop_front() {
            return Some(key);
        }
        for lane in &mut self.ready {
            if let Some(pos) = lane.iter().rposition(|&(_, stealable)| stealable) {
                return lane.remove(pos).map(|(key, _)| key);
            }
        }
        None
    }
    fn idle(&self) -> bool {
        self.running == 0 && self.ready.iter().all(VecDeque::is_empty)
    }
    fn dispatch(&mut self, pool: &Arc<Pool>, key: Id, req: Request) {
        use Op::*;
        self.last_span = pool
            .spans
            .get(req.span as usize)
            .copied()
            .unwrap_or_default();
        if INTERRUPTED.swap(false, Relaxed) {
            self.abort(pool, "execution interrupted");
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
                self.abort(pool, "execution fuel exhausted");
            }
        }
        if self.tasks[&key].cancelled {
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
            self.ready[worker].push_front((key, false));
        }
    }
    fn abort(&mut self, pool: &Pool, message: &'static str) {
        if self.abort.is_none() {
            pool.solo.store(false, Relaxed);
            self.abort = Some(RtTrap {
                message: message.into(),
                span: self.last_span,
            });
            self.cancel(vec![0]);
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
        self.solo.store(false, Relaxed);
        if s.workers.is_empty() {
            for i in 1..self.count {
                let pool = self.clone();
                let Ok(peer) = thread::Builder::new().spawn(move || pool.worker(i)) else {
                    break;
                };
                s.workers.push(peer);
                s.ready.push(VecDeque::new());
            }
        }
    }
    fn worker(self: &Arc<Self>, worker: usize) {
        let mut stacks = BTreeMap::new();
        let mut s = self.state.lock().unwrap();
        while s.result.is_none() {
            s.collect();
            if s.running == 0 && INTERRUPTED.swap(false, Relaxed) {
                s.abort(self, "execution interrupted");
            }
            let idle = s.idle();
            s.timers(idle);
            let Some(key) = s.next_ready(worker) else {
                if s.idle() && !s.caps.pending() {
                    if s.abort.is_none() {
                        s.abort(self, "scheduler deadlock");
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
                    self.wake.notify_all();
                    continue;
                }
                let delay = s.caps.delay().min(Duration::from_millis(10));
                s = self.wake.wait_timeout(s, delay).unwrap().0;
                continue;
            };
            let task = s.task(key);
            task.worker = worker;
            let start = task.start.take();
            let reply = if task.cancelled {
                Err("execution cancelled")
            } else {
                std::mem::replace(&mut task.reply, Ok(unit()))
            };
            s.running += 1;
            s.active.insert(worker);
            drop(s);
            let mut fiber = match start {
                Some(start) => stack(start, self),
                None => stacks.remove(&key).unwrap(),
            };
            let step = fiber.resume(reply);
            s = self.state.lock().unwrap();
            s.running -= 1;
            match step {
                CoroutineResult::Yield(req) => {
                    stacks.insert(key, fiber);
                    s.dispatch(self, key, req);
                }
                CoroutineResult::Return(outcome) => s.finish(key, outcome),
            }
            self.wake.notify_all();
        }
        debug_assert!(stacks.is_empty());
    }
}

/// # Safety
/// Generated main supplies an exclusive context and matching C root entry.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_run(ctx: *mut RtCtx, entry: Entry) -> RtVal {
    let ctx = context(ctx);
    let count = match std::env::var("GNEISS_WORKERS").as_deref() {
        Err(_) | Ok("auto") => thread::available_parallelism().map_or(1, usize::from),
        Ok(n) => match n.parse::<std::num::NonZeroUsize>() {
            Ok(n) => n.get(),
            Err(_) => return trap(ctx, "invalid GNEISS_WORKERS", 0),
        },
    };
    let (release, dropped) = mpsc::channel();
    let mut state = State {
        next: 0,
        release,
        dropped,
        tasks: BTreeMap::new(),
        ready: vec![VecDeque::new()],
        running: 0,
        scopes: BTreeMap::new(),
        done: BTreeMap::new(),
        channels: BTreeMap::new(),
        caps: Capabilities::default(),
        last_span: RtSpan::default(),
        abort: None,
        fuel: std::env::var("GNEISS_FUEL")
            .ok()
            .and_then(|s| s.parse().ok()),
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
        solo: AtomicBool::new(state.fuel.is_none()),
        state: Mutex::new(state),
        wake: Condvar::new(),
        spans: ctx.spans,
        count,
    });
    // SAFETY: process main installs a signal-safe atomic store for the run.
    let old = unsafe { libc::signal(libc::SIGINT, interrupt as *const () as libc::sighandler_t) };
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
