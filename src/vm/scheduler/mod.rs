//! Worker-local scheduler. Only the running continuation occupies the VM's
//! registers. A blocked operation owns exactly one registration (even select).
mod capabilities;
mod channel;
mod switch;

use super::workers::{
    pool::{Job, Work},
    router::{self, Call, Event, Request, Ticket},
    TransferError, WorkerId,
};
use super::{
    clock::{ClockTable, TimerTicket},
    flow::FlowTable,
    heap::{GcId, Object, Value},
    prims::{self, PrimId},
    vm::{Frame, RuntimeResult, Trap, Vm},
};
use crate::{
    core::ir::{CtorId, TypeId},
    span::Span,
};
pub use capabilities::Endpoint;
use capabilities::HostRequests;
use channel::Case;
pub use channel::Channel;
use std::sync::{atomic::AtomicBool, Arc};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    mem,
    sync::atomic::Ordering,
};
use switch::{Role, Scope};

const SLICE: u64 = 1024;
const CLEANUP_FUEL: u64 = 100_000;
type TaskId = u32;
type ScopeId = u64;

#[derive(Clone, Default)]
struct Registers {
    stack: Vec<Value>,
    locals: Vec<Value>,
    frames: Vec<Frame>,
    partial_steps: u64,
    span: Span,
    start: Option<(Value, Value)>,
}
impl Registers {
    fn swap(&mut self, vm: &mut Vm) {
        mem::swap(&mut self.stack, &mut vm.stack);
        mem::swap(&mut self.locals, &mut vm.locals);
        mem::swap(&mut self.frames, &mut vm.frames);
        mem::swap(&mut self.partial_steps, &mut vm.partial_steps);
        mem::swap(&mut self.span, &mut vm.span);
    }
    fn roots(&self, out: &mut Vec<Value>) {
        out.extend(&self.stack);
        out.extend(&self.locals);
        if let Some((f, x)) = self.start {
            out.extend([f, x]);
        }
        out.extend(self.frames.iter().flat_map(Frame::roots));
    }
}

#[derive(Clone)]
enum Wait {
    Away(Arc<AtomicBool>),
    Routed(Ticket, BTreeSet<WorkerId>),
    Scope(ScopeId),
    Await(TaskId),
    Channel {
        cases: Vec<Case>,
        select: bool,
        ticket: u64,
    },
    Timer(TimerTicket, u64),
    Host(u64),
}
#[derive(Clone)]
struct Task {
    proxy: Option<Ticket>,
    guest: Option<(WorkerId, TaskId, Arc<AtomicBool>)>,
    completion: Option<RuntimeResult<Option<Value>>>,
    scope: ScopeId,
    role: Role,
    regs: Registers,
    wait: Option<Wait>,
    cancelled: bool,
    joiners: VecDeque<TaskId>,
    remaining: u64,
}
impl Task {
    fn guest_cancelled(&self) -> bool {
        self.guest
            .as_ref()
            .is_some_and(|(_, _, flag)| flag.load(Ordering::Acquire))
    }
    fn new(scope: ScopeId, role: Role, regs: Registers) -> Self {
        Self {
            proxy: None,
            guest: None,
            completion: None,
            scope,
            role,
            regs,
            wait: None,
            cancelled: false,
            joiners: Default::default(),
            remaining: SLICE,
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct Scheduler {
    replies: VecDeque<TaskId>,
    next_task: TaskId,
    next_scope: ScopeId,
    next_ticket: u64,
    tasks: BTreeMap<TaskId, Task>,
    ready: VecDeque<TaskId>,
    scopes: BTreeMap<ScopeId, Scope>,
    clocks: ClockTable,
    authorities: FlowTable,
    host: HostRequests,
    pub(super) interrupted: bool,
    last_trap: Option<Trap>,
}
impl Scheduler {
    pub(super) fn roots(&self) -> Vec<Value> {
        let mut out = Vec::new();
        for task in self.tasks.values() {
            if let Some(Ok(Some(v))) = task.completion {
                out.push(v);
            }
            task.regs.roots(&mut out);
            if let Role::Fork(handle) = task.role {
                out.push(Value::Heap(handle));
            }
            if let Some(Wait::Channel { cases, .. }) = &task.wait {
                for case in cases {
                    out.push(Value::Heap(case.channel));
                    out.extend(case.send);
                }
            }
        }
        for scope in self.scopes.values() {
            out.extend(scope.hooks.iter().map(|&(_, hook)| hook));
            out.extend(scope.value);
        }
        out
    }
    fn task(&mut self, id: TaskId) -> &mut Task {
        self.tasks.get_mut(&id).unwrap()
    }
    fn wake(&mut self, id: TaskId, value: Value) {
        let task = self.task(id);
        assert!(task.wait.take().is_some());
        task.regs.stack.push(value);
        if task.proxy.is_some() {
            self.replies.push_back(id)
        } else {
            self.ready.push_back(id);
        }
    }
}

enum Action {
    Return(Value),
    Call(Value, Value),
    Yield,
    Park(Wait),
}

impl Vm {
    fn owner(&self, v: Value) -> WorkerId {
        match self.object(v) {
            Ok((_, Object::Remote(h))) => h.owner,
            _ => self.worker.id,
        }
    }
    fn route_ticket(&mut self, id: TaskId) -> RuntimeResult<Ticket> {
        Ok(Ticket {
            worker: self.worker.id,
            task: id,
            number: self.ticket()?,
            claim: Default::default(),
            cancelled: self.scheduler.tasks[&id]
                .guest
                .as_ref()
                .map(|(_, _, flag)| flag.clone()),
            index: None,
        })
    }
    fn route(
        &mut self,
        owner: WorkerId,
        ticket: Ticket,
        op: PrimId,
        args: &[Value],
    ) -> RuntimeResult<Option<Value>> {
        if owner == self.worker.id {
            return self.owner_op(ticket, op, args);
        }
        let args = self.pack(args)?;
        self.rpc(
            owner,
            Call::Op {
                ticket,
                op,
                args,
                span: self.span,
            },
        )
    }
    pub(in crate::vm) fn owner_op(
        &mut self,
        ticket: Ticket,
        op: PrimId,
        args: &[Value],
    ) -> RuntimeResult<Option<Value>> {
        if ticket.revoked() {
            return Err(self.trap("execution cancelled"));
        }
        if router::host_op(op) {
            return self.primitive(op, args);
        }
        let id = self.reserve_task()?;
        let action = if ticket.index.is_some() {
            self.register_arm(id, args)?
        } else {
            self.local_action(id, op, args)?
        };
        match action {
            Action::Return(v) | Action::Call(_, v) => Ok(Some(v)),
            Action::Yield => Ok(Some(Value::Unit)),
            Action::Park(wait) => {
                let mut proxy = Task::new(0, Role::Body, Registers::default());
                proxy.regs.span = self.span;
                let revoked = ticket.revoked();
                proxy.proxy = Some(ticket);
                proxy.wait = Some(wait);
                self.scheduler.tasks.insert(id, proxy);
                if revoked {
                    // The primitive already linked its wait. Undo it before
                    // acknowledging registration to the caller.
                    self.cancel_tasks(vec![id]);
                    return Err(self.trap("execution cancelled"));
                }
                Ok(None)
            }
        }
    }
    fn revoke(&mut self, ticket: Ticket, owners: BTreeSet<WorkerId>) {
        ticket.claim.win();
        for owner in owners {
            if owner == self.worker.id {
                self.revoke_proxies()
            } else {
                self.worker
                    .pool
                    .as_ref()
                    .unwrap()
                    .request(owner, Request::Revoke)
            }
        }
    }
    pub(in crate::vm) fn revoke_proxies(&mut self) {
        let stale: Vec<_> = self
            .scheduler
            .tasks
            .iter()
            .filter_map(|(&id, t)| {
                (t.wait.is_some() && t.proxy.as_ref().is_some_and(Ticket::revoked)).then_some(id)
            })
            .collect();
        self.cancel_tasks(stale);
    }
    fn send_replies(&mut self) {
        while let Some(id) = self.scheduler.replies.pop_front() {
            let mut task = self.scheduler.tasks.remove(&id).unwrap();
            let ticket = task.proxy.unwrap();
            let v = task.regs.stack.pop().unwrap();
            if ticket.worker == self.worker.id {
                self.receive_reply(ticket, Ok(v));
            } else {
                let result = self.pack(&[v]);
                self.worker
                    .pool
                    .as_ref()
                    .unwrap()
                    .event(ticket.worker, Event::Wake(ticket, result));
            }
        }
    }
    fn receive_reply(&mut self, key: Ticket, result: RuntimeResult<Value>) {
        let Some(task) = self.scheduler.tasks.get_mut(&key.task) else {
            return;
        };
        if !matches!(&task.wait,Some(Wait::Routed(t,_)) if t.number==key.number) {
            return;
        }
        let Some(Wait::Routed(ticket, owners)) = task.wait.take() else {
            unreachable!()
        };
        match result {
            Ok(v) => task.regs.stack.push(v),
            Err(e) => task.completion = Some(Err(e)),
        }
        self.scheduler.ready.push_back(key.task);
        self.revoke(ticket, owners);
    }
    fn ticket(&mut self) -> RuntimeResult<u64> {
        let ticket = self.scheduler.next_ticket;
        self.scheduler.next_ticket = ticket
            .checked_add(1)
            .ok_or_else(|| self.trap("ticket IDs exhausted"))?;
        Ok(ticket)
    }
    fn reserve_task(&mut self) -> RuntimeResult<TaskId> {
        let id = self.scheduler.next_task;
        self.scheduler.next_task = id
            .checked_add(1)
            .ok_or_else(|| self.trap("fiber IDs exhausted"))?;
        Ok(id)
    }
    /// Original diagnostic before conversion to a language FiberError.
    pub fn last_fiber_trap(&self) -> Option<&Trap> {
        self.scheduler.last_trap.as_ref()
    }

    fn adt(&mut self, ty: TypeId, tag: u16, fields: Vec<Value>) -> Value {
        self.heap.alloc(Object::Adt(CtorId { ty, tag }, fields))
    }
    fn object(&self, value: Value) -> RuntimeResult<(GcId, &Object)> {
        if let Value::Heap(id) = value {
            Ok((id, self.heap.get(id)))
        } else {
            Err(self.trap("expected handle"))
        }
    }
    fn request_action(&mut self, id: TaskId, op: PrimId, args: &[Value]) -> RuntimeResult<Action> {
        use PrimId::*;
        // Serialize probe + install as one transaction. No worker holds this
        // gate while parked; the owner still performs every queue mutation.
        let pool = self.worker.pool.clone();
        let _gate = if matches!(
            op,
            ChanSend | ChanRecv | ChanTrySend | ChanTryRecv | ChanClose | Select
        ) {
            pool.as_ref().map(|p| loop {
                if let Ok(lock) = p.channels.try_lock() {
                    break lock;
                }
                self.pump();
            })
        } else {
            None
        };
        // A guest's owner can cancel it during an RPC, before Scan runs.
        let task = self.scheduler.task(id);
        if task.cancelled || task.guest_cancelled() {
            task.cancelled = true;
            return Ok(Action::Yield);
        }
        let owner = match op {
            WithEnv => WorkerId(0),
            _ if router::host_op(op) => WorkerId(0),
            FiberAwait | FiberCancel | ChanClose | ChanSend | ChanRecv | ChanTrySend
            | ChanTryRecv | FlowRead | FlowReadUntil | FlowWrite | FlowClose | FlowCloseSource
            | ClockNowMs | ClockSleepMs | MockContents | FsSubdir | FsRead | FsWrite
            | NetConnect | NetListen | NetLocalAddr | NetAccept | NetClose => self.owner(args[0]),
            _ => self.worker.id,
        };
        if owner != self.worker.id {
            let ticket = self.route_ticket(id)?;
            let values = if op == WithEnv {
                &[Value::Unit][..]
            } else {
                args
            };
            return Ok(match self.route(owner, ticket.clone(), op, values)? {
                Some(env) if op == WithEnv => Action::Call(args[0], env),
                Some(_) if op == ClockSleepMs && args[1] == Value::Int(0) => Action::Yield,
                Some(v) => Action::Return(v),
                None => Action::Park(Wait::Routed(ticket, BTreeSet::from([owner]))),
            });
        }
        self.local_action(id, op, args)
    }
    fn local_action(&mut self, id: TaskId, op: PrimId, args: &[Value]) -> RuntimeResult<Action> {
        use PrimId::*;
        match op {
            WithSwitch | SwitchOnRelease | FiberFork | FiberForkDaemon | FiberAwait
            | FiberCancel | FiberYield => self.switch_op(id, op, args),
            ChanMake | ChanClose | ChanSend | ChanRecv | ChanTrySend | ChanTryRecv | Select => {
                self.channel_op(id, op, args)
            }
            _ => self.capability_op(id, op, args),
        }
    }
    fn turn(&mut self, id: TaskId, remaining: &mut u64) -> RuntimeResult<Option<Value>> {
        if let Some((f, arg)) = self.scheduler.task(id).regs.start.take() {
            self.dispatch(f, arg, 0)?;
        }
        loop {
            if let Some(v) = self.budgeted_slice(remaining)? {
                return Ok(Some(v));
            }
            let Some((op, args)) = self.request.take() else {
                return Ok(None);
            };
            let action = self.request_action(id, op, &args);
            // Revocation can reach the owner before this guest's Scan event.
            // Complete it as Cancelled rather than failing the whole switch.
            if matches!(&action, Err(e) if e.message == "execution cancelled")
                && self.scheduler.tasks[&id].guest_cancelled()
            {
                self.scheduler.task(id).cancelled = true;
                return Ok(None);
            }
            match action? {
                Action::Return(v) => self.stack.push(v),
                Action::Call(f, arg) => self.dispatch(f, arg, self.stack.len())?,
                Action::Yield => {
                    self.stack.push(Value::Unit);
                    return Ok(None);
                }
                Action::Park(wait) => {
                    // A reciprocal RPC may have cancelled the running caller
                    // while its owner was acknowledging a new wait.
                    if self.scheduler.tasks[&id].cancelled {
                        if let Wait::Routed(ticket, owners) = wait {
                            self.revoke(ticket, owners);
                        }
                        return Ok(None);
                    }
                    self.scheduler.task(id).wait = Some(wait);
                    return Ok(None);
                }
            }
            if self.scheduler.tasks[&id].cancelled {
                return Ok(None);
            }
        }
    }
    fn swap_task(&mut self, id: TaskId) {
        let mut regs = mem::take(&mut self.scheduler.task(id).regs);
        regs.swap(self);
        self.scheduler.task(id).regs = regs;
    }
    pub(super) fn schedule(&mut self) -> RuntimeResult<Value> {
        self.scheduler.last_trap = None;
        let body = self.reserve_task()?;
        let root = self.open_scope(None)?;
        self.scheduler
            .tasks
            .insert(body, Task::new(root, Role::Body, Registers::default()));
        self.scheduler.scope(root).normal.insert(body);
        self.swap_task(body);
        self.scheduler.ready.push_back(body);
        let result = self.worker_loop(Some(root), self.scheduler.tasks[&body].regs.span);
        if self.worker.imported {
            // Drain only reachable proxies. The result has left the task stack.
            self.collect(result.as_ref().ok().copied().as_slice());
        }
        let drain = self.drain_handles();
        self.stop_pool();
        result.and_then(|v| drain.map(|()| v))
    }
    pub(in crate::vm) fn peer_loop(&mut self) {
        let _ = self.worker_loop(None, Span::default());
    }
    fn begin_guest(&mut self, job: Job) -> Option<TaskId> {
        let start = self
            .reserve_task()
            .and_then(|id| self.unpack(job.thunk).map(|v| (id, v[0])));
        let (id, f) = match start {
            Ok(pair) => pair,
            Err(e) => {
                self.worker
                    .pool
                    .as_ref()
                    .unwrap()
                    .event(job.owner, Event::Done(job.task, Err(e), None));
                return None;
            }
        };
        self.span = job.span;
        self.start_task(id, 0, Role::Body, f, Value::Unit);
        let task = self.scheduler.task(id);
        task.cancelled = job.cancelled.load(Ordering::Acquire);
        task.guest = Some((job.owner, job.task, job.cancelled));
        Some(id)
    }
    fn handle_event(&mut self, event: Event, abort: &mut Option<Trap>, last_span: Span) {
        match event {
            Event::Advance(delta) => self.advance_timers(delta),
            // The next scheduler turn polls replies in ticket order.
            Event::HostReady => {}
            Event::Scan => {
                let ids = self
                    .scheduler
                    .tasks
                    .iter()
                    .filter_map(|(&id, t)| t.guest_cancelled().then_some(id))
                    .collect();
                self.cancel_tasks(ids);
            }
            Event::Done(id, result, trap) => {
                let result = result.and_then(|v| {
                    v.map(|g| self.unpack(g).map(|values| values[0]))
                        .transpose()
                });
                if trap.is_some() {
                    self.scheduler.last_trap = trap;
                }
                let task = self.scheduler.task(id);
                task.wait = None;
                task.completion = Some(result);
                self.scheduler.ready.push_back(id);
            }
            Event::Wake(ticket, result) => {
                let result = result.and_then(|g| self.unpack(g).map(|values| values[0]));
                self.receive_reply(ticket, result);
            }
            Event::Abort(e) => {
                abort.get_or_insert(e);
            }
            Event::Deadlock => {
                if abort.is_none() {
                    *abort = Some(Trap {
                        span: last_span,
                        message: "scheduler deadlock".into(),
                    });
                } else {
                    self.abort_blocked_cleanup();
                    self.worker.pool.as_ref().unwrap().cancel_cleanup();
                }
            }
            Event::Cleanup => self.abort_blocked_cleanup(),
        }
    }
    fn worker_loop(&mut self, root: Option<ScopeId>, mut last_span: Span) -> RuntimeResult<Value> {
        let mut abort = None;
        let mut saved_budget = None;
        // The first bytecode turn owns the existing cross-evaluation poll
        // phase. Polling before it would report a stale initializer span.
        let mut first_turn = true;
        // Mirror Vm::collect's adaptive thresholds for RPC-only stretches.
        const MIN_OBJECTS: usize = 1024;
        const MIN_BYTES: usize = 2 * 1024 * 1024;
        let mut service_objects = MIN_OBJECTS;
        let mut service_bytes = MIN_BYTES;
        loop {
            if !first_turn
                && abort.is_none()
                && self
                    .cancel
                    .as_ref()
                    .is_some_and(|c| c.load(Ordering::Relaxed))
            {
                abort = Some(Trap {
                    span: last_span,
                    message: "execution interrupted".into(),
                });
            }
            first_turn = false;
            if abort.is_none()
                && self.fuel == Some(0)
                && self.scheduler.ready.is_empty()
                && self.worker.pool.is_none()
            {
                abort = Some(Trap {
                    span: last_span,
                    message: "execution fuel exhausted".into(),
                });
            }
            if let Some(trap) = abort.as_ref().filter(|_| saved_budget.is_none()) {
                if let Some(pool) = &self.worker.pool {
                    pool.fail(trap.clone());
                }
                saved_budget = Some((self.fuel.replace(CLEANUP_FUEL), self.cancel.take()));
                if let Some(root) = root {
                    self.cancel_scope(root);
                }
                let guests = self
                    .scheduler
                    .tasks
                    .iter()
                    .filter_map(|(&id, t)| t.guest.is_some().then_some(id))
                    .collect();
                self.cancel_tasks(guests);
            }
            self.poll_completions();
            self.send_replies();
            let next = if self.worker.pool.is_some() {
                let mut ready = mem::take(&mut self.scheduler.ready);
                let work = self.pool_work(&mut ready, self.idle_state());
                self.scheduler.ready = ready;
                match work {
                    Work::Service(request) => {
                        self.serve_worker(request);
                        // Only the outer loop is a safe point: reciprocal
                        // RPCs in pump() may hold unrooted bytecode arguments.
                        if self.heap.live() > service_objects
                            || self.heap.live_bytes() > service_bytes
                        {
                            self.collect(&[]);
                            service_objects = self.heap.live().saturating_mul(2).max(MIN_OBJECTS);
                            service_bytes = self.heap.live_bytes().saturating_mul(2).max(MIN_BYTES);
                        }
                        continue;
                    }
                    Work::Event(event) => {
                        self.handle_event(event, &mut abort, last_span);
                        continue;
                    }
                    Work::Stop => return Ok(Value::Unit),
                    Work::Poll => continue,
                    Work::Start(job) => match self.begin_guest(job) {
                        Some(id) => Some(id),
                        None => continue,
                    },
                    Work::Run(id) => Some(id),
                }
            } else {
                self.scheduler.ready.pop_front()
            };
            let Some(id) = next else {
                if self.idle() {
                    continue;
                }
                if abort.is_none() {
                    abort = Some(Trap {
                        span: last_span,
                        message: "scheduler deadlock".into(),
                    });
                } else {
                    self.abort_blocked_cleanup();
                }
                continue;
            };
            self.swap_task(id);
            let mut remaining = self.scheduler.tasks[&id].remaining;
            let mut result = if self.scheduler.tasks[&id].cancelled {
                Ok(None)
            } else if let Some(result) = self.scheduler.task(id).completion.take() {
                result
            } else {
                self.turn(id, &mut remaining)
            };
            last_span = self.span;
            if mem::take(&mut self.scheduler.interrupted) {
                let error = result.as_mut().unwrap_err();
                if abort.is_some() {
                    error.message = "cleanup fuel exhausted".into();
                } else {
                    self.scheduler.ready.push_front(id);
                    self.swap_task(id);
                    abort = Some(error.clone());
                    continue;
                }
                abort = Some(error.clone());
            }
            let task = self.scheduler.task(id);
            if !task.cancelled && matches!(result, Ok(None)) {
                task.remaining = SLICE;
                match task.wait {
                    Some(Wait::Scope(child)) => {
                        // Entering a dynamic scope continues the same turn.
                        let next = *self.scheduler.scopes[&child].normal.first().unwrap();
                        if remaining > 0 {
                            self.scheduler.task(next).remaining = remaining;
                            self.scheduler.ready.push_front(next);
                        } else {
                            self.scheduler.ready.push_back(next);
                        }
                    }
                    None => self.scheduler.ready.push_back(id),
                    _ => {}
                }
                self.swap_task(id);
                continue;
            }
            self.stack.clear();
            self.frames.clear();
            self.locals.clear();
            self.partial_steps = 0;
            self.request = None;
            if let Some(outcome) = self.finish_task(id, result) {
                self.send_replies();
                self.revoke_proxies();
                if let Some((fuel, cancel)) = saved_budget {
                    self.fuel = if abort
                        .as_ref()
                        .is_some_and(|e| e.message == "execution fuel exhausted")
                    {
                        Some(0)
                    } else {
                        fuel
                    };
                    self.cancel = cancel;
                }
                debug_assert!(self.scheduler.tasks.is_empty() && self.scheduler.ready.is_empty());
                debug_assert!(!self.scheduler.clocks.has_pending_timers());
                return abort.map_or(outcome, Err);
            }
        }
    }
}
