//! Single-worker scheduler. Only the running continuation occupies the VM's
//! registers. A blocked operation owns exactly one registration (even select).
mod capabilities;
mod channel;
mod switch;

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
    scope: ScopeId,
    role: Role,
    regs: Registers,
    wait: Option<Wait>,
    cancelled: bool,
    joiners: VecDeque<TaskId>,
    remaining: u64,
}
impl Task {
    fn new(scope: ScopeId, role: Role, regs: Registers) -> Self {
        Self {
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
        self.ready.push_back(id);
    }
}

enum Action {
    Return(Value),
    Call(Value, Value),
    Yield,
    Park(Wait),
}

impl Vm {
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
            if let Some(v) = self.run_slice(remaining)? {
                return Ok(Some(v));
            }
            let Some((op, args)) = self.request.take() else {
                return Ok(None);
            };
            match self.request_action(id, op, &args)? {
                Action::Return(v) => self.stack.push(v),
                Action::Call(f, arg) => self.dispatch(f, arg, self.stack.len())?,
                Action::Yield => {
                    self.stack.push(Value::Unit);
                    return Ok(None);
                }
                Action::Park(wait) => {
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
        let mut abort = None;
        let mut saved_budget = None;
        let mut last_span = self.scheduler.tasks[&body].regs.span;
        // The first bytecode turn owns the existing cross-evaluation poll
        // phase. Polling before it would report a stale initializer span.
        let mut first_turn = true;
        loop {
            debug_assert!(!self.scheduler.scopes.is_empty());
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
            if abort.is_none() && self.fuel == Some(0) && self.scheduler.ready.is_empty() {
                abort = Some(Trap {
                    span: last_span,
                    message: "execution fuel exhausted".into(),
                });
            }
            if abort.is_some() && saved_budget.is_none() {
                saved_budget = Some((self.fuel.replace(CLEANUP_FUEL), self.cancel.take()));
                self.cancel_scope(root);
            }
            self.poll_completions();
            let Some(id) = self.scheduler.ready.pop_front() else {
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
                if let Some((fuel, cancel)) = saved_budget {
                    self.fuel = fuel;
                    self.cancel = cancel;
                }
                debug_assert!(self.scheduler.tasks.is_empty() && self.scheduler.ready.is_empty());
                debug_assert!(!self.scheduler.clocks.has_pending_timers());
                return abort.map_or(outcome, Err);
            }
        }
    }
}
