use super::*;

#[derive(Clone, Copy)]
pub(super) enum Role {
    Body,
    Fork(GcId),
    Release,
}

// A scope's parent edge is the continuation parked on it. Closed scopes
// leave the table entirely; a handle's monotone ID can never reopen one.
#[derive(Clone, Default)]
pub(super) struct Scope {
    caller: Option<TaskId>,
    pub(super) normal: BTreeSet<TaskId>,
    daemons: BTreeSet<TaskId>,
    cancelling: bool,
    failure: Option<Trap>,
    pub(super) value: Option<Value>,
    pub(super) hooks: Vec<(TaskId, Value)>,
}
impl Scheduler {
    pub(super) fn scope(&mut self, id: ScopeId) -> &mut Scope {
        self.scopes.get_mut(&id).unwrap()
    }
}
impl Vm {
    pub(super) fn open_scope(&mut self, caller: Option<TaskId>) -> RuntimeResult<ScopeId> {
        let id = self.scheduler.next_scope;
        self.scheduler.next_scope = id
            .checked_add(1)
            .ok_or_else(|| self.trap("switch IDs exhausted"))?;
        self.scheduler.scopes.insert(
            id,
            Scope {
                caller,
                ..Default::default()
            },
        );
        Ok(id)
    }
    pub(super) fn start_task(
        &mut self,
        id: TaskId,
        scope: ScopeId,
        role: Role,
        f: Value,
        arg: Value,
    ) {
        self.scheduler.tasks.insert(
            id,
            Task::new(
                scope,
                role,
                Registers {
                    span: self.span,
                    start: Some((f, arg)),
                    ..Default::default()
                },
            ),
        );
    }
    pub(super) fn switch_op(
        &mut self,
        id: TaskId,
        op: PrimId,
        args: &[Value],
    ) -> RuntimeResult<Action> {
        use PrimId::*;
        match op {
            WithSwitch => {
                let body = self.reserve_task()?;
                let scope = self.open_scope(Some(id))?;
                let handle = self.heap.alloc(Object::Switch(scope));
                self.start_task(body, scope, Role::Body, args[0], handle);
                self.scheduler.scope(scope).normal.insert(body);
                Ok(Action::Park(Wait::Scope(scope)))
            }
            FiberFork | FiberForkDaemon | SwitchOnRelease => {
                let Object::Switch(scope) = *self.object(args[0])?.1 else {
                    return Err(self.trap("expected Switch"));
                };
                match self.scheduler.scopes.get(&scope) {
                    None => return Err(self.trap("switch is closed")),
                    Some(s) if s.cancelling => return Err(self.trap("switch is cancelling")),
                    _ => {}
                }
                // Reserve release IDs up front so exhaustion cannot interrupt cleanup.
                let child = self.reserve_task()?;
                if op == SwitchOnRelease {
                    self.scheduler.scope(scope).hooks.push((child, args[1]));
                    return Ok(Action::Return(Value::Unit));
                }
                let thunk = if self.worker.enabled() {
                    match crate::vm::workers::export_value(
                        &self.heap,
                        self.worker.id,
                        &mut self.worker.leases,
                        args[1],
                    ) {
                        Err(TransferError::LocalSwitchCaptured) => None,
                        Err(e) => return Err(self.trap(format!("cannot export fork: {e:?}"))),
                        Ok(graph) => {
                            self.start_pool()?;
                            self.retain_forwarded(&graph);
                            Some(graph)
                        }
                    }
                } else {
                    None
                };
                let value = self.heap.alloc(Object::Fiber(child, None));
                let Value::Heap(handle) = value else {
                    unreachable!()
                };
                self.start_task(child, scope, Role::Fork(handle), args[1], Value::Unit);
                let owner = self.scheduler.scope(scope);
                if op == FiberFork {
                    owner.normal.insert(child);
                } else {
                    owner.daemons.insert(child);
                }
                if let Some(thunk) = thunk {
                    let cancelled = Arc::new(AtomicBool::new(false));
                    let task = self.scheduler.task(child);
                    task.regs.start = None;
                    task.wait = Some(Wait::Away(cancelled.clone()));
                    self.worker.pool.as_ref().unwrap().enqueue(Job {
                        owner: self.worker.id,
                        task: child,
                        thunk,
                        span: self.span,
                        cancelled,
                    });
                } else {
                    self.scheduler.ready.push_back(child);
                }
                Ok(Action::Return(value))
            }
            FiberAwait | FiberCancel => {
                let Object::Fiber(target, result) = *self.object(args[0])?.1 else {
                    return Err(self.trap("expected Fiber"));
                };
                if op == FiberCancel {
                    if result.is_none() {
                        self.cancel_tasks(vec![target]);
                    }
                    Ok(Action::Return(Value::Unit))
                } else if let Some(value) = result {
                    Ok(Action::Return(value))
                } else {
                    self.scheduler.task(target).joiners.push_back(id);
                    Ok(Action::Park(Wait::Await(target)))
                }
            }
            FiberYield => Ok(Action::Yield),
            _ => unreachable!(),
        }
    }
    fn begin_cancel(&mut self, scope: ScopeId, pending: &mut Vec<TaskId>) {
        let s = self.scheduler.scope(scope);
        if s.cancelling {
            return;
        }
        s.cancelling = true;
        pending.extend(&s.normal);
        pending.extend(&s.daemons);
    }
    pub(super) fn cancel_scope(&mut self, scope: ScopeId) {
        let mut pending = vec![];
        self.begin_cancel(scope, &mut pending);
        self.cancel_tasks(pending);
    }
    // Revoke the entire subtree before another bytecode instruction can run.
    // Ready fibers already have a queue slot. Callers waiting for a nested
    // drain keep their edge until the last masked release has returned.
    pub(super) fn cancel_tasks(&mut self, mut pending: Vec<TaskId>) {
        let mut scan = false;
        while let Some(id) = pending.pop() {
            let task = self.scheduler.task(id);
            if task.cancelled {
                continue;
            }
            task.cancelled = true;
            match task.wait.take() {
                Some(Wait::Away(flag)) => {
                    flag.store(true, Ordering::Release);
                    task.wait = Some(Wait::Away(flag));
                    scan = true;
                    continue;
                }
                Some(Wait::Routed(ticket, owners)) => self.revoke(ticket, owners),
                None => continue,
                Some(Wait::Scope(scope)) => {
                    task.wait = Some(Wait::Scope(scope));
                    self.begin_cancel(scope, &mut pending);
                    continue;
                }
                Some(Wait::Timer(ticket, ..)) => {
                    self.scheduler.clocks.cancel_ticket(ticket);
                }
                Some(Wait::Channel { cases, ticket, .. }) => self.unlink_cases(id, ticket, &cases),
                Some(Wait::Await(target)) => {
                    self.scheduler.task(target).joiners.retain(|&x| x != id)
                }
                Some(Wait::Host(_)) => self.cancel_host(id),
            }
            if self.scheduler.tasks[&id].proxy.is_some() {
                self.scheduler.tasks.remove(&id);
            } else {
                self.scheduler.ready.push_back(id);
            }
        }
        if scan {
            self.worker.pool.as_ref().unwrap().scan();
        }
    }
    pub(super) fn abort_blocked_cleanup(&mut self) {
        let ids = self
            .scheduler
            .tasks
            .iter()
            .filter_map(|(&id, t)| {
                (t.proxy.is_none() && !matches!(t.wait, Some(Wait::Scope(_)))).then_some(id)
            })
            .collect();
        self.cancel_tasks(ids);
    }
    fn fiber_result(&mut self, value: Option<Value>, failure: Option<&Trap>) -> Value {
        if let Some(error) = failure {
            let msg = self.string(error.message.clone());
            let trapped = self.adt(prims::FIBER_ERROR, 0, vec![msg]);
            self.adt(prims::RESULT, 0, vec![trapped])
        } else if let Some(value) = value {
            self.result(Ok(value))
        } else {
            let cancelled = self.adt(prims::FIBER_ERROR, 1, vec![]);
            self.adt(prims::RESULT, 0, vec![cancelled])
        }
    }
    pub(super) fn finish_task(
        &mut self,
        id: TaskId,
        result: RuntimeResult<Option<Value>>,
    ) -> Option<RuntimeResult<Value>> {
        let task = self.scheduler.tasks.remove(&id).unwrap();
        if let Some((owner, target, _)) = task.guest {
            let result = result.and_then(|v| v.map(|x| self.pack(&[x])).transpose());
            let trap = self.scheduler.last_trap.take();
            self.worker
                .pool
                .as_ref()
                .unwrap()
                .event(owner, Event::Done(target, result, trap));
            return None;
        }
        let scope = task.scope;
        let owner = self.scheduler.scope(scope);
        owner.normal.remove(&id);
        owner.daemons.remove(&id);
        let value = result.as_ref().ok().copied().flatten();
        match task.role {
            Role::Body => owner.value = value,
            Role::Release => {}
            Role::Fork(handle) => {
                let outcome = self.fiber_result(value, result.as_ref().err());
                self.heap.update_handle(handle, |object| {
                    let Object::Fiber(_, slot) = object else {
                        unreachable!()
                    };
                    assert!(slot.replace(outcome).is_none());
                });
                for waiter in task.joiners {
                    self.scheduler.wake(waiter, outcome);
                }
            }
        }
        if let Err(trap) = result {
            self.scheduler.last_trap = Some(trap.clone());
            self.scheduler.scope(scope).failure.get_or_insert(trap);
            self.cancel_scope(scope);
        }
        if !self.scheduler.scopes[&scope].normal.is_empty() {
            return None;
        }
        if !self.scheduler.scopes[&scope].daemons.is_empty() {
            self.cancel_scope(scope);
            return None;
        }
        let owner = self.scheduler.scope(scope);
        owner.cancelling = true;
        if let Some((release, hook)) = owner.hooks.pop() {
            // Not in either child set: cancellation cannot target a release.
            self.start_task(release, scope, Role::Release, hook, Value::Unit);
            self.scheduler.ready.push_back(release);
            return None;
        }
        let closed = self.scheduler.scopes.remove(&scope).unwrap();
        if let Some(caller) = closed.caller {
            let outcome = self.fiber_result(closed.value, closed.failure.as_ref());
            self.scheduler.wake(caller, outcome);
            None
        } else {
            Some(match closed.failure {
                Some(trap) => Err(trap),
                None => closed.value.ok_or_else(|| self.trap("execution cancelled")),
            })
        }
    }
}
