use super::*;

pub(super) enum Role {
    Root,
    Body,
    Child(Owned),
    Release,
}
#[derive(Default)]
pub(super) struct Scope {
    caller: Id,
    normal: BTreeSet<Id>,
    daemons: BTreeSet<Id>,
    cancelling: bool,
    hooks: Vec<(Id, Owned, u32)>,
    failure: Option<RtTrap>,
    value: Option<Owned>,
}
impl Outcome {
    fn result(self) -> Owned {
        Owned(match self {
            Self::Value(v) => adt(1, vec![v.take()]),
            Self::Failed(t) => adt(0, vec![adt(0, vec![encode_string(t.message)])]),
            Self::Cancelled => adt(0, vec![encode_nullary(1)]),
        })
    }
}
impl State {
    pub(super) fn spawn(&mut self, worker: usize, key: Id, scope: Id, role: Role, start: Start) {
        let body = matches!(role, Role::Body);
        let mut stealable = matches!(role, Role::Child(_));
        // Seed each new peer once. Without this, a fast producer
        // can drain every short job before the OS starts its peers.
        let worker = if stealable && self.seeded < self.ready.len() {
            self.seeded += 1;
            stealable = false;
            self.seeded - 1
        } else {
            worker
        };
        self.tasks.insert(
            key,
            Task {
                scope,
                role,
                start: Some(start),
                worker,
                reply: Ok(unit()),
                cancelled: Arc::new(AtomicBool::new(false)),
                wait: None,
                joiners: VecDeque::new(),
                remaining: SLICE,
            },
        );
        self.update_solo();
        if body {
            self.push_ready_front(worker, key);
        } else {
            self.push_ready_back(worker, key, stealable);
        }
    }
    pub(super) fn switch(
        &mut self,
        pool: &Arc<Pool>,
        key: Id,
        req: Request,
    ) -> Result<Option<Owned>, &'static str> {
        use Op::*;
        match req.op {
            Switch(f) => {
                let scope = self.fresh()?;
                self.scopes.insert(
                    scope,
                    Scope {
                        caller: key,
                        normal: BTreeSet::from([scope]),
                        ..Default::default()
                    },
                );
                self.task(key).wait = Some(Wait::Scope(scope));
                self.spawn(
                    self.tasks[&key].worker,
                    scope,
                    scope,
                    Role::Body,
                    Start::Call(Owned(dup(f)), self.handle(scope), req.span),
                );
                Ok(None)
            }
            Fork(s, f) | Daemon(s, f) | Hook(s, f) => {
                let scope = id(s);
                let child = self.fresh()?;
                let owner = self.scopes.get_mut(&scope).ok_or("switch is closed")?;
                if owner.cancelling {
                    return Err("switch is cancelling");
                }
                let thunk = Owned(dup(f));
                match req.op {
                    Hook(..) => {
                        owner.hooks.push((child, thunk, req.span));
                        return Ok(Some(unit()));
                    }
                    Daemon(..) => owner.daemons.insert(child),
                    _ => owner.normal.insert(child),
                };
                let handle = self.handle(child);
                pool.start_peers(self);
                self.spawn(
                    self.tasks[&key].worker,
                    child,
                    scope,
                    Role::Child(handle.clone()),
                    Start::Call(thunk, unit(), req.span),
                );
                Ok(Some(handle))
            }
            Await(h) => {
                let target = id(h);
                if let Some(value) = self.done.get(&target) {
                    return Ok(Some(value.clone()));
                }
                self.task(target).joiners.push_back(key);
                self.task(key).wait = Some(Wait::Await(target));
                Ok(None)
            }
            Cancel(h) => {
                self.cancel(vec![id(h)]);
                Ok(Some(unit()))
            }
            _ => unreachable!(),
        }
    }
    fn begin_cancel(&mut self, scope: Id, pending: &mut Vec<Id>) {
        let owner = self.scopes.get_mut(&scope).unwrap();
        if !owner.cancelling {
            owner.cancelling = true;
            pending.extend(&owner.normal);
            pending.extend(&owner.daemons);
        }
    }
    pub(super) fn cancel(&mut self, mut pending: Vec<Id>) {
        while let Some(key) = pending.pop() {
            let Some(t) = self.tasks.get_mut(&key) else {
                continue;
            };
            if t.cancelled.load(Relaxed) {
                continue;
            }
            t.cancelled.store(true, Relaxed);
            match t.wait.take() {
                None => continue,
                Some(Wait::Scope(scope)) => {
                    t.wait = Some(Wait::Scope(scope));
                    self.begin_cancel(scope, &mut pending);
                    continue;
                }
                Some(Wait::Await(target)) => self.task(target).joiners.retain(|&k| k != key),
                Some(Wait::Channel(cases)) => self.unlink(key, &cases),
                Some(Wait::Timer(ticket)) => self.cancel_timer(ticket),
                Some(Wait::Io) => self.caps.cancel_io(key),
            }
            self.wake(key, Err("execution cancelled"));
        }
    }
    pub(super) fn finish(&mut self, key: Id, mut outcome: Outcome) {
        let task = self.tasks.remove(&key).unwrap();
        self.update_solo();
        if task.cancelled.load(Relaxed) {
            outcome = Outcome::Cancelled;
        }
        if matches!(task.role, Role::Root) {
            self.result = Some(outcome);
            self.notify_all();
            return;
        }
        let scope = task.scope;
        let owner = self.scopes.get_mut(&scope).unwrap();
        owner.normal.remove(&key);
        owner.daemons.remove(&key);
        let failed = if let Outcome::Failed(t) = &outcome {
            if std::env::var("GNEISS_RT_STATS").as_deref() == Ok("1") {
                let s = t.span;
                eprintln!(
                    "fiber_trap={} trap_span={}:{}..{}",
                    t.message, s.file_id, s.start, s.end
                );
            }
            owner.failure.get_or_insert_with(|| t.clone());
            true
        } else {
            false
        };
        match task.role {
            Role::Body => {
                if let Outcome::Value(v) = outcome {
                    owner.value = Some(v);
                }
            }
            Role::Child(_handle) => {
                let result = outcome.result();
                for waiter in task.joiners {
                    self.wake(waiter, Ok(result.clone()));
                }
                self.done.insert(key, result);
            }
            Role::Release => (),
            Role::Root => unreachable!(),
        }
        if failed || self.scopes[&scope].normal.is_empty() {
            let mut pending = vec![];
            self.begin_cancel(scope, &mut pending);
            self.cancel(pending);
        }
        let owner = self.scopes.get_mut(&scope).unwrap();
        if !owner.normal.is_empty() || !owner.daemons.is_empty() {
            return;
        }
        // Release tasks aren't members of either set: cancellation is masked.
        if let Some((id, f, span)) = owner.hooks.pop() {
            self.spawn(
                task.worker,
                id,
                scope,
                Role::Release,
                Start::Call(f, unit(), span),
            );
            return;
        }
        let closed = self.scopes.remove(&scope).unwrap();
        let result = match closed.failure {
            Some(t) => Outcome::Failed(t),
            None => closed.value.map_or(Outcome::Cancelled, Outcome::Value),
        };
        self.wake(closed.caller, Ok(result.result()));
    }
}
