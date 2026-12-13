use super::*;
use crate::vm::workers::TransferGraph;

#[derive(Clone, Copy)]
pub(super) struct Case {
    pub(super) channel: GcId,
    pub(super) send: Option<Value>,
}
// One registration per alternative, ordered by arrival then case index.
type Registration = (u64, usize, TaskId);
enum Peer {
    Sender(Value),
    Receiver,
    Rejected,
}
#[derive(Clone, Default, Debug)]
pub struct Channel {
    alias: Option<Value>,
    capacity: usize,
    closed: bool,
    buffer: VecDeque<Value>,
    sends: BTreeSet<Registration>,
    receives: BTreeSet<Registration>,
}
impl Channel {
    pub(in crate::vm) fn alias(id: GcId) -> Box<Self> {
        Box::new(Self {
            alias: Some(Value::Heap(id)),
            ..Self::default()
        })
    }
    pub(super) fn state(&self) -> (usize, bool, Vec<Value>) {
        (
            self.capacity,
            self.closed,
            self.buffer.iter().copied().collect(),
        )
    }
    pub(super) fn restore(capacity: usize, closed: bool, values: Vec<Value>) -> Box<Self> {
        Box::new(Self {
            capacity,
            closed,
            buffer: values.into(),
            ..Self::default()
        })
    }
    pub(crate) fn values(&self) -> impl Iterator<Item = &Value> {
        self.buffer.iter().chain(self.alias.iter())
    }
    pub(crate) fn bytes(&self) -> usize {
        size_of::<Self>()
            + self.buffer.capacity() * size_of::<Value>()
            + (self.sends.len() + self.receives.len()) * size_of::<Registration>()
    }
    fn queue(&mut self, case: Case) -> &mut BTreeSet<Registration> {
        if case.send.is_some() {
            &mut self.sends
        } else {
            &mut self.receives
        }
    }
}
impl Vm {
    fn channel<T>(&mut self, id: GcId, f: impl FnOnce(&mut Channel) -> T) -> T {
        self.heap.update_handle(id, |object| {
            let Object::Chan(c) = object else {
                unreachable!()
            };
            f(c)
        })
    }
    fn channel_id(&self, v: Value) -> RuntimeResult<GcId> {
        match self.object(v)? {
            (id, Object::Chan(c)) => match c.alias {
                Some(Value::Heap(first)) => Ok(first),
                _ => Ok(id),
            },
            (id, Object::Remote(_)) => Ok(id),
            _ => Err(self.trap("expected Chan")),
        }
    }
    fn channel_result(&mut self, value: Option<Value>, selected: Option<(usize, Case)>) -> Value {
        let result = if let Some(v) = value {
            self.result(Ok(v))
        } else {
            let closed = self.adt(prims::CHAN_ERROR, 0, vec![]);
            self.adt(prims::RESULT, 0, vec![closed])
        };
        if let Some((index, case)) = selected {
            self.adt(
                prims::SELECT_RESULT,
                u16::from(case.send.is_none()),
                vec![Value::Int(index as i64), result],
            )
        } else {
            result
        }
    }
    pub(super) fn unlink_cases(&mut self, id: TaskId, ticket: u64, cases: &[Case]) {
        for (index, &case) in cases.iter().enumerate() {
            self.channel(case.channel, |c| {
                assert!(c.queue(case).remove(&(ticket, index, id)))
            });
        }
    }
    fn peer_eligible(&mut self, reg: Registration) -> bool {
        let task = &self.scheduler.tasks[&reg.2];
        if task.guest_cancelled() || task.proxy.as_ref().is_some_and(Ticket::revoked) {
            self.cancel_tasks(vec![reg.2]);
            return false;
        }
        true
    }
    fn claim_peer(&mut self, reg: Registration) -> bool {
        if !self.peer_eligible(reg) {
            return false;
        }
        let Some(proxy) = &self.scheduler.tasks[&reg.2].proxy else {
            return true;
        };
        if proxy.claim.win() {
            return true;
        }
        self.revoke_proxies();
        false
    }
    // An owner can serve a remote receive without ever running bytecode.
    // Prepare the exact reply while the FIFO head and sender are still intact.
    pub(in crate::vm) fn remote_receive(
        &mut self,
        ticket: &Ticket,
        op: PrimId,
        channel: Value,
    ) -> RuntimeResult<Option<TransferGraph>> {
        let channel = self.channel_id(channel)?;
        loop {
            if ticket.revoked() {
                return Err(self.trap("execution cancelled"));
            }
            let (front, sender) = self.channel(channel, |c| {
                (c.buffer.front().copied(), c.sends.first().copied())
            });
            // A losing select arm may still be linked until Wake arrives.
            // Skip it before inspecting its payload, but claim only after export.
            if sender.is_some_and(|reg| !self.peer_eligible(reg)) {
                continue;
            }
            let payload = front.or_else(|| {
                sender.and_then(|(_, index, id)| {
                    let Some(Wait::Channel { cases, .. }) = &self.scheduler.tasks[&id].wait else {
                        unreachable!()
                    };
                    cases[index].send
                })
            });
            let Some(payload) = payload else {
                // Closed, empty or parking: no payload to transfer.
                return Ok(None);
            };
            let mut result = self.channel_result(Some(payload), None);
            if op == PrimId::ChanTryRecv {
                result = self.option(Some(result));
            }
            let graph = self.prepare_transfer(&[result])?;
            // Cancellation may have raced a large export. Forwarded leases
            // are not retained until the commit is certain.
            if ticket.revoked() || sender.is_some_and(|reg| !self.claim_peer(reg)) {
                for h in graph.acquired_leases() {
                    self.worker.leases.release(h.lease);
                }
                continue;
            }
            self.retain_forwarded(&graph);
            self.commit_receive(channel, sender);
            return Ok(Some(graph));
        }
    }
    fn win(&mut self, (ticket, index, id): Registration, value: Option<Value>) -> Peer {
        let Some(Wait::Channel { cases, select, .. }) = self.scheduler.task(id).wait.take() else {
            unreachable!()
        };
        let case = cases[index];
        self.unlink_cases(id, ticket, &cases);
        let selected = self.scheduler.tasks[&id]
            .proxy
            .as_ref()
            .and_then(|p| p.index)
            .or(select.then_some(index));
        let result = self.channel_result(value, selected.map(|i| (i, case)));
        if self.scheduler.tasks[&id]
            .proxy
            .as_ref()
            .is_some_and(|p| p.worker != self.worker.id)
        {
            let task = self.scheduler.tasks.remove(&id).unwrap();
            let proxy = task.proxy.unwrap();
            let mut reply = self.pack(&[result]);
            if let Err(trap) = &mut reply {
                trap.span = task.regs.span;
            }
            let delivered = reply.is_ok();
            self.worker
                .pool
                .as_ref()
                .unwrap()
                .event(proxy.worker, Event::Wake(proxy, reply));
            // The trap wins the receiver's select but cannot satisfy the
            // sender. Retry the next receiver or buffer the original payload.
            if !delivered {
                return Peer::Rejected;
            }
        } else {
            let task = self.scheduler.task(id);
            task.regs.stack.push(result);
            if task.proxy.is_some() {
                self.scheduler.replies.push_back(id)
            } else {
                self.scheduler.ready.push_back(id)
            }
        }
        case.send.map_or(Peer::Receiver, Peer::Sender)
    }
    fn commit_receive(&mut self, channel: GcId, sender: Option<Registration>) -> Option<Value> {
        let buffered = self.channel(channel, |c| c.buffer.pop_front());
        if let Some(sender) = sender {
            let Peer::Sender(payload) = self.win(sender, Some(Value::Unit)) else {
                unreachable!()
            };
            if buffered.is_none() {
                return Some(payload);
            }
            self.channel(channel, |c| c.buffer.push_back(payload));
        }
        buffered
    }
    // The caller hasn't registered yet, so opposite arms of one select
    // can never rendezvous with each other.
    fn try_case(&mut self, case: Case) -> Option<Option<Value>> {
        loop {
            let Object::Chan(c) = self.heap.get(case.channel) else {
                unreachable!()
            };
            if let Some(payload) = case.send {
                if c.closed {
                    return Some(None);
                }
                if let Some(&receiver) = c.receives.first() {
                    if !self.claim_peer(receiver)
                        || matches!(self.win(receiver, Some(payload)), Peer::Rejected)
                    {
                        continue;
                    }
                } else if c.buffer.len() == c.capacity {
                    return None;
                } else {
                    self.channel(case.channel, |c| c.buffer.push_back(payload));
                }
                return Some(Some(Value::Unit));
            }
            let sender = c.sends.first().copied();
            if sender.is_none() && c.buffer.is_empty() && !c.closed {
                return None;
            }
            if sender.is_none_or(|reg| self.claim_peer(reg)) {
                return Some(self.commit_receive(case.channel, sender));
            }
        }
    }
    pub(super) fn register_arm(&mut self, id: TaskId, args: &[Value]) -> RuntimeResult<Action> {
        let case = Case {
            channel: self.channel_id(args[0])?,
            send: args.get(1).copied(),
        };
        let ticket = self.ticket()?;
        self.channel(case.channel, |c| c.queue(case).insert((ticket, 0, id)));
        Ok(Action::Park(Wait::Channel {
            cases: vec![case],
            select: true,
            ticket,
        }))
    }
    fn distributed_select(&mut self, id: TaskId, cases: &[Case]) -> RuntimeResult<Action> {
        let mut ticket = self.route_ticket(id)?;
        let mut owners = BTreeSet::new();
        // The transaction gate excludes producers throughout both passes.
        // Registration does not re-probe, even for opposite arms on one Chan.
        for install in [false, true] {
            for (index, case) in cases.iter().enumerate() {
                let channel = Value::Heap(case.channel);
                let owner = self.owner(channel);
                let args = [channel, case.send.unwrap_or(Value::Unit)];
                let op = if case.send.is_some() {
                    PrimId::ChanTrySend
                } else {
                    PrimId::ChanTryRecv
                };
                ticket.index = install.then_some(index);
                let reply = match self.route(owner, ticket.clone(), op, &args[..op.arity()]) {
                    Ok(reply) => reply,
                    Err(e) => {
                        self.revoke(ticket, owners);
                        return Err(e);
                    }
                };
                if install {
                    owners.insert(owner);
                } else if let Some(result) = self.option_value(reply.unwrap())? {
                    let tag = u16::from(case.send.is_none());
                    return Ok(Action::Return(self.adt(
                        prims::SELECT_RESULT,
                        tag,
                        vec![Value::Int(index as i64), result],
                    )));
                }
            }
        }
        Ok(Action::Park(Wait::Routed(ticket, owners)))
    }
    pub(super) fn channel_op(
        &mut self,
        id: TaskId,
        op: PrimId,
        args: &[Value],
    ) -> RuntimeResult<Action> {
        use PrimId::*;
        if op == ChanMake {
            let capacity = usize::try_from(self.int_value(&args[0])?)
                .map_err(|_| self.trap("negative channel capacity"))?;
            return Ok(Action::Return(self.heap.alloc(Object::Chan(Box::new(
                Channel {
                    capacity,
                    ..Default::default()
                },
            )))));
        }
        if op == ChanClose {
            let channel = self.channel_id(args[0])?;
            while let Some(reg) = self.channel(channel, |c| {
                c.closed = true;
                c.sends
                    .first()
                    .into_iter()
                    .chain(c.receives.first())
                    .min()
                    .copied()
            }) {
                if self.claim_peer(reg) {
                    self.win(reg, None);
                }
            }
            return Ok(Action::Return(Value::Unit));
        }
        let select = op == Select;
        let try_op = matches!(op, ChanTrySend | ChanTryRecv);
        let cases = if select {
            let choices = self.vec_ref(&args[0])?;
            if choices.is_empty() {
                return Err(self.trap("empty select"));
            }
            let mut cases = Vec::with_capacity(choices.len());
            for &choice in choices {
                let Object::Adt(ctor, fields) = self.object(choice)?.1 else {
                    return Err(self.trap("expected SelectCase"));
                };
                if ctor.ty != prims::SELECT_CASE
                    || !matches!((ctor.tag, fields.len()), (0, 2) | (1, 1))
                {
                    return Err(self.trap("expected SelectCase"));
                }
                cases.push(Case {
                    channel: self.channel_id(fields[0])?,
                    send: fields.get(1).copied(),
                });
            }
            cases
        } else {
            vec![Case {
                channel: self.channel_id(args[0])?,
                send: args.get(1).copied(),
            }]
        };
        if select
            && cases
                .iter()
                .any(|c| self.owner(Value::Heap(c.channel)) != self.worker.id)
        {
            return self.distributed_select(id, &cases);
        }
        for (index, &case) in cases.iter().enumerate() {
            let Some(value) = self.try_case(case) else {
                continue;
            };
            let result = self.channel_result(value, select.then_some((index, case)));
            return Ok(Action::Return(if try_op {
                self.option(Some(result))
            } else {
                result
            }));
        }
        if try_op {
            return Ok(Action::Return(self.option(None)));
        }
        let ticket = self.ticket()?;
        for (index, &case) in cases.iter().enumerate() {
            self.channel(case.channel, |c| c.queue(case).insert((ticket, index, id)));
        }
        Ok(Action::Park(Wait::Channel {
            cases,
            select,
            ticket,
        }))
    }
}
