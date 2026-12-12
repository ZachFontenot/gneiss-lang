use super::*;

#[derive(Clone, Copy)]
pub(super) struct Case {
    pub(super) channel: GcId,
    pub(super) send: Option<Value>,
}
// One registration per alternative, ordered by arrival then case index.
type Registration = (u64, usize, TaskId);
#[derive(Clone, Default, Debug)]
pub struct Channel {
    capacity: usize,
    closed: bool,
    buffer: VecDeque<Value>,
    sends: BTreeSet<Registration>,
    receives: BTreeSet<Registration>,
}
impl Channel {
    pub(crate) fn values(&self) -> impl Iterator<Item = &Value> {
        self.buffer.iter()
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
    // The caller hasn't registered yet, so even a select containing both
    // directions on this channel can never rendezvous with itself.
    fn commit(&mut self, case: Case) -> Option<(Option<Value>, Option<Registration>)> {
        if let Some(payload) = case.send {
            if self.closed {
                return Some((None, None));
            }
            if let Some(receiver) = self.receives.first() {
                return Some((Some(Value::Unit), Some(*receiver)));
            }
            if self.buffer.len() == self.capacity {
                return None;
            }
            self.buffer.push_back(payload);
            Some((Some(Value::Unit), None))
        } else {
            let buffered = self.buffer.pop_front();
            let sender = self.sends.first().copied();
            (buffered.is_some() || sender.is_some() || self.closed).then_some((buffered, sender))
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
            (id, Object::Chan(_)) => Ok(id),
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
    fn win(&mut self, (ticket, index, id): Registration, value: Option<Value>) -> Option<Value> {
        let Some(Wait::Channel { cases, select, .. }) = self.scheduler.task(id).wait.take() else {
            unreachable!()
        };
        let case = cases[index];
        self.unlink_cases(id, ticket, &cases);
        let result = self.channel_result(value, select.then_some((index, case)));
        self.scheduler.task(id).regs.stack.push(result);
        self.scheduler.ready.push_back(id);
        case.send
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
                self.win(reg, None);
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
        for (index, &case) in cases.iter().enumerate() {
            let Some((mut value, peer)) = self.channel(case.channel, |c| c.commit(case)) else {
                continue;
            };
            if let Some(peer) = peer {
                if let Some(payload) = self.win(peer, Some(case.send.unwrap_or(Value::Unit))) {
                    if value.is_some() {
                        self.channel(case.channel, |c| c.buffer.push_back(payload));
                    } else {
                        value = Some(payload);
                    }
                }
            }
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
        let ticket = self.scheduler.ticket();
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
