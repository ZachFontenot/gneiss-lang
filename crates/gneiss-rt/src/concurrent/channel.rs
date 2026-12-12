use super::*;

type Registration = (Id, usize, Id);
#[derive(Default)]
pub(super) struct Channel {
    capacity: usize,
    closed: bool,
    queue: VecDeque<Owned>,
    send: BTreeSet<Registration>,
    recv: BTreeSet<Registration>,
}
#[derive(Clone, Copy)]
pub(super) struct Case {
    channel: Id,
    // Borrowed from the parked ABI request (including the select vector).
    payload: Option<RtVal>,
    selected: bool,
    ticket: Id,
}
impl Case {
    fn new(c: RtVal, payload: Option<RtVal>) -> Self {
        Self {
            channel: id(c),
            payload,
            selected: false,
            ticket: 0,
        }
    }
    fn result(self, index: usize, value: Option<Owned>) -> Owned {
        let result = match value {
            Some(v) => adt(1, vec![v.take()]),
            None => adt(0, vec![encode_nullary(0)]),
        };
        Owned(if self.selected {
            adt(
                u16::from(self.payload.is_none()),
                vec![encode_int(index as i64), result],
            )
        } else {
            result
        })
    }
}
impl State {
    fn queue(&mut self, case: Case) -> &mut BTreeSet<Registration> {
        let c = self.channels.get_mut(&case.channel).unwrap();
        if case.payload.is_some() {
            &mut c.send
        } else {
            &mut c.recv
        }
    }
    pub(super) fn unlink(&mut self, key: Id, cases: &[Case]) {
        for (index, &case) in cases.iter().enumerate() {
            self.queue(case).remove(&(case.ticket, index, key));
        }
    }
    fn win(&mut self, (_, index, key): Registration, value: Option<Owned>) -> Option<Owned> {
        let Some(Wait::Channel(cases)) = self.task(key).wait.take() else {
            unreachable!()
        };
        self.unlink(key, &cases);
        let case = cases[index];
        let payload = case.payload.map(|x| Owned(dup(x)));
        self.wake(key, Ok(case.result(index, value)));
        payload
    }
    fn commit(&mut self, case: Case, index: usize) -> Option<Owned> {
        let c = self.channels.get_mut(&case.channel).unwrap();
        let result = if let Some(x) = case.payload {
            if c.closed {
                None
            } else if let Some(&peer) = c.recv.first() {
                self.win(peer, Some(Owned(dup(x))));
                Some(unit())
            } else if c.queue.len() < c.capacity {
                c.queue.push_back(Owned(dup(x)));
                Some(unit())
            } else {
                return None;
            }
        } else if let Some(item) = c.queue.pop_front() {
            if let Some(&peer) = c.send.first() {
                let next = self.win(peer, Some(unit())).unwrap();
                self.channels
                    .get_mut(&case.channel)
                    .unwrap()
                    .queue
                    .push_back(next);
            }
            Some(item)
        } else if let Some(&peer) = c.send.first() {
            self.win(peer, Some(unit()))
        } else if c.closed {
            None
        } else {
            return None;
        };
        Some(case.result(index, result))
    }
    pub(super) fn channel(&mut self, key: Id, op: Op) -> Result<Option<Owned>, &'static str> {
        use Op::*;
        let mut cases = match op {
            Make(n) => {
                let capacity = usize::try_from(int(n)).map_err(|_| "negative channel capacity")?;
                let key = self.fresh()?;
                self.channels.insert(
                    key,
                    Channel {
                        capacity,
                        ..Default::default()
                    },
                );
                return Ok(Some(self.handle(key)));
            }
            Close(c) => {
                let k = id(c);
                self.channels.get_mut(&k).unwrap().closed = true;
                loop {
                    let c = &self.channels[&k];
                    let Some(&peer) = c.send.first().into_iter().chain(c.recv.first()).min() else {
                        break;
                    };
                    self.win(peer, None);
                }
                return Ok(Some(unit()));
            }
            Send(c, x) | TrySend(c, x) => vec![Case::new(c, Some(x))],
            Recv(c) | TryRecv(c) => vec![Case::new(c, None)],
            Select(xs) => {
                if items(&xs).is_empty() {
                    return Err("empty select");
                }
                items(&xs)
                    .iter()
                    .map(|v| {
                        let Body::Adt(_, fields) = body(v) else {
                            unreachable!()
                        };
                        Case {
                            selected: true,
                            ..Case::new(fields[0], fields.get(1).copied())
                        }
                    })
                    .collect()
            }
            _ => unreachable!(),
        };
        // Probe all arms before publishing any, so a ticket cannot pair
        // with itself. Commit and unlink happen under the same lock.
        let ready = cases
            .iter()
            .enumerate()
            .find_map(|(i, &case)| self.commit(case, i));
        if matches!(op, TrySend(..) | TryRecv(_)) {
            return Ok(Some(Owned(option(ready.map(Owned::take)))));
        }
        if ready.is_some() {
            return Ok(ready);
        }
        let ticket = self.fresh()?;
        for (i, case) in cases.iter_mut().enumerate() {
            case.ticket = ticket;
            self.queue(*case).insert((ticket, i, key));
        }
        self.task(key).wait = Some(Wait::Channel(cases));
        Ok(None)
    }
}
