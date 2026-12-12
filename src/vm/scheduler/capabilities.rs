use super::*;
use crate::vm::{
    clock::SleepOutcome,
    flow::{SinkId, SourceId},
    host_io::StdHostIo,
    workers::router::Snapshot,
};
use std::{
    rc::Rc,
    sync::{atomic::AtomicBool, mpsc, Arc},
    time::Duration,
};

// Charge the table's buffered bytes to the owning heap handle.
#[derive(Clone, Debug)]
pub struct Endpoint {
    id: u32,
    live: bool,
    closed: bool,
    size: usize,
}
impl Endpoint {
    pub(crate) fn bytes(&self) -> usize {
        size_of::<Self>() + self.size
    }
    fn new(id: u32, live: bool, size: usize) -> Box<Self> {
        Box::new(Self {
            id,
            live,
            closed: false,
            size,
        })
    }
}

// Process streams can block. The two independent FIFO adapters receive only
// owned host bytes, never VM handles or stacks. Cancellation drops the reply.
type Reply = Result<Option<Vec<u8>>, String>;
enum StreamOp {
    Read(i64),
    Write(Vec<u8>),
}
struct Job {
    op: StreamOp,
    cancelled: Arc<AtomicBool>,
    reply: mpsc::Sender<Reply>,
}
fn adapter() -> mpsc::Sender<Job> {
    let (tx, rx) = mpsc::channel::<Job>();
    std::thread::spawn(move || {
        let mut table = FlowTable::default();
        let (Ok(source), Ok(sink)) = (
            table.create_live_stdin(false),
            table.create_live_stdout(false),
        ) else {
            return; // A disconnected adapter reports a host stream error.
        };
        let host = StdHostIo::streaming();
        for job in rx {
            if job.cancelled.load(Ordering::Acquire) {
                continue;
            }
            let result = match job.op {
                StreamOp::Read(limit) => table.read(source, limit, &host).unwrap().map(Some),
                StreamOp::Write(data) => table
                    .write(sink, &data, &host, &mut String::new())
                    .unwrap()
                    .map(|_| None),
            };
            let _ = job.reply.send(result);
        }
    });
    tx
}
#[derive(Clone)]
struct Pending {
    id: TaskId,
    cancelled: Arc<AtomicBool>,
    reply: Rc<mpsc::Receiver<Reply>>,
    capture: Option<Vec<u8>>,
}
#[derive(Clone, Default)]
pub(super) struct HostRequests {
    stdin: Option<mpsc::Sender<Job>>,
    stdout: Option<mpsc::Sender<Job>>,
    pending: VecDeque<Pending>,
}
impl HostRequests {
    pub(super) fn cancel(&mut self, id: TaskId) {
        self.pending.retain(|p| {
            if p.id != id {
                return true;
            }
            p.cancelled.store(true, Ordering::Release);
            false
        });
    }
    fn submit(&mut self, id: TaskId, op: StreamOp, capture: bool) {
        let (worker, capture) = match &op {
            StreamOp::Read(_) => (&mut self.stdin, None),
            StreamOp::Write(data) => (&mut self.stdout, capture.then(|| data.clone())),
        };
        let (tx, rx) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        self.pending.push_back(Pending {
            id,
            cancelled: cancelled.clone(),
            reply: Rc::new(rx),
            capture,
        });
        let _ = worker.get_or_insert_with(adapter).send(Job {
            op,
            cancelled,
            reply: tx,
        });
    }
}

impl Vm {
    pub(in crate::vm) fn snapshot_handle(&mut self, id: GcId) -> RuntimeResult<Snapshot> {
        let flows = &mut self.scheduler.authorities;
        Ok(match self.heap.get(id) {
            Object::Chan(c) => {
                let (capacity, closed, values) = c.state();
                Snapshot::Channel(capacity, closed, self.pack(&values)?)
            }
            Object::Fiber(_, Some(result)) => {
                let result = *result;
                Snapshot::Fiber(self.pack(&[result])?)
            }
            Object::Clock(clock, true) => Snapshot::Clock(
                self.scheduler
                    .clocks
                    .now_ms(*clock)
                    .map_err(|e| self.trap(e.to_string()))?,
            ),
            Object::Source(e) if !e.live => {
                let data = flows
                    .read(SourceId(e.id), i64::MAX, &*self.host_io)
                    .map_err(|e| self.trap(e.to_string()))?
                    .unwrap_or_default();
                Snapshot::Source(data, e.closed)
            }
            Object::Sink(e) if !e.live => Snapshot::Sink(
                flows
                    .mock_contents(SinkId(e.id))
                    .map_err(|e| self.trap(e.to_string()))?,
                e.closed,
            ),
            // Only mock environments are created away from worker zero.
            Object::Fs(_) => Snapshot::Fs,
            Object::Net(_) => Snapshot::Net,
            _ => return Err(self.trap("cannot drain active worker handle")),
        })
    }
    pub(in crate::vm) fn restore_handle(&mut self, state: Snapshot) -> RuntimeResult<Object> {
        let flows = &mut self.scheduler.authorities;
        let span = self.span;
        let error = |e: crate::vm::flow::FlowTrap| Trap {
            span,
            message: e.to_string(),
        };
        Ok(match state {
            Snapshot::Channel(capacity, closed, graph) => {
                Object::Chan(Channel::restore(capacity, closed, self.unpack(graph)?))
            }
            Snapshot::Fiber(graph) => {
                Object::Fiber(self.reserve_task()?, Some(self.unpack(graph)?[0]))
            }
            Snapshot::Clock(now) => Object::Clock(
                self.scheduler
                    .clocks
                    .create_virtual(now)
                    .map_err(|e| self.trap(e.to_string()))?,
                true,
            ),
            Snapshot::Source(data, closed) => {
                let size = data.len();
                let id = flows.create_mock_source(data).map_err(error)?;
                if closed {
                    let _ = flows.close_source(id).map_err(error)?;
                }
                Object::Source(Endpoint::new(id.0, false, size))
            }
            Snapshot::Sink(data, closed) => {
                let id = flows.create_mock_sink().map_err(error)?;
                flows
                    .write(id, &data, &*self.host_io, &mut self.stdout)
                    .map_err(error)?
                    .map_err(|message| Trap { span, message })?;
                if closed {
                    let _ = flows.close_sink(id).map_err(error)?;
                }
                Object::Sink(Endpoint::new(id.0, false, data.len()))
            }
            Snapshot::Fs => Object::Fs(flows.create_fs(true).map_err(error)?),
            Snapshot::Net => Object::Net(flows.create_net(true).map_err(error)?),
        })
    }
    pub(super) fn idle_state(&self) -> crate::vm::workers::pool::Idle {
        crate::vm::workers::pool::Idle {
            delay: self.scheduler.clocks.virtual_delay_ms(),
            live: self.scheduler.clocks.next_live_deadline().is_some(),
            host: !self.scheduler.host.pending.is_empty(),
        }
    }
    pub(super) fn advance_timers(&mut self, delta: i64) {
        // ClockTable advances by its nearest local deadline. Bound that step
        // by the earlier peer deadline using a private, one-shot clock. MAX
        // is never a task ID (reserve_task checks the successor).
        let bound = self
            .scheduler
            .clocks
            .virtual_delay_ms()
            .is_some_and(|d| d > delta);
        if bound {
            let clocks = &mut self.scheduler.clocks;
            let marker = clocks.create_virtual(0).expect("idle clock");
            clocks
                .schedule_sleep(marker, delta, TaskId::MAX)
                .expect("idle deadline");
        }
        for (_, id) in self.scheduler.clocks.advance_idle_virtual() {
            if id != TaskId::MAX {
                self.scheduler.wake(id, Value::Unit);
            }
        }
        if bound {
            self.sweep_capabilities();
        }
    }
    /// Number of clock, endpoint and authority entries held by this VM.
    pub fn capability_count(&self) -> usize {
        self.scheduler.clocks.count() + self.scheduler.authorities.count()
    }
    pub(in crate::vm) fn sweep_capabilities(&mut self) {
        if self.capability_count() == 0 {
            return;
        }
        let mut clocks = BTreeSet::new();
        let mut flows = BTreeSet::new();
        for id in self.heap.live_ids() {
            match self.heap.get(id) {
                Object::Clock(clock, _) => {
                    clocks.insert(*clock);
                }
                Object::Source(e) | Object::Sink(e) => {
                    flows.insert(e.id);
                }
                Object::Fs(fs) => {
                    flows.insert(fs.0);
                }
                Object::Net(net) => {
                    flows.insert(net.0);
                }
                _ => {}
            }
        }
        self.scheduler.clocks.sweep_unreachable(clocks);
        self.scheduler.authorities.sweep_unreachable(&flows);
    }
    pub(super) fn poll_completions(&mut self) {
        let mut done = Vec::new();
        if self.scheduler.clocks.has_pending_timers() {
            for (_, id) in self.scheduler.clocks.poll_ready() {
                done.push((id, None));
            }
        }
        let pending = &mut self.scheduler.host.pending;
        pending.retain(|p| {
            let result = match p.reply.try_recv() {
                Ok(reply) => reply,
                Err(mpsc::TryRecvError::Empty) => return true,
                Err(_) => Err("host stream unavailable".into()),
            };
            if result.is_ok() {
                if let Some(data) = &p.capture {
                    self.stdout.push_str(&String::from_utf8_lossy(data));
                }
            }
            done.push((p.id, Some(result)));
            false
        });
        done.sort_unstable_by_key(|(id, _)| match self.scheduler.tasks[id].wait {
            Some(Wait::Host(ticket) | Wait::Timer(_, ticket)) => ticket,
            _ => unreachable!(),
        });
        for (id, result) in done {
            let value = result.map_or(Value::Unit, |reply| self.flow_result(reply));
            self.scheduler.wake(id, value);
        }
    }
    pub(super) fn idle(&mut self) -> bool {
        let clocks = &mut self.scheduler.clocks;
        let live = clocks
            .next_live_deadline()
            .map(|d| d.saturating_duration_since(std::time::Instant::now()));
        let virtual_delay = clocks
            .virtual_delay_ms()
            .map(|ms| Duration::from_millis(ms as u64));
        if virtual_delay.is_some_and(|d| live.is_none_or(|l| d <= l)) {
            for (_, id) in clocks.advance_idle_virtual() {
                self.scheduler.wake(id, Value::Unit);
            }
            return true;
        }
        if live.is_none() && self.scheduler.host.pending.is_empty() {
            return false;
        }
        let bound = Duration::from_millis(2);
        std::thread::park_timeout(live.unwrap_or(bound).min(bound));
        true
    }
    fn env(
        &mut self,
        clock: Value,
        input: Value,
        output: Value,
        denied: bool,
    ) -> RuntimeResult<Value> {
        let fs = self
            .scheduler
            .authorities
            .create_fs(denied)
            .map_err(|e| self.trap(e.to_string()))?;
        let net = self
            .scheduler
            .authorities
            .create_net(denied)
            .map_err(|e| self.trap(e.to_string()))?;
        let fs = self.heap.alloc(Object::Fs(fs));
        let net = self.heap.alloc(Object::Net(net));
        Ok(self.adt(prims::ENV, 0, vec![clock, fs, net, input, output]))
    }
    fn flow_result(&mut self, result: Reply) -> Value {
        let value =
            result.map(|bytes| bytes.map_or(Value::Unit, |b| self.heap.alloc(Object::bytes(b))));
        self.result(value)
    }
    pub(super) fn capability_op(
        &mut self,
        id: TaskId,
        op: PrimId,
        args: &[Value],
    ) -> RuntimeResult<Action> {
        use PrimId::*;
        let sandbox = self.host_io.is_sandbox();
        let value = match op {
            WithEnv => {
                let clocks = &mut self.scheduler.clocks;
                let clock = if sandbox {
                    clocks.create_virtual(0)
                } else {
                    clocks.create_live()
                }
                .map_err(|e| self.trap(e.to_string()))?;
                let clock = self.heap.alloc(Object::Clock(clock, sandbox));
                let source = self
                    .scheduler
                    .authorities
                    .create_live_stdin(sandbox)
                    .map_err(|e| self.trap(e.to_string()))?;
                let sink = self
                    .scheduler
                    .authorities
                    .create_live_stdout(sandbox)
                    .map_err(|e| self.trap(e.to_string()))?;
                let input = self
                    .heap
                    .alloc(Object::Source(Endpoint::new(source.0, !sandbox, 0)));
                let output = self
                    .heap
                    .alloc(Object::Sink(Endpoint::new(sink.0, true, 0)));
                let env = self.env(clock, input, output, sandbox)?;
                return Ok(Action::Call(args[0], env));
            }
            MockEnv => self.env(args[0], args[1], args[2], true)?,
            MockClock => {
                let start = self.int_value(&args[0])?;
                let clock = self
                    .scheduler
                    .clocks
                    .create_virtual(start)
                    .map_err(|e| self.trap(e.to_string()))?;
                self.heap.alloc(Object::Clock(clock, true))
            }
            ClockNowMs | ClockSleepMs => {
                let Object::Clock(clock, _) = *self.object(args[0])?.1 else {
                    return Err(self.trap("expected Clock"));
                };
                if op == ClockNowMs {
                    let now = self
                        .scheduler
                        .clocks
                        .now_ms(clock)
                        .map_err(|e| self.trap(e.to_string()))?;
                    return Ok(Action::Return(Value::Int(now)));
                }
                let delay = self.int_value(&args[1])?;
                let order = self.ticket()?;
                return match self
                    .scheduler
                    .clocks
                    .schedule_sleep(clock, delay, id)
                    .map_err(|e| self.trap(e.to_string()))?
                {
                    SleepOutcome::Yield => Ok(Action::Yield),
                    SleepOutcome::Parked(ticket) => Ok(Action::Park(Wait::Timer(ticket, order))),
                };
            }
            MockSource => {
                let data = self.bytes_view(&args[0])?.contents().to_vec();
                let size = data.len();
                let id = self
                    .scheduler
                    .authorities
                    .create_mock_source(data)
                    .map_err(|e| self.trap(e.to_string()))?;
                self.heap
                    .alloc(Object::Source(Endpoint::new(id.0, false, size)))
            }
            MockSink => {
                let id = self
                    .scheduler
                    .authorities
                    .create_mock_sink()
                    .map_err(|e| self.trap(e.to_string()))?;
                self.heap.alloc(Object::Sink(Endpoint::new(id.0, false, 0)))
            }
            MockContents => {
                let Object::Sink(sink) = self.object(args[0])?.1 else {
                    return Err(self.trap("expected Sink"));
                };
                let bytes = self
                    .scheduler
                    .authorities
                    .mock_contents(SinkId(sink.id))
                    .map_err(|e| self.trap(e.to_string()))?;
                self.heap.alloc(Object::bytes(bytes))
            }
            FlowRead | FlowWrite | FlowClose | FlowCloseSource => {
                let (handle, object) = self.object(args[0])?;
                let endpoint = match (op, object) {
                    (FlowRead | FlowCloseSource, Object::Source(e))
                    | (FlowWrite | FlowClose, Object::Sink(e)) => e,
                    _ => return Err(self.trap("expected flow endpoint")),
                };
                let limit = if op == FlowRead {
                    self.int_value(&args[1])?
                } else {
                    0
                };
                let data = if op == FlowWrite {
                    self.bytes_view(&args[1])?.contents().to_vec()
                } else {
                    vec![]
                };
                if endpoint.live
                    && !endpoint.closed
                    && self.host_io.allow_live_stdin()
                    && (limit > 0 || op == FlowWrite)
                {
                    let request = if op == FlowRead {
                        StreamOp::Read(limit)
                    } else {
                        StreamOp::Write(data)
                    };
                    let ticket = self.ticket()?;
                    self.scheduler
                        .host
                        .submit(id, request, self.host_io.capture_in_vm_buffer());
                    return Ok(Action::Park(Wait::Host(ticket)));
                }
                let table = &mut self.scheduler.authorities;
                let result = self
                    .heap
                    .update_handle(handle, |object| match (op, object) {
                        (FlowRead, Object::Source(e)) => table
                            .read(SourceId(e.id), limit, &*self.host_io)
                            .map(|r| r.map(Some)),
                        (FlowWrite, Object::Sink(e)) => {
                            let result = table.write(
                                SinkId(e.id),
                                &data,
                                &*self.host_io,
                                &mut self.stdout,
                            )?;
                            if !e.live && result.is_ok() {
                                e.size += data.len();
                            }
                            Ok(result.map(|_| None))
                        }
                        (FlowCloseSource, Object::Source(e)) => {
                            e.closed = true;
                            table.close_source(SourceId(e.id)).map(|r| r.map(|_| None))
                        }
                        (FlowClose, Object::Sink(e)) => {
                            e.closed = true;
                            table.close_sink(SinkId(e.id)).map(|r| r.map(|_| None))
                        }
                        _ => unreachable!(),
                    })
                    .map_err(|e| self.trap(e.to_string()))?;
                self.flow_result(result)
            }
            _ => unreachable!(),
        };
        Ok(Action::Return(value))
    }
}
