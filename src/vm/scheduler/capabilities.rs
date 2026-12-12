use super::*;
use crate::vm::{
    clock::SleepOutcome,
    flow::{SinkId, SourceId},
    host_io::StdHostIo,
};
use std::{
    rc::Rc,
    sync::{atomic::AtomicBool, mpsc, Arc},
    time::Duration,
};

// Each heap endpoint owns its table, so unreachable mock input and captured
// bytes are reclaimed with the handle, including in cloned live checkpoints.
#[derive(Clone, Debug)]
pub struct Endpoint {
    table: FlowTable,
    live: bool,
    closed: bool,
    size: usize,
}
impl Endpoint {
    pub(crate) fn bytes(&self) -> usize {
        size_of::<Self>() + self.size
    }
    fn source(input: Option<Vec<u8>>, sandbox: bool) -> Object {
        let mut table = FlowTable::default();
        let size = input.as_ref().map_or(0, Vec::len);
        let live = input.is_none() && !sandbox;
        if let Some(input) = input {
            table.create_mock_source(input);
        } else {
            table.create_live_stdin(sandbox);
        }
        Object::Source(Box::new(Self {
            table,
            live,
            closed: false,
            size,
        }))
    }
    fn sink(live: bool, sandbox: bool) -> Object {
        let mut table = FlowTable::default();
        if live {
            table.create_live_stdout(sandbox);
        } else {
            table.create_mock_sink();
        }
        Object::Sink(Box::new(Self {
            table,
            live,
            closed: false,
            size: 0,
        }))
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
        let source = table.create_live_stdin(false);
        let sink = table.create_live_stdout(false);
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
            Some(Wait::Host(ticket) | Wait::Timer(_, _, ticket)) => ticket,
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
        let virtual_delay = self
            .scheduler
            .tasks
            .values()
            .filter_map(|t| match t.wait {
                Some(Wait::Timer(_, Some((clock, deadline)), _)) => Some(Duration::from_millis(
                    (deadline - clocks.now_ms(clock).unwrap()) as u64,
                )),
                _ => None,
            })
            .min();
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
    fn env(&mut self, clock: Value, input: Value, output: Value, denied: bool) -> Value {
        let table = &mut self.scheduler.authorities;
        let fs = self.heap.alloc(Object::Fs(table.create_fs(denied)));
        let net = self.heap.alloc(Object::Net(table.create_net(denied)));
        self.adt(prims::ENV, 0, vec![clock, fs, net, input, output])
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
                    clocks.create_virtual(0).unwrap()
                } else {
                    clocks.create_live()
                };
                let clock = self.heap.alloc(Object::Clock(clock, sandbox));
                let input = self.heap.alloc(Endpoint::source(None, sandbox));
                let output = self.heap.alloc(Endpoint::sink(true, sandbox));
                let env = self.env(clock, input, output, sandbox);
                return Ok(Action::Call(args[0], env));
            }
            MockEnv => self.env(args[0], args[1], args[2], true),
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
                let Object::Clock(clock, virtual_time) = *self.object(args[0])?.1 else {
                    return Err(self.trap("expected Clock"));
                };
                let now = self
                    .scheduler
                    .clocks
                    .now_ms(clock)
                    .map_err(|e| self.trap(e.to_string()))?;
                if op == ClockNowMs {
                    return Ok(Action::Return(Value::Int(now)));
                }
                let delay = self.int_value(&args[1])?;
                return match self
                    .scheduler
                    .clocks
                    .schedule_sleep(clock, delay, id)
                    .map_err(|e| self.trap(e.to_string()))?
                {
                    SleepOutcome::Yield => Ok(Action::Yield),
                    SleepOutcome::Parked(ticket) => Ok(Action::Park(Wait::Timer(
                        ticket,
                        virtual_time.then(|| (clock, now + delay)),
                        self.scheduler.ticket(),
                    ))),
                };
            }
            MockSource => {
                let data = self.bytes_view(&args[0])?.contents().to_vec();
                self.heap.alloc(Endpoint::source(Some(data), true))
            }
            MockSink => self.heap.alloc(Endpoint::sink(false, true)),
            MockContents => {
                let Object::Sink(sink) = self.object(args[0])?.1 else {
                    return Err(self.trap("expected Sink"));
                };
                let bytes = sink
                    .table
                    .mock_contents(SinkId(0))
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
                    self.scheduler
                        .host
                        .submit(id, request, self.host_io.capture_in_vm_buffer());
                    return Ok(Action::Park(Wait::Host(self.scheduler.ticket())));
                }
                let result = self
                    .heap
                    .update_handle(handle, |object| match (op, object) {
                        (FlowRead, Object::Source(e)) => e
                            .table
                            .read(SourceId(0), limit, &*self.host_io)
                            .map(|r| r.map(Some)),
                        (FlowWrite, Object::Sink(e)) => {
                            let result = e.table.write(
                                SinkId(0),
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
                            e.table.close_source(SourceId(0)).map(|r| r.map(|_| None))
                        }
                        (FlowClose, Object::Sink(e)) => {
                            e.closed = true;
                            e.table.close_sink(SinkId(0)).map(|r| r.map(|_| None))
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
