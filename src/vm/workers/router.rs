//! Owner requests never wait for a language operation. They return either an
//! immediate graph or a parked ticket. While awaiting this short handshake
//! the sender services its own inbox (including reciprocal requests).
use super::*;
use crate::{
    span::Span,
    vm::{
        heap::{GlobalId, Object, Value},
        prims::PrimId,
        vm::{RuntimeResult, Trap, Vm},
    },
};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc,
};

#[derive(Clone, Default)]
pub(in crate::vm) struct SelectClaim(Arc<AtomicBool>);
impl SelectClaim {
    pub fn win(&self) -> bool {
        self.0
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
    pub fn taken(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}
#[derive(Clone)]
pub(in crate::vm) struct Ticket {
    pub worker: WorkerId,
    pub task: u32,
    pub number: u64,
    pub claim: SelectClaim,
    pub cancelled: Option<Arc<AtomicBool>>,
    pub index: Option<usize>,
}
impl Ticket {
    pub fn revoked(&self) -> bool {
        self.claim.taken()
            || self
                .cancelled
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
    }
}
pub(in crate::vm) enum Event {
    Done(u32, RuntimeResult<Option<TransferGraph>>, Option<Trap>),
    Wake(Ticket, RuntimeResult<TransferGraph>),
    HostReady,
    Abort(Trap),
    Scan,
    Advance(i64),
    Deadlock,
    Cleanup,
}
pub(in crate::vm) enum Request {
    Retain(RemoteHandle),
    Release(LeaseId),
    Revoke,
    Drain(RemoteHandle, mpsc::Sender<RuntimeResult<Snapshot>>),
    Call(Call, mpsc::Sender<RuntimeResult<Option<TransferGraph>>>),
}
// Once the root has joined every guest, a live binding may still reach
// peer-owned data. Relocate terminal state, never a running continuation.
pub(in crate::vm) enum Snapshot {
    Channel(usize, bool, TransferGraph),
    Fiber(TransferGraph),
    Source(Vec<u8>, bool),
    Sink(Vec<u8>, bool),
    Clock(i64),
    Fs,
    Net,
}
pub(in crate::vm) enum Call {
    Global(GlobalId),
    Op {
        ticket: Ticket,
        op: PrimId,
        args: TransferGraph,
        span: Span,
    },
}
pub(in crate::vm) fn host_op(op: PrimId) -> bool {
    use PrimId::*;
    matches!(
        op,
        IoReadFile
            | IoWriteFile
            | IoIsFile
            | IoPrint
            | IoPrintln
            | IoEprintln
            | IoReadLine
            | IoReadBytes
            | IoWriteBytes
    )
}
impl Vm {
    pub(in crate::vm) fn pack(&mut self, values: &[Value]) -> RuntimeResult<TransferGraph> {
        let graph = self.prepare_transfer(values)?;
        self.retain_forwarded(&graph);
        Ok(graph)
    }
    pub(in crate::vm) fn prepare_transfer(
        &mut self,
        values: &[Value],
    ) -> RuntimeResult<TransferGraph> {
        export_values(&self.heap, self.worker.id, &mut self.worker.leases, values)
            .map_err(|e| self.trap(format!("cannot transfer value: {e:?}")))
    }
    pub(in crate::vm) fn retain_forwarded(&self, graph: &TransferGraph) {
        // FIFO publication puts retains before any request, homecoming or
        // subsequent release of the forwarding proxy at its original owner.
        for &h in graph.forwarded_leases() {
            self.worker
                .pool
                .as_ref()
                .unwrap()
                .request(h.owner, Request::Retain(h));
        }
    }
    pub(in crate::vm) fn unpack(&mut self, graph: TransferGraph) -> RuntimeResult<Vec<Value>> {
        if !self.worker.is_peer()
            && graph
                .forwarded_leases()
                .iter()
                .chain(graph.acquired_leases())
                .any(|h| h.owner != self.worker.id)
        {
            self.worker.imported = true;
        }
        let home: Vec<_> = graph
            .forwarded_leases()
            .iter()
            .chain(graph.acquired_leases())
            .filter(|h| h.owner == self.worker.id)
            .map(|h| h.lease)
            .collect();
        let values = import_values(&mut self.heap, self.worker.id, &self.worker.leases, graph)
            .map_err(|e| self.trap(format!("cannot import value: {e:?}")))?;
        // Queue behind the corresponding retain, even for a direct reply.
        for key in home {
            self.worker
                .pool
                .as_ref()
                .unwrap()
                .request(self.worker.id, Request::Release(key));
        }
        Ok(values)
    }
    pub(in crate::vm) fn flush_remotes(&mut self) {
        for h in self.heap.take_dropped_remotes() {
            if let Some(pool) = &self.worker.pool {
                pool.request(h.owner, Request::Release(h.lease));
            }
        }
    }
    pub(in crate::vm) fn serve_worker(&mut self, request: Request) {
        match request {
            Request::Release(key) => {
                self.worker.leases.release(key);
            }
            Request::Retain(h) => {
                let id = self
                    .worker
                    .leases
                    .resolve_local(h.lease)
                    .expect("forwarded live lease");
                self.worker
                    .leases
                    .acquire(id, h.kind)
                    .expect("retain lease");
            }
            Request::Revoke => self.revoke_proxies(),
            Request::Drain(handle, reply) => {
                self.revoke_proxies();
                let answer = self
                    .worker
                    .leases
                    .resolve_local(handle.lease)
                    .ok_or_else(|| self.trap("expired worker handle"))
                    .and_then(|id| self.snapshot_handle(id));
                let _ = reply.send(answer);
            }
            Request::Call(call, reply) => {
                let span = self.span;
                let answer = match call {
                    Call::Global(id) => self.globals[id.0 as usize]
                        .ok_or_else(|| self.trap("uninitialized global"))
                        .and_then(|v| self.pack(&[v]))
                        .map(Some),
                    Call::Op {
                        ticket,
                        op,
                        args,
                        span,
                    } => {
                        self.span = span;
                        self.unpack(args).and_then(|values| {
                            if ticket.index.is_none()
                                && matches!(op, PrimId::ChanRecv | PrimId::ChanTryRecv)
                            {
                                if let Some(graph) = self.remote_receive(&ticket, op, values[0])? {
                                    return Ok(Some(graph));
                                }
                            }
                            self.owner_op(ticket, op, &values)?
                                .map(|x| self.pack(&[x]))
                                .transpose()
                        })
                    }
                };
                self.span = span;
                let _ = reply.send(answer);
            }
        }
    }
    pub(in crate::vm) fn pump(&mut self) {
        if let Some(r) = self.worker.pool.as_ref().unwrap().service(self.worker.id) {
            self.serve_worker(r);
        } else {
            std::thread::yield_now();
        }
    }
    pub(in crate::vm) fn rpc(
        &mut self,
        owner: WorkerId,
        call: Call,
    ) -> RuntimeResult<Option<Value>> {
        let (tx, rx) = mpsc::channel();
        self.worker
            .pool
            .as_ref()
            .unwrap()
            .request(owner, Request::Call(call, tx));
        loop {
            match rx.try_recv() {
                Ok(result) => {
                    return result?
                        .map(|g| self.unpack(g).map(|values| values[0]))
                        .transpose()
                }
                Err(mpsc::TryRecvError::Empty) => self.pump(),
                Err(_) => return Err(self.trap("worker disconnected")),
            }
        }
    }
    pub(in crate::vm) fn fetch_global(&mut self, id: GlobalId) -> RuntimeResult<Value> {
        self.rpc(WorkerId(0), Call::Global(id))?
            .ok_or_else(|| self.trap("missing global"))
    }
    pub(in crate::vm) fn drain_handles(&mut self) -> RuntimeResult<()> {
        let mut relocated = std::collections::BTreeMap::new();
        while std::mem::take(&mut self.worker.imported) {
            for id in self.heap.live_ids() {
                let Object::Remote(h) = *self.heap.get(id) else {
                    continue;
                };
                let key = (h.owner, h.lease);
                let object = if let Some(&first) = relocated.get(&key) {
                    match self.heap.get(first) {
                        Object::Chan(_) => {
                            Object::Chan(super::super::scheduler::Channel::alias(first))
                        }
                        other => other.clone(),
                    }
                } else {
                    let (tx, rx) = mpsc::channel();
                    self.worker
                        .pool
                        .as_ref()
                        .unwrap()
                        .request(h.owner, Request::Drain(h, tx));
                    let snapshot = rx.recv().map_err(|_| self.trap("worker disconnected"))??;
                    relocated.insert(key, id);
                    self.restore_handle(snapshot)?
                };
                self.heap.update_handle(id, |slot| *slot = object);
            }
        }
        Ok(())
    }
}
