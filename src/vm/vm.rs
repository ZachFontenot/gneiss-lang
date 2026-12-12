use super::host_io::{HostIo, LiveHostIo};
use super::workers::pool::Worker;
pub use super::workers::WorkerConfig;
use super::{bytecode::*, heap::*, pmap::PersistentMap, prims::PrimId};
use crate::{core::ir::*, span::Span};
use std::rc::Rc;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
#[derive(Clone, Debug, thiserror::Error)]
#[error("runtime trap: {message} (file {file}:{start}..{end})",file=.span.file_id,start=.span.start,end=.span.end)]
pub struct Trap {
    pub message: String,
    pub span: Span,
}
pub type RuntimeResult<T> = std::result::Result<T, Trap>;
#[derive(Clone, Debug)]
pub struct CallFrame {
    pub code: usize,
    pub ip: usize,
    pub base: usize,
    pub locals_base: usize,
    pub locals_len: usize,
    direct_self: bool,
}
#[derive(Clone, Debug)]
pub(crate) struct NativeFrame {
    pub kind: PrimId,
    pub func: Value,
    // Retain the immutable input vector by handle. vec-from-fn uses the
    // implicit indices 0..len and needs no input allocation.
    pub items: Option<Value>,
    pub len: usize,
    pub index: usize,
    pub acc: Value,
    pub output: Vec<Value>,
    pub phase: u8,
    pub base: usize,
    pub span: Span,
}
impl NativeFrame {
    fn item(&self, vm: &Vm) -> RuntimeResult<Value> {
        match self.items {
            Some(vector) => Ok(vm.vec_ref(&vector)?[self.index]),
            None => Ok(Value::Int(self.index as i64)),
        }
    }
}
#[derive(Clone, Debug)]
pub(super) enum Frame {
    Byte(CallFrame),
    Native(NativeFrame),
}
impl Frame {
    pub(super) fn roots(&self) -> impl Iterator<Item = Value> + '_ {
        let native = match self {
            Self::Byte(_) => None,
            Self::Native(frame) => Some(frame),
        };
        native.into_iter().flat_map(|f| {
            [f.func, f.acc]
                .into_iter()
                .chain(f.items)
                .chain(f.output.iter().copied())
        })
    }
}

const MIN_GC_OBJECTS: usize = 1024;
const MIN_GC_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone)]
pub struct Vm {
    pub(super) worker: Worker,
    pub code_store: CodeStore,
    live_mode: bool,
    lazy_function_materialization: bool,
    live_roots: Vec<Value>,
    evaluation_generation: Arc<GenTable>,
    pub heap: Heap,
    pub stack: Vec<Value>,
    pub locals: Vec<Value>,
    pub(super) frames: Vec<Frame>,
    pub(super) scheduler: super::scheduler::Scheduler,
    pub(super) request: Option<(PrimId, Vec<Value>)>,
    pub(super) partial_steps: u64,
    pub generation: Arc<GenTable>,
    program: Arc<Program>,
    pub(super) globals: Vec<Option<Value>>,
    functions: Vec<bool>,
    function_entries: std::collections::BTreeMap<usize, Value>,
    pub stdout: String,
    pub stderr: String,
    pub(crate) host_io: Rc<dyn HostIo>,
    pub fuel: Option<u64>,
    pub cancel: Option<Arc<AtomicBool>>,
    steps: u64,
    pub max_frames: usize,
    pub max_stack: usize,
    gc_threshold: usize,
    gc_byte_threshold: usize,
    pub(crate) span: Span,
}
impl Vm {
    pub fn set_worker_config(&mut self, config: WorkerConfig) {
        self.worker.config = config;
    }
    pub fn set_force_remote(&mut self, enabled: bool) {
        self.worker.force_remote = enabled;
    }
    pub fn workers_spawned(&self) -> usize {
        self.worker.spawned
    }
    pub fn new(program: Program) -> Self {
        let globals = vec![None; program.generation.names.len()];
        let functions = program
            .generation
            .names
            .iter()
            .map(|id| program.functions.contains(id))
            .collect();
        let generation = Arc::new(program.generation.clone());
        Self {
            worker: Worker::default(),
            code_store: CodeStore::default(),
            live_mode: false,
            lazy_function_materialization: false,
            live_roots: vec![],
            evaluation_generation: Arc::clone(&generation),
            generation,
            program: Arc::new(program),
            heap: Heap::default(),
            stack: vec![],
            locals: vec![],
            frames: vec![],
            scheduler: Default::default(),
            request: None,
            partial_steps: 0,
            globals,
            functions,
            function_entries: Default::default(),
            stdout: String::new(),
            stderr: String::new(),
            host_io: Rc::new(LiveHostIo),
            fuel: None,
            cancel: None,
            steps: 0,
            max_frames: 0,
            max_stack: 0,
            gc_threshold: MIN_GC_OBJECTS,
            gc_byte_threshold: MIN_GC_BYTES,
            span: Span::default(),
        }
    }
    pub fn set_host_io(&mut self, host_io: Rc<dyn HostIo>) {
        self.host_io = host_io;
    }
    /// Empty live VM; staged publication clones this state, including the heap.
    pub fn new_live(store: CodeStore, generation: Arc<GenTable>) -> Self {
        let mut vm = Self::new(Program {
            code: vec![],
            generation: (*generation).clone(),
            initializers: vec![],
            functions: Default::default(),
        });
        vm.code_store = store;
        vm.live_mode = true;
        vm.evaluation_generation = Arc::clone(&generation);
        vm.generation = generation;
        vm
    }
    /// Immutable, thread-safe snapshot of the pinned code image and generation
    /// table for worker threads. Contains zero local `GcId` heap handles.
    pub fn worker_metadata(&self) -> WorkerMetadata {
        let code = if self.live_mode {
            CodeImage::Live(self.code_store.snapshot())
        } else {
            CodeImage::Batch(Arc::clone(&self.program))
        };
        WorkerMetadata {
            code,
            generation: Arc::clone(&self.evaluation_generation),
            functions: Arc::from(self.functions.as_slice()),
        }
    }
    /// Construct a fresh isolated worker VM from shareable immutable metadata.
    /// Zero-capture top-level functions materialize on demand from shared code;
    /// heap-valued module globals remain `None` until populated lazily.
    pub fn from_worker_metadata(metadata: WorkerMetadata) -> Self {
        let len = metadata.generation.names.len();
        let (code_store, live_mode, program) = match metadata.code {
            CodeImage::Batch(program) => (CodeStore::default(), false, program),
            CodeImage::Live(store) => (
                (*store).clone(),
                true,
                Arc::new(Program {
                    code: vec![],
                    generation: (*metadata.generation).clone(),
                    initializers: vec![],
                    functions: Default::default(),
                }),
            ),
        };
        Self {
            worker: Worker::default(),
            code_store,
            live_mode,
            lazy_function_materialization: true,
            live_roots: vec![],
            evaluation_generation: Arc::clone(&metadata.generation),
            generation: metadata.generation,
            program,
            heap: Heap::default(),
            stack: vec![],
            locals: vec![],
            frames: vec![],
            scheduler: Default::default(),
            request: None,
            partial_steps: 0,
            globals: vec![None; len],
            functions: metadata.functions.to_vec(),
            function_entries: Default::default(),
            stdout: String::new(),
            stderr: String::new(),
            host_io: Rc::new(LiveHostIo),
            fuel: None,
            cancel: None,
            steps: 0,
            max_frames: 0,
            max_stack: 0,
            gc_threshold: MIN_GC_OBJECTS,
            gc_byte_threshold: MIN_GC_BYTES,
            span: Span::default(),
        }
    }
    /// Installation is legal only at an evaluation boundary.
    pub fn install_live(
        &mut self,
        store: CodeStore,
        generation: Arc<GenTable>,
        functions: std::collections::BTreeSet<DefId>,
    ) {
        assert!(self.frames.is_empty(), "publication during evaluation");
        self.globals.resize(generation.names.len(), None);
        let active: std::collections::BTreeSet<_> =
            generation.definitions.values().copied().collect();
        for (index, value) in self.globals.iter_mut().enumerate() {
            if !active.contains(&GlobalId(index as u32)) {
                *value = None;
            }
        }
        self.functions = generation
            .names
            .iter()
            .enumerate()
            .map(|(index, id)| active.contains(&GlobalId(index as u32)) && functions.contains(id))
            .collect();
        let retained: std::collections::BTreeSet<_> = active
            .iter()
            .map(|id| generation.code[id.0 as usize])
            .collect();
        self.function_entries
            .retain(|code, _| retained.contains(code));
        self.code_store = store;
        self.live_mode = true;
        self.evaluation_generation = Arc::clone(&generation);
        self.generation = generation;
    }
    pub fn set_global(&mut self, id: GlobalId, value: Value) {
        self.globals
            .resize(self.globals.len().max(id.0 as usize + 1), None);
        self.functions.resize(self.globals.len(), false);
        self.globals[id.0 as usize] = Some(value);
    }
    pub fn clear_global(&mut self, id: GlobalId) {
        self.globals[id.0 as usize] = None;
    }
    pub fn constants(&self) -> std::collections::BTreeMap<GlobalId, Value> {
        self.globals
            .iter()
            .enumerate()
            .filter_map(|(i, value)| {
                if self.functions[i] {
                    None
                } else {
                    value.map(|v| (GlobalId(i as u32), v))
                }
            })
            .collect()
    }
    pub fn initialize_def(&mut self, id: &DefId) -> RuntimeResult<()> {
        let global = self.generation.definitions[id];
        if self.globals[global.0 as usize].is_none() {
            let code = self.generation.code[global.0 as usize];
            let value = self.eval_live(CodeId(code as u32))?;
            self.globals[global.0 as usize] = Some(value);
            if self.functions[global.0 as usize] {
                self.function_entries.insert(code, value);
            }
        }
        Ok(())
    }
    pub fn eval_live(&mut self, code: CodeId) -> RuntimeResult<Value> {
        let result = self.eval_code(code.0 as usize);
        self.clear_after_error(result)
    }
    fn clear_after_error<T>(&mut self, result: RuntimeResult<T>) -> RuntimeResult<T> {
        // Runtime errors must not leave an active frame that blocks publication.
        if result.is_err() {
            self.frames.clear();
            self.stack.clear();
            self.locals.clear();
        }
        result
    }
    pub fn set_live_roots(&mut self, roots: Vec<Value>) {
        self.live_roots = roots;
    }
    fn code_chunk(&self, code: usize) -> &Code {
        if self.live_mode {
            &self.code_store.get(CodeId(code as u32)).code
        } else {
            &self.program.code[code]
        }
    }
    fn frame_layout(&self, code: usize) -> (usize, bool) {
        let chunk = self.code_chunk(code);
        // A retained partial can enter an old revision in a new evaluation.
        // Decide once on entry whether a named call would reach this body.
        let direct_self = chunk.loop_entry.as_ref().is_none_or(|entry| {
            let id = entry.global.0 as usize;
            self.functions.get(id) == Some(&true)
                && self.evaluation_generation.code[id] == entry.initializer
                && self.function_entries.contains_key(&entry.initializer)
                && (!self.live_mode
                    || self.code_store.get(CodeId(code as u32)).meta.revision
                        == self
                            .code_store
                            .get(CodeId(entry.initializer as u32))
                            .meta
                            .revision)
        });
        (chunk.locals, direct_self)
    }
    pub(crate) fn trap(&self, message: impl Into<String>) -> Trap {
        Trap {
            message: message.into(),
            span: self.span,
        }
    }
    pub fn string(&mut self, s: impl Into<String>) -> Value {
        self.heap.alloc(Object::String(s.into()))
    }
    pub fn vector(&mut self, v: Vec<Value>) -> Value {
        self.heap.alloc(Object::Vector(v))
    }
    pub fn initialize(&mut self) -> RuntimeResult<()> {
        let ids = self.program.initializers.clone();
        for id in ids
            .iter()
            .filter(|id| self.program.functions.contains(*id))
            .cloned()
            .collect::<Vec<_>>()
        {
            self.initialize_def(&id)?;
        }
        for id in ids {
            self.initialize_def(&id)?;
        }
        Ok(())
    }
    pub fn run(&mut self, entry: &DefId, args: &[String]) -> RuntimeResult<i64> {
        let result = self.run_inner(entry, args);
        self.clear_after_error(result)
    }
    fn run_inner(&mut self, entry: &DefId, args: &[String]) -> RuntimeResult<i64> {
        self.initialize()?;
        let vals = args.iter().map(|s| self.string(s.clone())).collect();
        let arg = self.vector(vals);
        let id = self
            .generation
            .definitions
            .get(entry)
            .copied()
            .ok_or_else(|| self.trap(format!("unknown global {}", entry.0)))?;
        let result = self.call(Value::Global(id), arg)?;
        if let Value::Int(n) = result {
            Ok(n)
        } else {
            Err(self.trap("main did not return Int"))
        }
    }
    pub fn call(&mut self, func: Value, arg: Value) -> RuntimeResult<Value> {
        self.evaluation_generation = Arc::clone(&self.generation);
        self.stack.clear();
        self.frames.clear();
        self.locals.clear();
        let result = self.dispatch(func, arg, 0).and_then(|()| self.execute());
        self.clear_after_error(result)
    }
    pub fn global(&self, id: &DefId) -> Option<Value> {
        self.generation
            .definitions
            .get(id)
            .and_then(|id| self.global_value(*id))
    }
    fn global_value(&self, id: GlobalId) -> Option<Value> {
        if self.functions[id.0 as usize] {
            Some(Value::Global(id))
        } else {
            self.globals[id.0 as usize]
        }
    }
    fn eval_code(&mut self, code: usize) -> RuntimeResult<Value> {
        self.evaluation_generation = Arc::clone(&self.generation);
        self.stack.clear();
        self.frames.clear();
        self.locals.clear();
        let (locals_len, direct_self) = self.frame_layout(code);
        self.locals.resize(locals_len, Value::Unit);
        self.frames.push(Frame::Byte(CallFrame {
            direct_self,
            code,
            ip: 0,
            base: 0,
            locals_base: 0,
            locals_len,
        }));
        self.execute()
    }
    pub fn active_frame_codes(&self) -> Vec<CodeId> {
        self.frames
            .iter()
            .filter_map(|frame| match frame {
                Frame::Byte(frame) => Some(CodeId(frame.code as u32)),
                Frame::Native(_) => None,
            })
            .collect()
    }
    pub fn function_entry_codes(&self) -> Vec<CodeId> {
        self.function_entries
            .keys()
            .map(|code| CodeId(*code as u32))
            .collect()
    }
    pub fn collect(&mut self, pins: &[Value]) -> usize {
        let roots = self
            .stack
            .iter()
            .chain(self.locals.iter())
            .chain(self.globals.iter().flatten())
            .chain(self.function_entries.values())
            .chain(pins)
            .chain(self.live_roots.iter())
            .copied()
            .chain(self.frames.iter().flat_map(Frame::roots));
        let freed = self.heap.collect(
            roots
                .chain(self.scheduler.roots())
                .chain(self.worker.leases.roots()),
        );
        self.flush_remotes();
        self.sweep_capabilities();
        self.gc_threshold = self.heap.live().saturating_mul(2).max(MIN_GC_OBJECTS);
        self.gc_byte_threshold = self.heap.live_bytes().saturating_mul(2).max(MIN_GC_BYTES);
        freed
    }
    fn gc_due(&self) -> bool {
        self.heap.live() > self.gc_threshold || self.heap.live_bytes() > self.gc_byte_threshold
    }

    fn charge(&mut self, used: u64) {
        self.steps = self.steps.wrapping_add(used);
        if let Some(fuel) = &mut self.fuel {
            *fuel -= used;
        }
    }

    fn execute(&mut self) -> RuntimeResult<Value> {
        self.schedule()
    }

    pub(super) fn run_slice(&mut self, remaining: &mut u64) -> RuntimeResult<Option<Value>> {
        let program = Arc::clone(&self.program);
        let mut live_code: Option<(usize, Arc<Code>)> = None;
        // A poll can fall between the Closure and Return steps of an
        // elided partial application. Finish charging them before the next
        // argument, at the same application span as the curried path.
        loop {
            if self.request.is_some() {
                return Ok(None);
            }
            if self.frames.is_empty() {
                return self.pop().map(Some);
            }
            if *remaining == 0 {
                return Ok(None);
            }
            let mut limit = self.fuel.unwrap_or(u64::MAX).min(*remaining);
            if limit == 0 {
                self.scheduler.interrupted = true;
                return Err(self.trap("execution fuel exhausted"));
            }
            if let Some(cancel) = &self.cancel {
                let until_poll = 1024 - self.steps % 1024;
                if until_poll == 1024 && cancel.load(Ordering::Relaxed) {
                    // Fuel is charged before cancellation, even on an interrupted step.
                    if let Some(fuel) = &mut self.fuel {
                        *fuel -= 1;
                    }
                    self.scheduler.interrupted = true;
                    return Err(self.trap("execution interrupted"));
                }
                limit = limit.min(until_poll);
            }
            if self.partial_steps != 0 {
                let used = limit.min(self.partial_steps);
                self.partial_steps -= used;
                *remaining -= used;
                self.charge(used);
                continue;
            }
            self.max_frames = self.max_frames.max(self.frames.len());
            if self.gc_due() {
                self.collect(&[]);
            }
            let mut used = 0;
            let result = match self.frames.last().unwrap() {
                Frame::Native(_) => {
                    self.max_stack = self.max_stack.max(self.stack.len());
                    used = 1;
                    self.native_step()
                }
                Frame::Byte(f) => {
                    let code_idx = f.code;
                    let code = if self.live_mode {
                        if live_code.as_ref().is_none_or(|(id, _)| *id != code_idx) {
                            live_code = Some((
                                code_idx,
                                Arc::clone(&self.code_store.get(CodeId(code_idx as u32)).code),
                            ));
                        }
                        &*live_code.as_ref().unwrap().1
                    } else {
                        &program.code[code_idx]
                    };
                    let mut cursor = f.clone();
                    let mut partial_steps = 0;
                    let result = self.run_chunk(
                        &code.instructions,
                        &mut cursor,
                        limit,
                        &mut used,
                        &mut partial_steps,
                    );
                    self.partial_steps = partial_steps;
                    // Calls publish the suspended caller before dispatch. A trapping
                    // straight-line operation still points past the offending opcode.
                    if result.is_err() {
                        if let Some(Frame::Byte(frame)) = self.frames.last_mut() {
                            if frame.code == code_idx && frame.locals_base == cursor.locals_base {
                                frame.ip = cursor.ip;
                            }
                        }
                    }
                    result
                }
            };
            self.charge(used);
            *remaining -= used;
            result?;
        }
    }

    // Run until a frame change, a pending collection, or the next exact
    // fuel/cancellation boundary. Host requests originate in native I/O and
    // are serviced after the borrowed primitive arguments are restored.
    fn run_chunk(
        &mut self,
        instructions: &[Instruction],
        cursor: &mut CallFrame,
        limit: u64,
        used: &mut u64,
        partial_steps: &mut u64,
    ) -> RuntimeResult<()> {
        let (locals_base, base, direct_self) =
            (cursor.locals_base, cursor.base, cursor.direct_self);
        let ip = &mut cursor.ip;
        while *used < limit {
            self.max_stack = self.max_stack.max(self.stack.len());
            let ins = &instructions[*ip];
            *ip += 1;
            *used += 1;
            use Instruction as I;
            // The compiler emits these instructions only for a saturated call. Read the
            // arguments in place, then overwrite the first operand with the result.
            macro_rules! inline_primitive {
                ($site:expr, [$($arg:ident),+], $value:expr) => {{
                    self.span = $site.span;
                    let args = self.stack.last_chunk().expect("primitive operands");
                    let start = self.stack.len() - args.len();
                    let [$($arg),+] = args;
                    let value = $value;
                    let base = if $site.tail { self.pop_frame().base } else { start };
                    self.stack[base] = value;
                    self.stack.truncate(base + 1);
                    if $site.tail {
                        return Ok(());
                    }
                }};
            }
            match ins {
                I::Literal(l) => {
                    let v = self.literal(l.clone());
                    self.stack.push(v);
                    if matches!(l, Literal::String(_)) && self.gc_due() {
                        break;
                    }
                }
                I::LocalIntConst {
                    slot,
                    rhs,
                    op,
                    span,
                } => {
                    let left = self.locals[locals_base + slot];
                    if limit - *used < 2 {
                        self.stack.push(left);
                    } else {
                        // The ordinary scalar opcode would see both operands on the stack.
                        self.max_stack = self.max_stack.max(self.stack.len() + 2);
                        *ip += 2;
                        *used += 2;
                        self.span = *span;
                        let right = Value::Int(*rhs);
                        let value = match op {
                            IntConstOp::Add => {
                                self.checked_int(&left, &right, i64::checked_add, false)?
                            }
                            IntConstOp::Sub => {
                                self.checked_int(&left, &right, i64::checked_sub, false)?
                            }
                            IntConstOp::Mul => {
                                self.checked_int(&left, &right, i64::checked_mul, false)?
                            }
                            IntConstOp::Div => {
                                self.checked_int(&left, &right, i64::checked_div, true)?
                            }
                            IntConstOp::Mod => {
                                self.checked_int(&left, &right, i64::checked_rem, true)?
                            }
                            IntConstOp::Eq => self.compare_int(&left, &right, |x, y| x == y)?,
                        };
                        self.stack.push(value);
                    }
                }
                I::Local(id) => {
                    let v = self.locals[locals_base + *id];
                    self.stack.push(v)
                }
                I::SelfGlobal(_, span) if direct_self => self.span = *span,
                I::Global(id, span) | I::SelfGlobal(id, span) => {
                    self.span = *span;
                    if self.worker.is_peer() && self.global_value(*id).is_none() {
                        self.globals[id.0 as usize] = Some(self.fetch_global(*id)?);
                    }
                    let name = &self.evaluation_generation.names[id.0 as usize];
                    let v = self
                        .global_value(*id)
                        .ok_or_else(|| self.trap(format!("uninitialized global {}", name.0)))?;
                    self.stack.push(v)
                }
                I::Ctor(ctor, arity) => {
                    let o = if *arity == 0 {
                        Object::Adt(*ctor, vec![])
                    } else {
                        Object::Ctor {
                            ctor: *ctor,
                            arity: *arity,
                            args: vec![],
                        }
                    };
                    let v = self.heap.alloc(o);
                    self.stack.push(v);
                    if self.gc_due() {
                        break;
                    }
                }
                I::Prim(op) => {
                    let v = match op {
                        PrimId::IntMapEmpty => {
                            self.heap.alloc(Object::IntMap(PersistentMap::new()))
                        }
                        PrimId::StrMapEmpty => {
                            self.heap.alloc(Object::StrMap(PersistentMap::new()))
                        }
                        _ => self.heap.alloc(Object::Prim {
                            op: *op,
                            args: vec![],
                        }),
                    };
                    self.stack.push(v);
                    if self.gc_due() {
                        break;
                    }
                }
                I::Closure {
                    code,
                    multi,
                    captures,
                } => {
                    let env = captures
                        .iter()
                        .map(|id| self.locals[locals_base + *id])
                        .collect();
                    let v = self.heap.alloc(Object::Closure {
                        code: *code,
                        multi: *multi,
                        env,
                    });
                    self.stack.push(v);
                    if self.gc_due() {
                        break;
                    }
                }
                I::Rec(bindings) => {
                    for binding in bindings {
                        let v = self.heap.alloc(Object::Closure {
                            code: binding.code,
                            multi: binding.multi,
                            env: vec![Value::Unit; binding.captures.len()],
                        });
                        self.locals[locals_base + binding.slot] = v;
                    }
                    let base = locals_base;
                    for binding in bindings {
                        let Value::Heap(id) = self.locals[base + binding.slot] else {
                            unreachable!()
                        };
                        let env = self.heap.closure_captures_mut(id);
                        for (capture, slot) in env.iter_mut().zip(&binding.captures) {
                            *capture = self.locals[base + *slot];
                        }
                    }
                    if self.gc_due() {
                        break;
                    }
                }
                I::Bind(id) => {
                    let v = self.pop()?;
                    self.locals[locals_base + *id] = v;
                }
                I::Unbind(ids) => {
                    for id in ids {
                        self.locals[locals_base + *id] = Value::Unit;
                    }
                }
                I::AddInt(site) => inline_primitive!(
                    site,
                    [x, y],
                    self.checked_int(x, y, i64::checked_add, false)?
                ),
                I::SubInt(site) => inline_primitive!(
                    site,
                    [x, y],
                    self.checked_int(x, y, i64::checked_sub, false)?
                ),
                I::MulInt(site) => inline_primitive!(
                    site,
                    [x, y],
                    self.checked_int(x, y, i64::checked_mul, false)?
                ),
                I::DivInt(site) => inline_primitive!(
                    site,
                    [x, y],
                    self.checked_int(x, y, i64::checked_div, true)?
                ),
                I::ModInt(site) => inline_primitive!(
                    site,
                    [x, y],
                    self.checked_int(x, y, i64::checked_rem, true)?
                ),
                I::EqInt(site) => {
                    inline_primitive!(site, [x, y], self.compare_int(x, y, |a, b| a == b)?)
                }
                I::LtInt(site) => {
                    inline_primitive!(site, [x, y], self.compare_int(x, y, |a, b| a < b)?)
                }
                I::LeInt(site) => {
                    inline_primitive!(site, [x, y], self.compare_int(x, y, |a, b| a <= b)?)
                }
                I::GtInt(site) => {
                    inline_primitive!(site, [x, y], self.compare_int(x, y, |a, b| a > b)?)
                }
                I::GeInt(site) => {
                    inline_primitive!(site, [x, y], self.compare_int(x, y, |a, b| a >= b)?)
                }
                I::NotBool(site) => inline_primitive!(site, [v], Value::Bool(!self.bool_value(v)?)),
                I::VecGet(site) => inline_primitive!(site, [i, v], self.vec_get(i, v)?),
                I::VecLen(site) => {
                    inline_primitive!(site, [v], Value::Int(self.vec_ref(v)?.len() as i64))
                }
                I::StrByteAt(site) => inline_primitive!(site, [i, s], self.str_byte_at(i, s)?),
                I::StrByteLen(site) => {
                    inline_primitive!(site, [s], Value::Int(self.str_ref(s)?.len() as i64))
                }
                I::CallPrim { op, span, tail } => {
                    self.frame_mut().ip = *ip;
                    self.span = *span;
                    // Temporarily move the stack so primitive execution can borrow its
                    // argument slice while mutating the heap and I/O state. No allocation.
                    let mut stack = std::mem::take(&mut self.stack);
                    let start = stack.len() - op.arity();
                    let base = if *tail {
                        let f = self.pop_frame();
                        f.base
                    } else {
                        start
                    };
                    let result = self.call_primitive(*op, &stack[start..], base);
                    stack.truncate(base);
                    self.stack = stack;
                    if let Some(v) = result? {
                        self.stack.push(v);
                    }
                    return Ok(());
                }
                I::MakeAdt(ctor, n) => {
                    let start = self.stack.len() - *n as usize;
                    let fields = self.stack.split_off(start);
                    let v = self.heap.alloc(Object::Adt(*ctor, fields));
                    self.stack.push(v);
                    if self.gc_due() {
                        break;
                    }
                }
                I::ApplyN { arity, tail, span } => {
                    self.frame_mut().ip = *ip;
                    self.span = *span;
                    let mut stack = std::mem::take(&mut self.stack);
                    let start = stack.len() - *arity as usize;
                    let func = stack[start - 1];
                    let base = if *tail {
                        self.pop_frame().base
                    } else {
                        start - 1
                    };
                    let result = self.dispatch_multi(func, &stack[start..], base);
                    stack.truncate(base);
                    self.stack = stack;
                    result?;
                    return Ok(());
                }
                I::Apply { tail, span } => {
                    self.frame_mut().ip = *ip;
                    return self.apply(*tail, *span);
                }
                I::SelfApply(span) => {
                    if !direct_self {
                        self.frame_mut().ip = *ip;
                        return self.apply(false, *span);
                    }
                    // The intermediate unary chunk contained Closure + Return.
                    self.span = *span;
                    let charged = (limit - *used).min(2);
                    *used += charged;
                    *partial_steps = 2 - charged;
                }
                I::Vector(n) => {
                    let start = self.stack.len() - *n;
                    let v = self.stack.split_off(start);
                    let v = self.vector(v);
                    self.stack.push(v);
                    if self.gc_due() {
                        break;
                    }
                }
                I::Branch { yes, no } => {
                    let v = self.pop()?;
                    let Value::Bool(b) = v else {
                        return Err(self.trap("non-boolean branch"));
                    };
                    *ip = if b { *yes } else { *no }
                }
                I::Jump(target) => {
                    if *target < *ip {
                        *ip = *target;
                        break;
                    }
                    *ip = *target;
                }
                I::JumpLoop(jump) => {
                    if !direct_self {
                        self.frame_mut().ip = *ip;
                        return self.apply(true, jump.span);
                    }
                    let temps = match &jump.params {
                        LoopParams::Contiguous { first_slot, arity } => {
                            let first = locals_base + first_slot;
                            let end = first + arity;
                            let start = self.stack.len() - arity;
                            self.locals[first..end].copy_from_slice(&self.stack[start..]);
                            end
                        }
                        LoopParams::Mapped { slots, temporaries } => {
                            let start = self.stack.len() - slots.len();
                            for (slot, arg) in slots.iter().zip(&self.stack[start..]) {
                                if let Some(slot) = slot {
                                    self.locals[locals_base + slot] = *arg;
                                }
                            }
                            locals_base + temporaries
                        }
                    };
                    self.locals[temps..].fill(Value::Unit);
                    self.stack.truncate(base);
                    self.span = jump.span;
                    *ip = jump.target;
                    if self.gc_due() {
                        break;
                    }
                }
                I::Case { arms, default } => {
                    let val = self.pop()?;
                    let mut selected = None;
                    for (test, ip) in arms {
                        match test {
                            Test::Lit(l) => {
                                if self.matches(&val, l) {
                                    selected = Some(*ip);
                                    break;
                                }
                            }
                            Test::Ctor(c, ids) => {
                                if let Value::Heap(h) = &val {
                                    if let Object::Adt(tag, fields) = self.heap.get(*h) {
                                        if tag == c {
                                            for (id, v) in ids.iter().zip(fields) {
                                                self.locals[locals_base + *id] = *v;
                                            }
                                            selected = Some(*ip);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    *ip = selected
                        .or(*default)
                        .ok_or_else(|| self.trap("non-exhaustive bytecode case"))?;
                }
                I::Return => {
                    let v = self.pop()?;
                    let f = self.pop_frame();
                    self.stack.truncate(f.base);
                    self.stack.push(v);
                    return Ok(());
                }
            }
        }
        self.frame_mut().ip = *ip;
        Ok(())
    }
    fn frame_mut(&mut self) -> &mut CallFrame {
        let Frame::Byte(f) = self.frames.last_mut().unwrap() else {
            unreachable!()
        };
        f
    }
    fn pop_frame(&mut self) -> CallFrame {
        let Frame::Byte(f) = self.frames.pop().unwrap() else {
            unreachable!()
        };
        self.locals.truncate(f.locals_base);
        f
    }
    fn apply(&mut self, tail: bool, span: Span) -> RuntimeResult<()> {
        self.span = span;
        let arg = self.pop()?;
        let func = self.pop()?;
        let base = if tail {
            let base = self.pop_frame().base;
            self.stack.truncate(base);
            base
        } else {
            self.stack.len()
        };
        self.dispatch(func, arg, base)
    }

    // ApplyN is emitted only for a statically known intra-revision lambda chain.
    fn dispatch_multi(&mut self, func: Value, args: &[Value], base: usize) -> RuntimeResult<()> {
        let Value::Heap(id) = func else {
            return Err(self.trap("calling a non-function"));
        };
        let Object::Closure {
            multi: Some((arity, code)),
            env,
            ..
        } = self.heap.get(id)
        else {
            unreachable!("compiler emits ApplyN only for known lambda chains")
        };
        debug_assert_eq!(*arity as usize, args.len());
        let code = *code;
        let locals_base = self.locals.len();
        let (locals_len, direct_self) = self.frame_layout(code);
        self.locals.resize(locals_base + locals_len, Value::Unit);
        self.locals[locals_base..locals_base + env.len()].copy_from_slice(env);
        let args_base = locals_base + env.len();
        self.locals[args_base..args_base + args.len()].copy_from_slice(args);
        self.frames.push(Frame::Byte(CallFrame {
            direct_self,
            code,
            ip: 0,
            base,
            locals_base,
            locals_len,
        }));
        Ok(())
    }
    fn pop(&mut self) -> RuntimeResult<Value> {
        self.stack
            .pop()
            .ok_or_else(|| self.trap("operand stack underflow"))
    }
    pub(crate) fn literal(&mut self, l: Literal) -> Value {
        match l {
            Literal::Int(n) => Value::Int(n),
            Literal::Bool(b) => Value::Bool(b),
            Literal::Unit => Value::Unit,
            Literal::Char(c) => Value::Char(c),
            Literal::String(s) => self.string(s),
        }
    }
    fn matches(&self, v: &Value, l: &Literal) -> bool {
        match (v, l) {
            (Value::Int(a), Literal::Int(b)) => a == b,
            (Value::Bool(a), Literal::Bool(b)) => a == b,
            (Value::Unit, Literal::Unit) => true,
            (Value::Char(a), Literal::Char(b)) => a == b,
            (Value::Heap(id), Literal::String(s)) => {
                matches!(self.heap.get(*id),Object::String(a) if a==s)
            }
            _ => false,
        }
    }
    pub(super) fn dispatch(
        &mut self,
        mut func: Value,
        arg: Value,
        base: usize,
    ) -> RuntimeResult<()> {
        while let Value::Global(id) = func {
            func = if self.functions[id.0 as usize] {
                let init = self.evaluation_generation.code[id.0 as usize];
                if let Some(&entry) = self.function_entries.get(&init) {
                    Some(entry)
                } else if self.lazy_function_materialization {
                    self.code_chunk(init)
                        .zero_capture_closure()
                        .map(|(code, multi)| {
                            let closure = self.heap.alloc(Object::Closure {
                                code,
                                multi,
                                env: vec![],
                            });
                            self.function_entries.insert(init, closure);
                            closure
                        })
                } else {
                    None
                }
            } else {
                self.globals[id.0 as usize]
            }
            .ok_or_else(|| {
                self.trap(format!(
                    "unknown global {}",
                    self.generation.names[id.0 as usize].0
                ))
            })?;
        }
        let Value::Heap(id) = func else {
            return Err(self.trap("calling a non-function"));
        };
        match self.heap.get(id) {
            Object::Closure { code, env, .. } => {
                let code = *code;
                let locals_base = self.locals.len();
                let (locals_len, direct_self) = self.frame_layout(code);
                self.locals.resize(locals_base + locals_len, Value::Unit);
                self.locals[locals_base..locals_base + env.len()].copy_from_slice(env);
                self.locals[locals_base + env.len()] = arg;
                self.frames.push(Frame::Byte(CallFrame {
                    direct_self,
                    code,
                    ip: 0,
                    base,
                    locals_base,
                    locals_len,
                }))
            }
            Object::Ctor { ctor, arity, args } => {
                let (ctor, arity) = (*ctor, *arity);
                let mut args = args.clone();
                args.push(arg);
                let o = if args.len() == arity {
                    Object::Adt(ctor, args)
                } else {
                    Object::Ctor { ctor, arity, args }
                };
                let v = self.heap.alloc(o);
                self.stack.push(v)
            }
            Object::Prim { op, args } => {
                let op = *op;
                let mut args = args.clone();
                args.push(arg);
                if args.len() < op.arity() {
                    let v = self.heap.alloc(Object::Prim { op, args });
                    self.stack.push(v)
                } else if let Some(v) = self.call_primitive(op, &args, base)? {
                    self.stack.push(v)
                }
            }
            _ => return Err(self.trap("calling a non-function")),
        }
        Ok(())
    }
    fn call_primitive(
        &mut self,
        op: PrimId,
        args: &[Value],
        base: usize,
    ) -> RuntimeResult<Option<Value>> {
        use PrimId::*;
        if self.worker.is_peer() && super::workers::router::host_op(op) {
            self.request = Some((op, args.to_vec()));
            return Ok(None);
        }
        let (func, items, len, acc) = match op {
            VecMap | VecFilter | VecFilterMap | VecAny | VecAll | VecFind => (
                args[0],
                Some(args[1]),
                self.vec_ref(&args[1])?.len(),
                Value::Unit,
            ),
            VecFold => (
                args[0],
                Some(args[2]),
                self.vec_ref(&args[2])?.len(),
                args[1],
            ),
            VecFromFn => {
                let n = self.int_value(&args[0])?;
                if n < 0 {
                    return Err(self.trap("negative vec-from-fn length"));
                }
                let len = usize::try_from(n).map_err(|_| self.trap("vector too large"))?;
                (args[1], None, len, Value::Unit)
            }
            _ => return self.primitive(op, args),
        };
        self.frames.push(Frame::Native(NativeFrame {
            kind: op,
            func,
            items,
            len,
            index: 0,
            acc,
            output: vec![],
            phase: 0,
            base,
            span: self.span,
        }));
        Ok(None)
    }
    fn finish_native(&mut self, base: usize, value: Value) {
        self.stack.truncate(base);
        self.stack.push(value);
    }
    fn native_step(&mut self) -> RuntimeResult<()> {
        use PrimId::*;
        let Frame::Native(mut n) = self.frames.pop().unwrap() else {
            unreachable!()
        };
        self.span = n.span;
        if n.phase == 1 {
            let result = self.pop()?;
            match n.kind {
                VecFold => {
                    let arg = n.item(self)?;
                    n.phase = 2;
                    self.frames.push(Frame::Native(n));
                    return self.dispatch(result, arg, self.stack.len());
                }
                VecMap | VecFromFn => n.output.push(result),
                VecFilterMap => n.output.extend(self.option_value(result)?),
                VecFilter => {
                    if self.bool_value(&result)? {
                        n.output.push(n.item(self)?);
                    }
                }
                VecAny | VecAll => {
                    if self.bool_value(&result)? == (n.kind == VecAny) {
                        self.finish_native(n.base, result);
                        return Ok(());
                    }
                }
                VecFind => {
                    if self.bool_value(&result)? {
                        let found = self.option(Some(n.item(self)?));
                        self.finish_native(n.base, found);
                        return Ok(());
                    }
                }
                _ => unreachable!(),
            }
            n.index += 1;
            n.phase = 0;
        } else if n.phase == 2 {
            n.acc = self.pop()?;
            n.index += 1;
            n.phase = 0;
        }
        if n.index == n.len {
            let v = match n.kind {
                VecFold => n.acc,
                VecAny => Value::Bool(false),
                VecAll => Value::Bool(true),
                VecFind => self.option(None),
                VecMap | VecFromFn | VecFilter | VecFilterMap => self.vector(n.output),
                _ => unreachable!(),
            };
            self.finish_native(n.base, v);
            return Ok(());
        }
        let arg = if n.kind == VecFold {
            n.acc
        } else {
            n.item(self)?
        };
        let func = n.func;
        n.phase = 1;
        self.frames.push(Frame::Native(n));
        self.dispatch(func, arg, self.stack.len())
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn execution_abort_clears_all_storage_before_publication() {
        let source = "(module control) (define (main args) (vec-fold + 0 [1 2 3]))";
        let resolved = crate::resolve::resolve_source(source).unwrap();
        let core = crate::types::infer::infer(&resolved).unwrap();
        for cancelled in [false, true] {
            for entry in ["run", "call", "eval", "initialize"] {
                let mut vm = Vm::new(compile(&core).unwrap());
                let id = DefId("control.main".into());
                let code =
                    CodeId(vm.generation.code[vm.generation.definitions[&id].0 as usize] as u32);
                if entry == "call" {
                    vm.initialize().unwrap();
                    vm.steps = 0;
                }
                let at = Span::new(0, 7, 14);
                vm.span = at;
                if cancelled {
                    vm.cancel = Some(Arc::new(AtomicBool::new(true)));
                } else {
                    vm.fuel = Some(0);
                }
                let error = match entry {
                    "run" => vm.run(&id, &[]).map(|_| ()),
                    "call" => vm.call(vm.global(&id).unwrap(), Value::Unit).map(|_| ()),
                    "eval" => vm.eval_live(code).map(|_| ()),
                    _ => vm.initialize_def(&id),
                }
                .unwrap_err();
                assert_eq!(
                    error.message,
                    if cancelled {
                        "execution interrupted"
                    } else {
                        "execution fuel exhausted"
                    }
                );
                assert_eq!(error.span, at);
                assert!(vm.frames.is_empty());
                assert!(vm.stack.is_empty());
                assert!(vm.locals.is_empty());
                vm.install_live(
                    CodeStore::default(),
                    Arc::new(GenTable::default()),
                    Default::default(),
                );
            }
        }
    }

    #[test]
    fn loop_budget_and_cancel_match_ordinary_calls_at_every_step() {
        let run = |program: &Program, budget, cancel: Option<bool>| {
            let mut vm = Vm::new(program.clone());
            vm.initialize().unwrap();
            vm.steps = 1024 - budget;
            vm.fuel = Some(if cancel.is_some() { 200 } else { budget });
            vm.cancel = cancel.map(|flag| Arc::new(AtomicBool::new(flag)));
            let f = vm.global(&DefId("budget.f".into())).unwrap();
            let result = vm.call(f, Value::Int(3)).map_err(|e| (e.message, e.span));
            (result, vm.fuel, vm.steps)
        };
        for source in [
            "(module budget) (define (f x)
                (define (loop n acc) (if (int= n 0) acc (loop (- n 1) (+ acc 2))))
                (loop x 1))",
            "(module budget)
             (define (loop n acc) (if (int= n 0) acc (loop (- n 1) (+ acc 2))))
             (define (f x) (loop x 1))",
        ] {
            let resolved = crate::resolve::resolve_source(source).unwrap();
            let program = compile(&crate::types::infer::infer(&resolved).unwrap()).unwrap();
            let mut baseline = program.clone();
            let mut replaced = 0;
            for code in &mut baseline.code {
                let named = code.loop_entry.take().is_some();
                for ins in &mut code.instructions {
                    *ins = match ins {
                        Instruction::SelfGlobal(id, span) => Instruction::Global(*id, *span),
                        Instruction::SelfApply(span) => Instruction::Apply {
                            tail: false,
                            span: *span,
                        },
                        Instruction::JumpLoop(jump) => {
                            replaced += 1;
                            if named {
                                Instruction::Apply {
                                    tail: true,
                                    span: jump.span,
                                }
                            } else {
                                Instruction::ApplyN {
                                    arity: 2,
                                    tail: true,
                                    span: jump.span,
                                }
                            }
                        }
                        _ => continue,
                    };
                }
            }
            assert_eq!(replaced, 1);
            for cancel in [None, Some(false), Some(true)] {
                for budget in 0..100 {
                    let expected = run(&baseline, budget, cancel);
                    let actual = run(&program, budget, cancel);
                    assert_eq!(actual, expected, "budget {budget}, cancel {cancel:?}");
                    match &actual.0 {
                        Ok(value) => assert_eq!(*value, Value::Int(7)),
                        Err((reason, _)) => assert_eq!(
                            reason,
                            if cancel == Some(true) {
                                "execution interrupted"
                            } else {
                                "execution fuel exhausted"
                            }
                        ),
                    }
                }
            }
        }
    }

    #[test]
    fn loop_back_edge_drops_only_dead_roots_before_either_gc_threshold() {
        // Enter the back edge with the old argument, a dead temporary, and
        // the new argument all still live. Polling must publish the header
        // IP with the new roots in place before the collector runs.
        for byte_pressure in [false, true] {
            let code = Code {
                arity: 1,
                locals: 3,
                instructions: vec![
                    Instruction::Local(1),
                    Instruction::Return,
                    Instruction::JumpLoop(Box::new(LoopJump {
                        params: LoopParams::Contiguous {
                            first_slot: 1,
                            arity: 1,
                        },
                        target: 0,
                        span: s(),
                    })),
                ],
                loop_entry: None,
            };
            let mut vm = Vm::new(Program {
                code: vec![code],
                generation: GenTable::default(),
                initializers: vec![],
                functions: Default::default(),
            });
            let capture = vm.string("capture");
            let previous = vm.string("previous");
            let dead = vm.string("temporary");
            let next = vm.string("next");
            vm.locals.extend([capture, previous, dead]);
            vm.stack.extend([Value::Unit, next]);
            vm.gc_threshold = if byte_pressure { usize::MAX } else { 3 };
            vm.gc_byte_threshold = if byte_pressure {
                vm.heap.live_bytes() - 1
            } else {
                usize::MAX
            };
            let mut frame = CallFrame {
                code: 0,
                ip: 2,
                base: 0,
                locals_base: 0,
                locals_len: 3,
                direct_self: true,
            };
            vm.frames.push(Frame::Byte(frame.clone()));
            let program = vm.program.clone();
            let mut used = 0;
            vm.run_chunk(
                &program.code[0].instructions,
                &mut frame,
                u64::MAX,
                &mut used,
                &mut 0,
            )
            .unwrap();
            assert_eq!(used, 1);
            assert_eq!(vm.frame_mut().ip, 0);
            assert_eq!(vm.locals, [capture, next, Value::Unit]);
            assert!(vm.stack.is_empty());
            assert_eq!(vm.execute().unwrap(), next);
            assert_eq!(vm.heap.collections, 1);
            assert_eq!(vm.heap.reclaimed, 2);
            assert_eq!(vm.string_value(&capture).unwrap(), "capture");
            assert_eq!(vm.string_value(&next).unwrap(), "next");
        }
    }

    #[test]
    fn native_continuations_consume_fuel_and_check_cancellation() {
        let mut vm = Vm::new(Program {
            code: vec![],
            generation: GenTable::default(),
            initializers: vec![],
            functions: Default::default(),
        });
        let at = Span::new(0, 10, 20);
        vm.span = at;
        // An empty native continuation still consumes a VM execution step.
        let empty = vm.vector(vec![]);
        vm.call_primitive(PrimId::VecMap, &[Value::Unit, empty], 0)
            .unwrap();
        vm.fuel = Some(1);
        vm.execute().unwrap();
        assert_eq!(vm.fuel, Some(0));
        vm.call_primitive(PrimId::VecMap, &[Value::Unit, empty], 0)
            .unwrap();
        vm.fuel = None;
        vm.steps = 1024;
        vm.cancel = Some(Arc::new(AtomicBool::new(true)));
        let error = vm.execute().unwrap_err();
        assert_eq!(error.message, "execution interrupted");
        assert_eq!(error.span, at);

        // A primitive callback runs within its dispatch step. Inspecting the
        // second result completes any? without a step for the third element.
        vm.cancel = None;
        let not = vm.heap.alloc(Object::Prim {
            op: PrimId::Not,
            args: vec![],
        });
        let any_not = vm.heap.alloc(Object::Prim {
            op: PrimId::VecAny,
            args: vec![not],
        });
        let input = vm.vector(vec![
            Value::Bool(true),
            Value::Bool(false),
            Value::Bool(true),
        ]);
        for budget in 0..=3 {
            vm.fuel = Some(budget);
            let result = vm.call(any_not, input);
            if budget == 3 {
                assert_eq!(result.unwrap(), Value::Bool(true));
            } else {
                let error = result.unwrap_err();
                assert_eq!(error.message, "execution fuel exhausted");
                assert_eq!(error.span, at);
            }
            assert_eq!(vm.fuel, Some(0));
        }
    }

    #[test]
    fn vector_primitives_check_host_supplied_values_at_the_call_span() {
        for op in [
            "vec-concat-all",
            "vec-filter-map",
            "vec-filter",
            "vec-any?",
            "vec-all?",
            "vec-find",
        ] {
            let call = if op == "vec-concat-all" {
                format!("({op} xs)")
            } else {
                format!("({op} (fn [x] x) xs)")
            };
            let source = format!("(module input) (define (check xs) {call})");
            let start = source.find(&call).unwrap();
            let at = Span::new(0, start, start + call.len());
            let resolved = crate::resolve::resolve_source(&source).unwrap();
            let core = crate::types::infer::infer(&resolved).unwrap();
            let mut vm = Vm::new(compile(&core).unwrap());
            vm.initialize().unwrap();
            let f = vm.global(&DefId("input.check".into())).unwrap();
            let check = |vm: &mut Vm, argument: Value, reason: &str| {
                let error = vm.call(f, argument).unwrap_err();
                assert_eq!(error.message, reason, "{op}");
                assert_eq!(error.span, at, "{op}");
            };
            match op {
                "vec-concat-all" => {
                    check(&mut vm, Value::Unit, "expected Vec");
                    let outer = vm.vector(vec![Value::Unit]);
                    check(&mut vm, outer, "expected Vec");
                }
                "vec-filter-map" => {
                    let outer = vm.vector(vec![Value::Unit]);
                    check(&mut vm, outer, "expected Option");
                    for (ty, tag, fields) in [
                        (prims::RESULT, 1, vec![Value::Unit]),
                        (prims::OPTION, 2, vec![]),
                        (prims::OPTION, 0, vec![Value::Unit]),
                        (prims::OPTION, 1, vec![]),
                        (prims::OPTION, 1, vec![Value::Unit; 2]),
                    ] {
                        let adt = vm.heap.alloc(Object::Adt(CtorId { ty, tag }, fields));
                        let outer = vm.vector(vec![adt]);
                        check(&mut vm, outer, "expected Option");
                    }
                }
                _ => {
                    let outer = vm.vector(vec![Value::Int(1)]);
                    check(&mut vm, outer, "expected Bool");
                }
            }
        }
    }

    use super::*;
    use crate::vm::compile::compile;
    use crate::vm::prims::{self, PrimOp};
    #[test]
    fn fused_integer_operands_match_scalar_execution_at_every_fuel_boundary() {
        let source = "(module budget) (define (f x) (if (int= x 1) (+ x 41) (+ 0 (+ x 1))))";
        let resolved = crate::resolve::resolve_source(source).unwrap();
        let core = crate::types::infer::infer(&resolved).unwrap();
        let program = compile(&core).unwrap();
        let mut scalar = program.clone();
        let mut fusions = 0;
        for op in scalar.code.iter_mut().flat_map(|c| &mut c.instructions) {
            if let Instruction::LocalIntConst { slot, .. } = op {
                *op = Instruction::Local(*slot);
                fusions += 1;
            }
        }
        assert_eq!(fusions, 2);
        let span_of = |expr: &str| {
            let at = source.find(expr).unwrap();
            Span::new(0, at, at + expr.len())
        };
        let comparison = span_of("(int= x 1)");
        let overflow = span_of("(+ x 1)");
        for arg in [1, i64::MAX] {
            for fuel in 0..=10 {
                let run = |code: &Program| {
                    let mut vm = Vm::new(code.clone());
                    vm.initialize().unwrap();
                    let f = vm.global(&DefId("budget.f".into())).unwrap();
                    vm.fuel = Some(fuel);
                    let result = vm.call(f, Value::Int(arg)).map_err(|e| (e.message, e.span));
                    (result, vm.fuel, vm.max_stack, vm.steps)
                };
                let fused = run(&program);
                assert_eq!(fused, run(&scalar), "argument {arg}, budget {fuel}");
                let expected = match (arg, fuel) {
                    (_, 0..=2) => Err(("execution fuel exhausted".into(), Span::default())),
                    (1, 7..) => Ok(Value::Int(42)),
                    (i64::MAX, 8..) => Err(("Int overflow".into(), overflow)),
                    _ => Err(("execution fuel exhausted".into(), comparison)),
                };
                assert_eq!(fused.0, expected, "argument {arg}, budget {fuel}");
            }
        }
    }

    #[test]
    fn inline_and_first_class_primitive_traps_have_identical_messages_and_spans() {
        for (op, args, message) in [
            ("+", "9223372036854775807 1", "Int overflow"),
            ("-", "-9223372036854775808 1", "Int overflow"),
            ("*", "9223372036854775807 2", "Int overflow"),
            ("/", "-9223372036854775808 -1", "Int overflow"),
            ("mod", "-9223372036854775808 -1", "Int overflow"),
            ("/", "7 0", "division by zero"),
            ("mod", "7 0", "division by zero"),
            ("vec-get", "-1 [3]", "vector index out of bounds"),
            ("str-byte-at", "2 \"é\"", "string byte index out of bounds"),
        ] {
            // Equal-width callee names give both representations the very same byte offsets.
            let alias = "f".repeat(op.len());
            let prefix = format!("(module parity) (define (main args) (let [{alias} {op}] ");
            let span = Span::new(0, prefix.len(), prefix.len() + op.len() + args.len() + 3);
            for callee in [op, &alias] {
                let source = format!("{prefix}({callee} {args})))");
                let resolved = crate::resolve::resolve_source(&source).unwrap();
                let core = crate::types::infer::infer(&resolved).unwrap();
                let mut vm = Vm::new(compile(&core).unwrap());
                let trap = vm.run(&DefId("parity.main".into()), &[]).unwrap_err();
                assert_eq!(trap.message, message, "{source}");
                assert_eq!(trap.span, span, "{source}");
            }
        }
    }

    #[test]
    fn trapped_boundaries_clear_stacks_and_global_reads_keep_spans() {
        let source =
            "(module cleanup) (define value 42) (define bad value) (define (fail x) (/ x 0))";
        let resolved = crate::resolve::resolve_source(source).unwrap();
        let core = crate::types::infer::infer(&resolved).unwrap();
        let mut vm = Vm::new(compile(&core).unwrap());
        let error = vm.initialize_def(&DefId("cleanup.bad".into())).unwrap_err();
        assert!(error.message.contains("uninitialized global cleanup.value"));
        let start = source.find("bad value").unwrap() + 4;
        assert_eq!(error.span, Span::new(0, start, start + 5));
        assert!(vm.frames.is_empty());
        assert!(vm.stack.is_empty());
        assert!(vm.locals.is_empty());
        vm.initialize().unwrap();
        let fail = vm.global(&DefId("cleanup.fail".into())).unwrap();
        let error = vm.call(fail, Value::Int(7)).unwrap_err();
        assert!(error.message.contains("division by zero"));
        let start = source.find("(/ x 0)").unwrap();
        assert_eq!(error.span, Span::new(0, start, start + 7));
        assert!(vm.frames.is_empty());
        assert!(vm.stack.is_empty());
        assert!(vm.locals.is_empty());
        vm.install_live(
            vm.code_store.clone(),
            vm.generation.clone(),
            Default::default(),
        );
    }
    fn s() -> Span {
        Span::new(0, 4, 9)
    }
    fn int(n: i64) -> CoreExpr {
        CoreExpr::Lit {
            val: Literal::Int(n),
            span: s(),
        }
    }
    fn local(id: u32) -> CoreExpr {
        CoreExpr::Local {
            id: LocalId(id),
            ty_args: vec![],
            span: s(),
        }
    }
    fn prim(name: &str, args: Vec<CoreType>) -> CoreExpr {
        CoreExpr::Prim {
            op: PrimOp(name.into()),
            ty_args: args,
            span: s(),
        }
    }
    fn app(f: CoreExpr, a: CoreExpr) -> CoreExpr {
        CoreExpr::App {
            func: Box::new(f),
            arg: Box::new(a),
            span: s(),
        }
    }
    fn binary(name: &str, a: CoreExpr, b: CoreExpr) -> CoreExpr {
        app(app(prim(name, vec![]), a), b)
    }
    fn it() -> CoreType {
        CoreType::Prim(PrimType::Int)
    }
    fn evaluate(e: CoreExpr, ty: CoreType) -> (Vm, RuntimeResult<Value>) {
        let id = DefId("test.result".into());
        let p = CoreProgram {
            types: prims::prelude_types(),
            defs: vec![CoreDef {
                id: id.clone(),
                scheme: TypeScheme::mono(ty),
                body: e,
                deps: vec![],
                span: s(),
            }],
        };
        let mut vm = Vm::new(compile(&p).unwrap());
        let result = vm.initialize().map(|_| vm.global(&id).unwrap());
        (vm, result)
    }
    #[test]
    fn saturated_mutual_multi_calls_reuse_frames_and_locals() {
        let resolved = crate::resolve::resolve_source(
            r#"(module multi)
            (define (main args)
              (define (even n acc)
                (if (int= n 0) acc (odd (- n 1) (+ acc 1))))
              (define (odd n acc)
                (if (int= n 0) acc (even (- n 1) (+ acc 1))))
              (even 50000 0))"#,
        )
        .unwrap();
        let core = crate::types::infer::infer(&resolved).unwrap();
        let mut vm = Vm::new(compile(&core).unwrap());
        assert_eq!(vm.run(&DefId("multi.main".into()), &[]).unwrap(), 50_000);
        // One global, one argument vector, and the two recursive closures:
        // no intermediate closures or other objects over all 50,000 steps.
        assert_eq!(vm.heap.live(), 4);
        assert_eq!(vm.heap.peak_live, 4);
        assert_eq!(vm.heap.collections, 0);
        assert!(vm.max_frames <= 1);
        assert!(vm.max_stack <= 4);
        assert!(vm.locals.is_empty());
        assert!(vm.locals.capacity() <= 16);
        let capacity = vm.locals.capacity();
        let main = vm.global(&DefId("multi.main".into())).unwrap();
        // The argument is unused; a second evaluation reuses all frame storage.
        assert_eq!(vm.call(main, Value::Unit).unwrap(), Value::Int(50_000));
        assert_eq!(vm.locals.capacity(), capacity);
        assert!(vm.locals.is_empty());
    }
    #[test]
    fn multi_entry_and_unary_partial_entry_share_minimal_captures() {
        let resolved = crate::resolve::resolve_source(
            r#"(module partial)
            (define (main args)
              (let [offset 10
                    f (fn [x y] (+ offset (+ x y)))
                    partial (f 3)
                    values (vec-map (fn [n] (f n 2)) [1 2])]
                (+ (f 4 5) (+ (partial 7) (vec-get 1 values)))))"#,
        )
        .unwrap();
        let core = crate::types::infer::infer(&resolved).unwrap();
        let mut vm = Vm::new(compile(&core).unwrap());
        assert_eq!(vm.run(&DefId("partial.main".into()), &[]).unwrap(), 53);
        assert!(vm.locals.is_empty());
        vm.collect(&[]);
        assert_eq!(vm.heap.live(), 1);
    }
    #[test]
    fn named_handles_follow_generation_but_partial_closures_pin_code() {
        let resolved = crate::resolve::resolve_source(
            "(module live) (define (add x y) (+ x y)) (define (sub x y) (- x y))",
        )
        .unwrap();
        let core = crate::types::infer::infer(&resolved).unwrap();
        let mut vm = Vm::new(compile(&core).unwrap());
        vm.initialize().unwrap();
        let add = DefId("live.add".into());
        let sub = DefId("live.sub".into());
        let named = vm.global(&add).unwrap();
        let partial = vm.call(named, Value::Int(10)).unwrap();
        let mut generation = (*vm.generation).clone();
        let add_id = generation.definitions[&add];
        let sub_id = generation.definitions[&sub];
        generation.code[add_id.0 as usize] = generation.code[sub_id.0 as usize];
        vm.generation = Arc::new(generation);
        let updated = vm.call(named, Value::Int(10)).unwrap();
        assert_eq!(vm.call(updated, Value::Int(3)).unwrap(), Value::Int(7));
        assert_eq!(vm.call(partial, Value::Int(3)).unwrap(), Value::Int(13));
    }
    #[test]
    fn mutual_tail_calls_have_bounded_stacks() {
        let ft = CoreType::fun(it(), it());
        let mut bs = vec![];
        for (id, param, next, result) in [(0, 2, 1, 1), (1, 3, 0, 0)] {
            let body = CoreExpr::If {
                cond: Box::new(binary("int=", local(param), int(0))),
                then_br: Box::new(int(result)),
                else_br: Box::new(app(local(next), binary("-", local(param), int(1)))),
                span: s(),
            };
            bs.push(CoreRecBinding {
                id: LocalId(id),
                ty: ft.clone(),
                rhs: CoreExpr::Lam {
                    param: LocalId(param),
                    param_ty: it(),
                    body: Box::new(body),
                    span: s(),
                },
            })
        }
        let e = CoreExpr::LetRec {
            ty_params: vec![],
            bindings: bs,
            body: Box::new(app(local(0), int(50_000))),
            span: s(),
        };
        let (vm, r) = evaluate(e, it());
        assert_eq!(r.unwrap(), Value::Int(1));
        assert!(vm.max_frames <= 2, "frames {}", vm.max_frames);
        assert!(vm.max_stack <= 4, "stack {}", vm.max_stack);
        // Saturated integer primitives allocate nothing, even over 50,000 calls.
        assert!(vm.heap.peak_live <= 4);
    }
    #[test]
    fn sibling_local_id_reuse_preserves_closure_scopes() {
        let make = |text: &str| CoreExpr::Let {
            id: LocalId(0),
            ty_params: vec![],
            val_ty: CoreType::Prim(PrimType::String),
            rhs: Box::new(CoreExpr::Lit {
                val: Literal::String(text.into()),
                span: s(),
            }),
            body: Box::new(CoreExpr::Lam {
                param: LocalId(1),
                param_ty: it(),
                body: Box::new(app(prim("str-byte-len", vec![]), local(0))),
                span: s(),
            }),
            span: s(),
        };
        let ft = CoreType::fun(it(), it());
        let e = CoreExpr::VecLit {
            elem_ty: ft.clone(),
            elems: vec![make("a"), make("long")],
            span: s(),
        };
        let (mut vm, result) = evaluate(e, CoreType::vec(ft));
        let closures = vm.vec_ref(&result.unwrap()).unwrap().clone();
        assert_eq!(vm.call(closures[0], Value::Int(0)).unwrap(), Value::Int(1));
        assert_eq!(vm.call(closures[1], Value::Int(0)).unwrap(), Value::Int(4));
    }
    #[test]
    fn closures_capture_only_free_locals() {
        let e = CoreExpr::Let {
            id: LocalId(0),
            ty_params: vec![],
            val_ty: CoreType::vec(it()),
            rhs: Box::new(CoreExpr::VecLit {
                elem_ty: it(),
                elems: vec![int(42)],
                span: s(),
            }),
            body: Box::new(CoreExpr::Lam {
                param: LocalId(1),
                param_ty: it(),
                body: Box::new(local(1)),
                span: s(),
            }),
            span: s(),
        };
        let (mut vm, result) = evaluate(e, CoreType::fun(it(), it()));
        let Value::Heap(id) = result.unwrap() else {
            panic!()
        };
        let Object::Closure { env, .. } = vm.heap.get(id) else {
            panic!()
        };
        assert!(env.is_empty());
        vm.collect(&[]);
        assert_eq!(vm.heap.live(), 1);
    }
}
