use super::host_io::{HostIo, LiveHostIo};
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
}
#[derive(Clone, Debug)]
pub(crate) struct NativeFrame {
    pub kind: PrimId,
    pub func: Value,
    pub items: Vec<Value>,
    pub index: usize,
    pub acc: Value,
    pub output: Vec<Value>,
    pub phase: u8,
    pub base: usize,
    pub span: Span,
}
#[derive(Clone, Debug)]
enum Frame {
    Byte(CallFrame),
    Native(NativeFrame),
}
/// An in-process host may request a view of the live heap at a GC-safe
/// instruction boundary (after primitive argument slices return to the VM).
#[derive(Clone)]
pub(crate) struct HostAccess {
    pub pending: Rc<std::cell::Cell<bool>>,
    pub service: Rc<dyn Fn(&mut Vm)>,
}

const MIN_GC_OBJECTS: usize = 1024;
const MIN_GC_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone)]
pub struct Vm {
    pub code_store: CodeStore,
    pub(crate) host_access: Option<HostAccess>,
    /// Additional pinned handles supplied lazily at collection time.
    pub(crate) checkpoint_roots: Option<Rc<dyn Fn() -> Vec<Value>>>,
    live_mode: bool,
    live_roots: Vec<Value>,
    evaluation_generation: Rc<GenTable>,
    pub heap: Heap,
    pub stack: Vec<Value>,
    pub locals: Vec<Value>,
    frames: Vec<Frame>,
    pub generation: Rc<GenTable>,
    program: Rc<Program>,
    globals: Vec<Option<Value>>,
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
    pub fn new(program: Program) -> Self {
        let globals = vec![None; program.generation.names.len()];
        let functions = program
            .generation
            .names
            .iter()
            .map(|id| program.functions.contains(id))
            .collect();
        Self {
            code_store: CodeStore::default(),
            host_access: None,
            checkpoint_roots: None,
            live_mode: false,
            live_roots: vec![],
            evaluation_generation: Rc::new(program.generation.clone()),
            generation: Rc::new(program.generation.clone()),
            program: Rc::new(program),
            heap: Heap::default(),
            stack: vec![],
            locals: vec![],
            frames: vec![],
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
    pub fn new_live(store: CodeStore, generation: Rc<GenTable>) -> Self {
        let mut vm = Self::new(Program {
            code: vec![],
            generation: (*generation).clone(),
            initializers: vec![],
            functions: Default::default(),
        });
        vm.code_store = store;
        vm.live_mode = true;
        vm.generation = generation;
        vm
    }
    /// Installation is legal only at an evaluation boundary.
    pub fn install_live(
        &mut self,
        store: CodeStore,
        generation: Rc<GenTable>,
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
    pub(crate) fn checkpoint_slots(&self) -> (Vec<Option<Value>>, Vec<bool>) {
        (self.globals.clone(), self.functions.clone())
    }

    pub(crate) fn restore_slots(
        &mut self,
        generation: Rc<GenTable>,
        globals: &[Option<Value>],
        functions: &[bool],
    ) {
        debug_assert!(self.frames.is_empty());
        self.function_entries.clear();
        for (i, value) in globals.iter().enumerate() {
            if functions[i] {
                if let Some(v) = value {
                    self.function_entries.insert(generation.code[i], *v);
                }
            }
        }
        self.globals = globals.to_vec();
        self.functions = functions.to_vec();
        self.evaluation_generation = generation.clone();
        self.generation = generation;
    }

    /// Called only on a private publication candidate. Its initializers may
    /// collect, so keep the suspended caller's allocations at their handles.
    pub(crate) fn detach_evaluator(&mut self) -> Vec<Value> {
        let mut pins = std::mem::take(&mut self.stack);
        pins.append(&mut self.locals);
        pins.extend(self.globals.iter().flatten().copied());
        for frame in self.frames.drain(..) {
            if let Frame::Native(f) = frame {
                pins.extend([f.func, f.acc]);
                pins.extend(f.items);
                pins.extend(f.output);
            }
        }
        self.host_access = None;
        pins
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
    fn code_locals(&self, code: usize) -> usize {
        if self.live_mode {
            self.code_store.get(CodeId(code as u32)).code.locals
        } else {
            self.program.code[code].locals
        }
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
        self.evaluation_generation = Rc::clone(&self.generation);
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
        self.evaluation_generation = Rc::clone(&self.generation);
        self.stack.clear();
        self.frames.clear();
        self.locals.clear();
        let locals_len = self.code_locals(code);
        self.locals.resize(locals_len, Value::Unit);
        self.frames.push(Frame::Byte(CallFrame {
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
        let checkpoint_roots = self
            .checkpoint_roots
            .as_ref()
            .map(|trace| trace())
            .unwrap_or_default();
        let roots = self
            .stack
            .iter()
            .chain(self.locals.iter())
            .chain(self.globals.iter().flatten())
            .chain(self.function_entries.values())
            .chain(pins)
            .chain(&checkpoint_roots)
            .chain(self.live_roots.iter())
            .copied()
            .chain(
                self.frames
                    .iter()
                    .filter_map(|f| {
                        if let Frame::Native(f) = f {
                            Some(f)
                        } else {
                            None
                        }
                    })
                    .flat_map(|f| {
                        [f.func, f.acc]
                            .into_iter()
                            .chain(f.items.iter().copied())
                            .chain(f.output.iter().copied())
                    }),
            );
        let freed = self.heap.collect(roots);
        self.gc_threshold = self.heap.live().saturating_mul(2).max(MIN_GC_OBJECTS);
        self.gc_byte_threshold = self.heap.live_bytes().saturating_mul(2).max(MIN_GC_BYTES);
        freed
    }
    fn execute(&mut self) -> RuntimeResult<Value> {
        let program = Rc::clone(&self.program);
        // Hold only the current chunk while executing. Cloning the entire
        // arena at every initializer/eval would make loading N definitions
        // quadratic in the number of compiled chunks.
        let mut live_code: Option<(usize, Rc<Code>)> = None;
        let host = self.host_access.clone();
        loop {
            if let Some(host) = &host {
                if host.pending.replace(false) {
                    (host.service)(self);
                }
            }
            if self.frames.is_empty() {
                break;
            }
            if let Some(fuel) = &mut self.fuel {
                if *fuel == 0 {
                    return Err(self.trap("execution fuel exhausted"));
                }
                *fuel -= 1;
            }
            if self.steps.is_multiple_of(1024)
                && self
                    .cancel
                    .as_ref()
                    .is_some_and(|c| c.load(Ordering::Relaxed))
            {
                return Err(self.trap("execution interrupted"));
            }
            self.steps = self.steps.wrapping_add(1);
            self.max_frames = self.max_frames.max(self.frames.len());
            self.max_stack = self.max_stack.max(self.stack.len());
            if self.heap.live() > self.gc_threshold
                || self.heap.live_bytes() > self.gc_byte_threshold
            {
                self.collect(&[]);
            }
            if matches!(self.frames.last(), Some(Frame::Native(_))) {
                self.native_step()?;
                continue;
            }
            if self.live_mode {
                let code = self.frame().code;
                if live_code.as_ref().is_none_or(|(id, _)| *id != code) {
                    live_code = Some((
                        code,
                        Rc::clone(&self.code_store.get(CodeId(code as u32)).code),
                    ));
                }
            }
            let ins = {
                let Frame::Byte(f) = self.frames.last_mut().unwrap() else {
                    unreachable!()
                };
                let code = match &live_code {
                    Some((_, code)) => code.as_ref(),
                    None => &program.code[f.code],
                };
                let ins = &code.instructions[f.ip];
                f.ip += 1;
                ins
            };
            use Instruction as I;
            match ins {
                I::Literal(l) => {
                    let v = self.literal(l.clone());
                    self.stack.push(v)
                }
                I::Local(id) => {
                    let v = self.frame_locals()[*id];
                    self.stack.push(v)
                }
                I::Global(id, span) => {
                    self.span = *span;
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
                    self.stack.push(v)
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
                    self.stack.push(v)
                }
                I::Closure {
                    code,
                    multi,
                    captures,
                } => {
                    let env = captures.iter().map(|id| self.frame_locals()[*id]).collect();
                    let v = self.heap.alloc(Object::Closure {
                        code: *code,
                        multi: *multi,
                        env,
                    });
                    self.stack.push(v)
                }
                I::Rec(bindings) => {
                    for binding in bindings {
                        let v = self.heap.alloc(Object::Closure {
                            code: binding.code,
                            multi: binding.multi,
                            env: vec![Value::Unit; binding.captures.len()],
                        });
                        self.frame_locals_mut()[binding.slot] = v;
                    }
                    let base = self.frame().locals_base;
                    for binding in bindings {
                        let Value::Heap(id) = self.locals[base + binding.slot] else {
                            unreachable!()
                        };
                        let env = self.heap.closure_captures_mut(id);
                        for (capture, slot) in env.iter_mut().zip(&binding.captures) {
                            *capture = self.locals[base + *slot];
                        }
                    }
                }
                I::Bind(id) => {
                    let v = self.pop()?;
                    self.frame_locals_mut()[*id] = v;
                }
                I::Unbind(ids) => {
                    for id in ids {
                        self.frame_locals_mut()[*id] = Value::Unit;
                    }
                }
                I::CallPrim { op, span, tail } => {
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
                    let result =
                        if matches!(op, PrimId::VecMap | PrimId::VecFold | PrimId::VecFromFn) {
                            self.start_native(*op, &stack[start..], base).map(|()| None)
                        } else {
                            self.primitive(*op, &stack[start..]).map(Some)
                        };
                    stack.truncate(base);
                    self.stack = stack;
                    if let Some(v) = result? {
                        self.stack.push(v);
                    }
                }
                I::MakeAdt(ctor, n) => {
                    let start = self.stack.len() - *n as usize;
                    let fields = self.stack.split_off(start);
                    let v = self.heap.alloc(Object::Adt(*ctor, fields));
                    self.stack.push(v);
                }
                I::ApplyN { arity, tail, span } => {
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
                }
                I::Apply { tail, span } => {
                    self.span = *span;
                    let arg = self.pop()?;
                    let func = self.pop()?;
                    let base = if *tail {
                        let f = self.pop_frame();
                        self.stack.truncate(f.base);
                        f.base
                    } else {
                        self.stack.len()
                    };
                    self.dispatch(func, arg, base)?;
                }
                I::Vector(n) => {
                    let start = self.stack.len() - *n;
                    let v = self.stack.split_off(start);
                    let v = self.vector(v);
                    self.stack.push(v)
                }
                I::Branch { yes, no } => {
                    let v = self.pop()?;
                    let Value::Bool(b) = v else {
                        return Err(self.trap("non-boolean branch"));
                    };
                    self.frame_mut().ip = if b { *yes } else { *no }
                }
                I::Jump(ip) => self.frame_mut().ip = *ip,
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
                                            let Some(Frame::Byte(frame)) = self.frames.last_mut()
                                            else {
                                                unreachable!()
                                            };
                                            for (id, v) in ids.iter().zip(fields) {
                                                self.locals[frame.locals_base + *id] = *v;
                                            }
                                            selected = Some(*ip);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.frame_mut().ip = selected
                        .or(*default)
                        .ok_or_else(|| self.trap("non-exhaustive bytecode case"))?;
                }
                I::Return => {
                    let v = self.pop()?;
                    let f = self.pop_frame();
                    self.stack.truncate(f.base);
                    self.stack.push(v)
                }
            }
        }
        self.pop()
    }
    fn frame(&self) -> &CallFrame {
        let Frame::Byte(f) = self.frames.last().unwrap() else {
            unreachable!()
        };
        f
    }
    fn frame_mut(&mut self) -> &mut CallFrame {
        let Frame::Byte(f) = self.frames.last_mut().unwrap() else {
            unreachable!()
        };
        f
    }
    fn frame_locals(&self) -> &[Value] {
        let f = self.frame();
        &self.locals[f.locals_base..f.locals_base + f.locals_len]
    }
    fn frame_locals_mut(&mut self) -> &mut [Value] {
        let f = self.frame();
        let (base, len) = (f.locals_base, f.locals_len);
        &mut self.locals[base..base + len]
    }
    fn pop_frame(&mut self) -> CallFrame {
        let Frame::Byte(f) = self.frames.pop().unwrap() else {
            unreachable!()
        };
        self.locals.truncate(f.locals_base);
        f
    }
    // ApplyN is emitted only for a statically known intra-revision lambda chain.
    // Neither entering a closure nor invoking a primitive is a GC safepoint.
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
        let locals_len = self.code_locals(code);
        self.locals.resize(locals_base + locals_len, Value::Unit);
        self.locals[locals_base..locals_base + env.len()].copy_from_slice(env);
        let args_base = locals_base + env.len();
        self.locals[args_base..args_base + args.len()].copy_from_slice(args);
        self.frames.push(Frame::Byte(CallFrame {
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
    fn dispatch(&mut self, mut func: Value, arg: Value, base: usize) -> RuntimeResult<()> {
        while let Value::Global(id) = func {
            func = if self.functions[id.0 as usize] {
                self.function_entries
                    .get(&self.evaluation_generation.code[id.0 as usize])
                    .copied()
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
                let locals_len = self.code_locals(code);
                self.locals.resize(locals_base + locals_len, Value::Unit);
                self.locals[locals_base..locals_base + env.len()].copy_from_slice(env);
                self.locals[locals_base + env.len()] = arg;
                self.frames.push(Frame::Byte(CallFrame {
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
                } else if matches!(op, PrimId::VecMap | PrimId::VecFold | PrimId::VecFromFn) {
                    self.start_native(op, &args, base)?;
                } else {
                    let v = self.primitive(op, &args)?;
                    self.stack.push(v)
                }
            }
            _ => return Err(self.trap("calling a non-function")),
        }
        Ok(())
    }
    fn start_native(&mut self, op: PrimId, args: &[Value], base: usize) -> RuntimeResult<()> {
        let (func, items, acc) = match op {
            PrimId::VecMap => (args[0], self.vec_value(&args[1])?, Value::Unit),
            PrimId::VecFold => (args[0], self.vec_value(&args[2])?, args[1]),
            PrimId::VecFromFn => {
                let n = self.int_value(&args[0])?;
                if n < 0 {
                    return Err(self.trap("negative vec-from-fn length"));
                }
                (args[1], (0..n).map(Value::Int).collect(), Value::Unit)
            }
            _ => unreachable!(),
        };
        self.frames.push(Frame::Native(NativeFrame {
            kind: op,
            func,
            items,
            index: 0,
            acc,
            output: vec![],
            phase: 0,
            base,
            span: self.span,
        }));
        Ok(())
    }
    fn native_step(&mut self) -> RuntimeResult<()> {
        let Frame::Native(mut n) = self.frames.pop().unwrap() else {
            unreachable!()
        };
        self.span = n.span;
        if n.phase == 1 {
            let result = self.pop()?;
            if n.kind == PrimId::VecFold {
                let arg = n.items[n.index];
                n.phase = 2;
                self.frames.push(Frame::Native(n));
                return self.dispatch(result, arg, self.stack.len());
            }
            n.output.push(result);
            n.index += 1;
            n.phase = 0;
        } else if n.phase == 2 {
            n.acc = self.pop()?;
            n.index += 1;
            n.phase = 0;
        }
        if n.index == n.items.len() {
            let v = if n.kind == PrimId::VecFold {
                n.acc
            } else {
                self.vector(n.output)
            };
            self.stack.truncate(n.base);
            self.stack.push(v);
            return Ok(());
        }
        let arg = if n.kind == PrimId::VecFold {
            n.acc
        } else {
            n.items[n.index]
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
                    Rc::new(GenTable::default()),
                    Default::default(),
                );
            }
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
        vm.frames.push(Frame::Native(NativeFrame {
            kind: PrimId::VecMap,
            func: Value::Unit,
            items: vec![],
            index: 0,
            acc: Value::Unit,
            output: vec![],
            phase: 0,
            base: 0,
            span: at,
        }));
        vm.fuel = Some(1);
        vm.execute().unwrap();
        assert_eq!(vm.fuel, Some(0));
        vm.frames.push(Frame::Native(NativeFrame {
            kind: PrimId::VecMap,
            func: Value::Unit,
            items: vec![],
            index: 0,
            acc: Value::Unit,
            output: vec![],
            phase: 0,
            base: 0,
            span: at,
        }));
        vm.fuel = None;
        vm.steps = 1024;
        vm.cancel = Some(Arc::new(AtomicBool::new(true)));
        let error = vm.execute().unwrap_err();
        assert_eq!(error.message, "execution interrupted");
        assert_eq!(error.span, at);
    }

    use super::*;
    use crate::vm::compile::compile;
    use crate::vm::prims::{self, PrimOp};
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
        vm.generation = Rc::new(generation);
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
        let closures = vm.vec_value(&result.unwrap()).unwrap();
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
