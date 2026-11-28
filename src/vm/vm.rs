use super::{
    bytecode::*,
    heap::*,
    prims::{self, PrimOp},
};
use crate::{core::ir::*, span::Span};
use std::{collections::BTreeMap, rc::Rc};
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
    pub env: BTreeMap<LocalId, Value>,
}
#[derive(Clone, Debug)]
pub(crate) struct NativeFrame {
    pub kind: String,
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
pub struct Vm {
    pub heap: Heap,
    pub stack: Vec<Value>,
    frames: Vec<Frame>,
    pub generation: Rc<GenTable>,
    program: Program,
    globals: BTreeMap<usize, Value>,
    pub stdout: String,
    pub stderr: String,
    pub live_io: bool,
    pub max_frames: usize,
    pub max_stack: usize,
    gc_threshold: usize,
    pub(crate) span: Span,
}
impl Vm {
    pub fn new(program: Program) -> Self {
        Self {
            generation: Rc::new(program.generation.clone()),
            program,
            heap: Heap::default(),
            stack: vec![],
            frames: vec![],
            globals: BTreeMap::new(),
            stdout: String::new(),
            stderr: String::new(),
            live_io: false,
            max_frames: 0,
            max_stack: 0,
            gc_threshold: 1024,
            span: Span::default(),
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
            let code = self.generation.definitions[&id];
            if !self.globals.contains_key(&code) {
                let v = self.eval_code(code)?;
                self.globals.insert(code, v);
            }
        }
        for id in ids {
            let code = self.generation.definitions[&id];
            if !self.globals.contains_key(&code) {
                let v = self.eval_code(code)?;
                self.globals.insert(code, v);
            }
        }
        Ok(())
    }
    pub fn run(&mut self, entry: &DefId, args: &[String]) -> RuntimeResult<i64> {
        self.initialize()?;
        let vals = args.iter().map(|s| self.string(s.clone())).collect();
        let arg = self.vector(vals);
        let result = self.call(Value::Global(entry.clone()), arg)?;
        if let Value::Int(n) = result {
            Ok(n)
        } else {
            Err(self.trap("main did not return Int"))
        }
    }
    pub fn call(&mut self, func: Value, arg: Value) -> RuntimeResult<Value> {
        self.stack.clear();
        self.frames.clear();
        self.dispatch(func, arg, 0)?;
        self.execute()
    }
    pub fn global(&self, id: &DefId) -> Option<Value> {
        if self.program.functions.contains(id) {
            Some(Value::Global(id.clone()))
        } else {
            self.generation
                .definitions
                .get(id)
                .and_then(|code| self.globals.get(code))
                .cloned()
        }
    }
    fn eval_code(&mut self, code: usize) -> RuntimeResult<Value> {
        self.stack.clear();
        self.frames.clear();
        self.frames.push(Frame::Byte(CallFrame {
            code,
            ip: 0,
            base: 0,
            env: BTreeMap::new(),
        }));
        self.execute()
    }
    pub fn collect(&mut self, pins: &[Value]) -> usize {
        let mut roots = self.stack.clone();
        roots.extend(self.globals.values().cloned());
        roots.extend_from_slice(pins);
        for f in &self.frames {
            match f {
                Frame::Byte(f) => roots.extend(f.env.values().cloned()),
                Frame::Native(f) => {
                    roots.push(f.func.clone());
                    roots.push(f.acc.clone());
                    roots.extend(f.items.clone());
                    roots.extend(f.output.clone())
                }
            }
        }
        self.heap.collect(roots)
    }
    fn execute(&mut self) -> RuntimeResult<Value> {
        while !self.frames.is_empty() {
            self.max_frames = self.max_frames.max(self.frames.len());
            self.max_stack = self.max_stack.max(self.stack.len());
            if self.heap.live() > self.gc_threshold {
                self.collect(&[]);
                self.gc_threshold = (self.heap.live() * 2).max(1024);
            }
            if matches!(self.frames.last(), Some(Frame::Native(_))) {
                self.native_step()?;
                continue;
            }
            let ins = {
                let Frame::Byte(f) = self.frames.last_mut().unwrap() else {
                    unreachable!()
                };
                let ins = self.program.code[f.code].instructions[f.ip].clone();
                f.ip += 1;
                ins
            };
            use Instruction as I;
            match ins {
                I::Literal(l) => {
                    let v = self.literal(l);
                    self.stack.push(v)
                }
                I::Local(id) => {
                    let v = self
                        .frame()
                        .env
                        .get(&id)
                        .cloned()
                        .ok_or_else(|| self.trap("unbound local in bytecode"))?;
                    self.stack.push(v)
                }
                I::Global(id) => {
                    let v = self
                        .global(&id)
                        .ok_or_else(|| self.trap(format!("uninitialized global {}", id.0)))?;
                    self.stack.push(v)
                }
                I::Ctor(ctor, arity) => {
                    let o = if arity == 0 {
                        Object::Adt(ctor, vec![])
                    } else {
                        Object::Ctor {
                            ctor,
                            arity,
                            args: vec![],
                        }
                    };
                    let v = self.heap.alloc(o);
                    self.stack.push(v)
                }
                I::Prim(op) => {
                    let v = match op.0.as_str() {
                        "int-map-empty" => self.heap.alloc(Object::IntMap(BTreeMap::new())),
                        "str-map-empty" => self.heap.alloc(Object::StrMap(BTreeMap::new())),
                        _ => self.heap.alloc(Object::Prim { op, args: vec![] }),
                    };
                    self.stack.push(v)
                }
                I::Closure {
                    code,
                    param,
                    captures,
                } => {
                    let env = captures
                        .into_iter()
                        .map(|id| (id, self.frame().env[&id].clone()))
                        .collect();
                    let v = self.heap.alloc(Object::Closure { code, param, env });
                    self.stack.push(v)
                }
                I::Rec(bindings) => {
                    let mut ids = vec![];
                    for (id, code, param, captures) in bindings {
                        let v = self.heap.alloc(Object::Closure {
                            code,
                            param,
                            env: BTreeMap::new(),
                        });
                        self.frame_mut().env.insert(id, v.clone());
                        if let Value::Heap(g) = v {
                            ids.push((g, captures))
                        }
                    }
                    let env = self.frame().env.clone();
                    for (id, captures) in ids {
                        if let Object::Closure { env: e, .. } = self.heap.get_mut(id) {
                            *e = captures
                                .into_iter()
                                .map(|id| (id, env[&id].clone()))
                                .collect();
                        }
                    }
                }
                I::Bind(id) => {
                    let v = self.pop()?;
                    self.frame_mut().env.insert(id, v);
                }
                I::Unbind(ids) => {
                    for id in ids {
                        self.frame_mut().env.remove(&id);
                    }
                }
                I::Apply { tail, span } => {
                    self.span = span;
                    let arg = self.pop()?;
                    let func = self.pop()?;
                    let base = if tail {
                        let Frame::Byte(f) = self.frames.pop().unwrap() else {
                            unreachable!()
                        };
                        self.stack.truncate(f.base);
                        f.base
                    } else {
                        self.stack.len()
                    };
                    self.dispatch(func, arg, base)?;
                }
                I::Vector(n) => {
                    let start = self.stack.len() - n;
                    let v = self.stack.split_off(start);
                    let v = self.vector(v);
                    self.stack.push(v)
                }
                I::Branch { yes, no } => {
                    let v = self.pop()?;
                    let Value::Bool(b) = v else {
                        return Err(self.trap("non-boolean branch"));
                    };
                    self.frame_mut().ip = if b { yes } else { no }
                }
                I::Jump(ip) => self.frame_mut().ip = ip,
                I::Case { arms, default } => {
                    let val = self.pop()?;
                    let mut selected = None;
                    for (test, ip) in arms {
                        match test {
                            Test::Lit(l) => {
                                if self.matches(&val, &l) {
                                    selected = Some(ip);
                                    break;
                                }
                            }
                            Test::Ctor(c, ids) => {
                                if let Value::Heap(h) = &val {
                                    if let Object::Adt(tag, fields) = self.heap.get(*h) {
                                        if *tag == c {
                                            let fields = fields.clone();
                                            for (id, v) in ids.into_iter().zip(fields) {
                                                self.frame_mut().env.insert(id, v);
                                            }
                                            selected = Some(ip);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.frame_mut().ip = selected
                        .or(default)
                        .ok_or_else(|| self.trap("non-exhaustive bytecode case"))?;
                }
                I::Return => {
                    let v = self.pop()?;
                    let Frame::Byte(f) = self.frames.pop().unwrap() else {
                        unreachable!()
                    };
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
            func = self
                .generation
                .definitions
                .get(&id)
                .and_then(|code| self.globals.get(code))
                .cloned()
                .ok_or_else(|| self.trap(format!("unknown global {}", id.0)))?;
        }
        let Value::Heap(id) = func else {
            return Err(self.trap("calling a non-function"));
        };
        match self.heap.get(id).clone() {
            Object::Closure {
                code,
                param,
                mut env,
            } => {
                env.insert(param, arg);
                self.frames.push(Frame::Byte(CallFrame {
                    code,
                    ip: 0,
                    base,
                    env,
                }))
            }
            Object::Ctor {
                ctor,
                arity,
                mut args,
            } => {
                args.push(arg);
                let o = if args.len() == arity {
                    Object::Adt(ctor, args)
                } else {
                    Object::Ctor { ctor, arity, args }
                };
                let v = self.heap.alloc(o);
                self.stack.push(v)
            }
            Object::Prim { op, mut args } => {
                args.push(arg);
                if args.len() < arity(&op) {
                    let v = self.heap.alloc(Object::Prim { op, args });
                    self.stack.push(v)
                } else if matches!(op.0.as_str(), "vec-map" | "vec-fold" | "vec-from-fn") {
                    let (func, items, acc) = match op.0.as_str() {
                        "vec-map" => (args[0].clone(), self.vec_value(&args[1])?, Value::Unit),
                        "vec-fold" => (args[0].clone(), self.vec_value(&args[2])?, args[1].clone()),
                        _ => {
                            let n = self.int_value(&args[0])?;
                            if n < 0 {
                                return Err(self.trap("negative vec-from-fn length"));
                            }
                            (
                                args[1].clone(),
                                (0..n).map(Value::Int).collect(),
                                Value::Unit,
                            )
                        }
                    };
                    self.frames.push(Frame::Native(NativeFrame {
                        kind: op.0,
                        func,
                        items,
                        index: 0,
                        acc,
                        output: vec![],
                        phase: 0,
                        base,
                        span: self.span,
                    }))
                } else {
                    let v = self.primitive(&op, &args)?;
                    self.stack.push(v)
                }
            }
            _ => return Err(self.trap("calling a non-function")),
        }
        Ok(())
    }
    fn native_step(&mut self) -> RuntimeResult<()> {
        let Frame::Native(mut n) = self.frames.pop().unwrap() else {
            unreachable!()
        };
        self.span = n.span;
        if n.phase == 1 {
            let result = self.pop()?;
            if n.kind == "vec-fold" {
                let arg = n.items[n.index].clone();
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
            let v = if n.kind == "vec-fold" {
                n.acc
            } else {
                self.vector(n.output)
            };
            self.stack.truncate(n.base);
            self.stack.push(v);
            return Ok(());
        }
        let arg = if n.kind == "vec-fold" {
            n.acc.clone()
        } else {
            n.items[n.index].clone()
        };
        let func = n.func.clone();
        n.phase = 1;
        self.frames.push(Frame::Native(n));
        self.dispatch(func, arg, self.stack.len())
    }
}
fn arity(op: &PrimOp) -> usize {
    let mut t = prims::signature(op).expect("verified primitive").body;
    let mut n = 0;
    while let CoreType::Fun(_, b) = t {
        n += 1;
        t = *b
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::compile::compile;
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
                deps: vec![
                    DepRef::Type { id: prims::OPTION },
                    DepRef::Type { id: prims::RESULT },
                    DepRef::Type { id: prims::PAIR },
                ],
                span: s(),
            }],
        };
        let mut vm = Vm::new(compile(&p).unwrap());
        let result = vm.initialize().map(|_| vm.global(&id).unwrap());
        (vm, result)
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
        assert!(vm.heap.collections > 0);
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
        assert_eq!(
            vm.call(closures[0].clone(), Value::Int(0)).unwrap(),
            Value::Int(1)
        );
        assert_eq!(
            vm.call(closures[1].clone(), Value::Int(0)).unwrap(),
            Value::Int(4)
        );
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
