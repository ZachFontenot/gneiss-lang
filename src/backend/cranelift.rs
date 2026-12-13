//! Host AOT emission. PAPs pair a C callback with a uniform Tail entry.
//! Perceus binders are already SSA names.
use super::{lir::*, perceus::*};
use crate::{core::ir::DefId, resolve::SourceFile, vm::prims::PrimId};
use cranelift_codegen::{
    ir::{
        condcodes::IntCC, types::*, AbiParam, Block, FuncRef, InstBuilder, MemFlagsData, Signature,
        StackSlotData, StackSlotKind, TrapCode, Type, Value,
    },
    isa::CallConv,
    settings::{self, Configurable},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{DataDescription, DataId, FuncId, Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn has_self_tail_call(mut expr: &PerceusExpr, id: LirFnId) -> bool {
    use PerceusExpr::*;
    loop {
        expr = match expr {
            Inc { body, .. }
            | Dec { body, .. }
            | RetainEnv { body, .. }
            | ReleaseEnv { body, .. }
            | Reset { body, .. }
            | DropToken { body, .. }
            | Let { body, .. } => body,
            Join { value, body, .. } => {
                if has_self_tail_call(value, id) {
                    return true;
                }
                body
            }
            If {
                then_br, else_br, ..
            } => {
                if has_self_tail_call(then_br, id) {
                    return true;
                }
                else_br
            }
            Case { arms, default, .. } => {
                return arms.iter().any(|arm| {
                    let (PerceusCaseArm::Lit { body, .. } | PerceusCaseArm::Ctor { body, .. }) =
                        arm;
                    has_self_tail_call(body, id)
                }) || default
                    .as_deref()
                    .is_some_and(|body| has_self_tail_call(body, id));
            }
            TailCallDirect { func, .. } => return *func == id,
            Return(_) | TailApply { .. } => return false,
        };
    }
}

fn symbol(op: PrimId) -> String {
    use PrimId::*;
    match op {
        Add => "add",
        Sub => "sub",
        Mul => "mul",
        Div => "div",
        IntEq => "int_eq",
        IntLt => "int_lt",
        IntLe => "int_le",
        IntGe => "int_ge",
        IntGt => "int_gt",
        CharLt => "char_lt",
        CharEq => "char_eq",
        StrEq => "str_eq",
        StrLt => "str_lt",
        BoolEq => "bool_eq",
        BytesEq => "bytes_eq",
        _ => {
            return op
                .name()
                .trim_end_matches('?')
                .replace("->", "_to_")
                .replace('-', "_")
        }
    }
    .into()
}

struct Object {
    module: ObjectModule,
    globals: DataId,
    direct: Vec<FuncId>,
    adapters: BTreeMap<LirFnId, (DataId, FuncId, FuncId)>,
    strings: BTreeMap<String, DataId>,
}

fn tail_signature() -> Signature {
    signature(CallConv::Tail, [I64, I64], Some(I64))
}

fn signature(cc: CallConv, args: impl IntoIterator<Item = Type>, ret: Option<Type>) -> Signature {
    let mut sig = Signature::new(cc);
    let param = |ty| {
        if ty == I16 {
            AbiParam::new(ty).uext()
        } else {
            AbiParam::new(ty)
        }
    };
    sig.params.extend(args.into_iter().map(param));
    sig.returns.extend(ret.map(param));
    sig
}

pub fn emit(p: &PerceusProgram, entry: &DefId, sources: &[SourceFile]) -> Result<Vec<u8>> {
    verify_perceus(p)?;
    let index = p
        .globals
        .iter()
        .position(|g| &g.id == entry)
        .ok_or_else(|| format!("unknown global {}", entry.0))?;
    let mut flags = settings::builder();
    flags.set("opt_level", "speed")?;
    flags.set("is_pic", "true")?;
    flags.set("use_colocated_libcalls", "false")?;
    flags.set("preserve_frame_pointers", "true")?;
    let isa = cranelift_native::builder()?.finish(settings::Flags::new(flags))?;
    if isa.pointer_type() != I64 {
        return Err("native backend requires a 64-bit host".into());
    }
    let macho = isa.triple().binary_format == target_lexicon::BinaryFormat::Macho;
    let mut builder = ObjectBuilder::new(isa, "gneiss", cranelift_module::default_libcall_names())?;
    builder.unwind_info(!macho).per_function_section(true);
    let mut module = ObjectModule::new(builder);
    let globals = module.declare_data("GLOBALS", Linkage::Local, true, false)?;
    let mut data = DataDescription::new();
    data.set_align(8);
    data.define_zeroinit(p.globals.len() * 8);
    module.define_data(globals, &data)?;
    let mut direct = vec![];
    for f in &p.functions {
        let sig = signature(
            CallConv::Tail,
            std::iter::repeat_n(I64, 1 + f.params.len()),
            Some(I64),
        );
        direct.push(module.declare_anonymous_function(&sig)?);
    }
    let mut obj = Object {
        module,
        globals,
        direct,
        adapters: BTreeMap::new(),
        strings: BTreeMap::new(),
    };
    let mut context = obj.module.make_context();
    let mut frontend = FunctionBuilderContext::new();
    let main_sig = signature(obj.cc(), [I32, I64], Some(I32));
    let run_sig = signature(obj.cc(), [I64], Some(I64));
    let run = obj.module.declare_anonymous_function(&run_sig)?;
    let main = obj
        .module
        .declare_function("main", Linkage::Export, &main_sig)?;
    enum Entry {
        Body(usize),
        Adapter(usize, bool),
        Main,
        Run,
    }
    let mut define = |obj: &mut Object, id: FuncId, entry: Entry| -> Result<()> {
        context.func.signature = obj
            .module
            .declarations()
            .get_function_decl(id)
            .signature
            .clone();
        let mut b = FunctionBuilder::new(&mut context.func, &mut frontend);
        let start = b.create_block();
        b.append_block_params_for_function_params(start);
        b.switch_to_block(start);
        let params = b.block_params(start).to_vec();
        let mut fun = Function {
            obj,
            b,
            ctx: params[0],
            vars: BTreeMap::new(),
            program: p,
            call_span: false,
            pending_charge: 0,
            self_loop: None,
        };
        match entry {
            Entry::Main => fun.main(run, sources, params[0], params[1])?,
            Entry::Run => fun.run(index)?,
            Entry::Adapter(i, tail) => fun.adapter(i, params[1], tail),
            Entry::Body(i) => {
                let f = &p.functions[i];
                fun.call_span = f.use_call_span;
                fun.vars.extend(
                    f.params
                        .iter()
                        .map(|p| p.var)
                        .zip(params[1..].iter().copied()),
                );
                let drops = f
                    .params
                    .iter()
                    .filter(|p| p.mode == ParamMode::Owned)
                    .map(|p| p.var)
                    .collect::<Vec<_>>();
                fun.poll(f.span, &drops)?;
                let id = LirFnId(i as u32);
                if has_self_tail_call(&f.body, id) {
                    let header = fun.b.create_block();
                    let initial_args = params[1..]
                        .iter()
                        .copied()
                        .map(Into::into)
                        .collect::<Vec<_>>();
                    for param in &f.params {
                        let value = fun.b.append_block_param(header, I64);
                        fun.vars.insert(param.var, value);
                    }
                    fun.b.ins().jump(header, &initial_args);
                    fun.b.switch_to_block(header);
                    fun.self_loop = Some((id, header));
                }
                fun.expr(&f.body, None)?;
            }
        }
        fun.b.seal_all_blocks();
        fun.b.finalize(fun.obj.module.target_config());
        #[cfg(any(debug_assertions, test))]
        cranelift_codegen::verify_function(&context.func, obj.module.isa())
            .map_err(|e| format!("invalid native function: {e}"))?;
        obj.module.define_function(id, &mut context)?;
        obj.module.clear_context(&mut context);
        Ok(())
    };
    // Discover address-taken entries while lowering the bodies.
    for i in 0..p.functions.len() {
        let id = obj.direct[i];
        define(&mut obj, id, Entry::Body(i))?;
    }
    for (f, (_, call, tail)) in std::mem::take(&mut obj.adapters) {
        define(&mut obj, call, Entry::Adapter(f.0 as usize, false))?;
        define(&mut obj, tail, Entry::Adapter(f.0 as usize, true))?;
    }
    define(&mut obj, run, Entry::Run)?;
    define(&mut obj, main, Entry::Main)?;
    Ok(obj.module.finish().emit()?)
}

impl Object {
    fn cc(&self) -> CallConv {
        self.module.isa().default_call_conv()
    }
    fn data(
        &mut self,
        name: Option<&str>,
        mut bytes: Vec<u8>,
        adapters: Option<(FuncId, FuncId)>,
    ) -> Result<DataId> {
        let id = match name {
            Some(n) => self.module.declare_data(n, Linkage::Local, false, false)?,
            None => self.module.declare_anonymous_data(false, false)?,
        };
        let mut data = DataDescription::new();
        if bytes.is_empty() {
            bytes.push(0);
        }
        data.define(bytes.into_boxed_slice());
        data.set_align(8);
        if let Some((id, tail)) = adapters {
            let call = self.module.declare_func_in_data(id, &mut data);
            data.write_function_addr(8, call);
            let tail = self.module.declare_func_in_data(tail, &mut data);
            data.write_function_addr(24, tail);
        }
        self.module.define_data(id, &data)?;
        Ok(id)
    }
}

struct Function<'a, 'b> {
    obj: &'a mut Object,
    b: FunctionBuilder<'b>,
    ctx: Value,
    vars: BTreeMap<LirVar, Value>,
    program: &'a PerceusProgram,
    call_span: bool,
    pending_charge: i64,
    self_loop: Option<(LirFnId, Block)>,
}

impl Function<'_, '_> {
    fn addr(&mut self, id: DataId) -> Value {
        let gv = self.obj.module.declare_data_in_func(id, self.b.func);
        self.b.ins().symbol_value(I64, gv)
    }
    fn string(&mut self, s: &str) -> Result<[Value; 2]> {
        let id = if let Some(&id) = self.obj.strings.get(s) {
            id
        } else {
            let id = self.obj.data(None, s.as_bytes().to_vec(), None)?;
            self.obj.strings.insert(s.into(), id);
            id
        };
        Ok([self.addr(id), self.b.ins().iconst(I64, s.len() as i64)])
    }
    fn word(&mut self, n: u32) -> Value {
        self.b.ins().iconst(I32, i64::from(n))
    }
    fn array(&mut self, values: &[Value]) -> Value {
        if values.is_empty() {
            return self.b.ins().iconst(I64, 0);
        }
        let slot = self.b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            values.len() as u32 * 8,
            3,
        ));
        for (i, &v) in values.iter().enumerate() {
            self.b.ins().stack_store(I64, v, slot, i as i32 * 8);
        }
        self.b.ins().stack_addr(I64, slot, 0)
    }
    fn values(&self, args: &[LirVar]) -> Vec<Value> {
        args.iter().map(|v| self.vars[v]).collect()
    }
    fn buffer(&mut self, args: &[LirVar]) -> [Value; 2] {
        [self.array(&self.values(args)), self.word(args.len() as u32)]
    }
    fn direct(&mut self, i: usize) -> FuncRef {
        self.obj
            .module
            .declare_func_in_func(self.obj.direct[i], self.b.func)
    }
    fn call(&mut self, f: FuncRef, args: &[Value]) -> Value {
        self.flush_charge();
        let inst = self.b.ins().call(f, args);
        self.b.inst_results(inst)[0]
    }
    fn runtime(&mut self, name: &str, args: &[Value], ret: Option<Type>) -> Result<Option<Value>> {
        let sig = signature(
            self.obj.cc(),
            args.iter().map(|&v| self.b.func.dfg.value_type(v)),
            ret,
        );
        let id = self.obj.module.declare_function(
            &format!("gneiss_rt_{name}"),
            Linkage::Import,
            &sig,
        )?;
        let f = self.obj.module.declare_func_in_func(id, self.b.func);
        let inst = self.b.ins().call(f, args);
        Ok(self.b.inst_results(inst).first().copied())
    }
    fn rt(&mut self, name: &str, args: &[Value]) -> Result<Value> {
        self.flush_charge();
        Ok(self.runtime(name, args, Some(I64))?.unwrap())
    }
    fn heap_rc(&mut self, name: &str, v: Value, args: &[Value]) -> Result<()> {
        let low_bit = self.b.ins().band_imm_u(v, 1);
        let even = self.b.ins().icmp_imm_s(IntCC::Equal, low_bit, 0);
        let nonzero = self.b.ins().icmp_imm_s(IntCC::NotEqual, v, 0);
        let heap = self.b.ins().band(even, nonzero);
        let next = self.split(heap);
        // RC helpers cannot observe or change the fiber countdown.
        self.runtime(name, args, None)?;
        self.b.ins().jump(next, &[]);
        self.b.switch_to_block(next);
        Ok(())
    }
    fn dec(&mut self, v: Value) -> Result<()> {
        self.heap_rc("dec", v, &[v])
    }
    fn pap(&mut self, id: LirFnId, arity: u16, captures: &[LirVar]) -> Result<Value> {
        let data = if let Some(&(data, ..)) = self.obj.adapters.get(&id) {
            data
        } else {
            let sig = signature(self.obj.cc(), [I64, I64, I32], Some(I64));
            let call = self.obj.module.declare_anonymous_function(&sig)?;
            let tail = self
                .obj
                .module
                .declare_anonymous_function(&tail_signature())?;
            // repr(C) NativePap: immortal header, C entry, arity, Tail entry.
            let mut pap = vec![0; 32];
            pap[7] = 11; // TAG_NATIVE_PAP
            pap[16..18].copy_from_slice(&arity.to_ne_bytes());
            let data = self.obj.data(None, pap, Some((call, tail)))?;
            self.obj.adapters.insert(id, (data, call, tail));
            data
        };
        let template = self.addr(data);
        if captures.is_empty() {
            return Ok(template);
        }
        let [buf, n] = self.buffer(captures);
        self.rt("capture", &[template, buf, n])
    }
    fn literal(&mut self, lit: &LirLit) -> Result<Value> {
        let bits = match lit {
            LirLit::Int(x) if (-(1 << 61)..1 << 61).contains(x) => x << 2 | 1,
            LirLit::Int(x) => {
                let raw = self.b.ins().iconst(I64, *x);
                return self.rt("encode_int", &[raw]);
            }
            LirLit::Char(c) => 7 | ((*c as i64) << 4),
            LirLit::Bool(b) => 3 | ((*b as i64) << 4),
            LirLit::Unit => 11,
            LirLit::String(s) => {
                let args = self.string(s)?;
                return self.rt("alloc_string", &args);
            }
        };
        Ok(self.b.ins().iconst(I64, bits))
    }
    fn apply(&mut self, f: LirVar, args: &[LirVar], span: SpanId) -> Result<Value> {
        let [ptr, n] = self.buffer(args);
        let s = self.word(span.0);
        self.rt("apply", &[self.ctx, self.vars[&f], ptr, n, s])
    }
    fn direct_args(&self, args: &[LirVar]) -> Vec<Value> {
        std::iter::once(self.ctx)
            .chain(args.iter().map(|v| self.vars[v]))
            .collect()
    }
    fn op(&mut self, op: &PerceusOp, trap_drops: &[LirVar]) -> Result<Value> {
        let op = match op {
            PerceusOp::Reuse {
                token,
                ctor,
                fields,
            } => {
                let [ptr, n] = self.buffer(fields);
                let tag = self.b.ins().iconst(I16, i64::from(ctor.tag));
                return self.rt("reuse_adt", &[self.vars[token], tag, ptr, n]);
            }
            PerceusOp::Lir(op) => op,
        };
        use LirOp::*;
        match op {
            Lit(l) => self.literal(l),
            Alias(v) => Ok(self.vars[v]),
            MakeAdt { ctor, fields } => {
                if fields.is_empty() {
                    return Ok(self.b.ins().iconst(I64, 15 | (i64::from(ctor.tag) << 4)));
                }
                let [ptr, n] = self.buffer(fields);
                let tag = self.b.ins().iconst(I16, i64::from(ctor.tag));
                self.rt("alloc_adt", &[tag, ptr, n])
            }
            MakeVec { elems } => {
                let buf = self.buffer(elems);
                self.rt("alloc_vec", &buf)
            }
            MakeSharedEnv { captures } => {
                let buf = self.buffer(captures);
                self.rt("alloc_env", &buf)
            }
            ProjectEnv { env, index } => {
                let i = self.word(*index);
                let v = self.rt("env_field", &[self.vars[env], i])?;
                self.retain(v)
            }
            MakePap {
                func,
                total_arity,
                captured_args,
            } => self.pap(*func, *total_arity, captured_args),
            LoadGlobal { global, span } => {
                let table = self.addr(self.obj.globals);
                let v = self
                    .b
                    .ins()
                    .load(I64, MemFlagsData::new(), table, global.0 as i32 * 8);
                let [name, len] = self.string(&self.program.globals[global.0 as usize].id.0)?;
                let s = self.word(span.0);
                self.rt("load_global", &[self.ctx, v, name, len, s])
            }
            CallDirect { func, args, .. } => {
                let target = self.direct(func.0 as usize);
                Ok(self.call(target, &self.direct_args(args)))
            }
            Apply { func, args, span } => self.apply(*func, args, *span),
            Prim { op, args, span } => self.prim(*op, args, *span, trap_drops),
        }
    }
    fn prim(
        &mut self,
        op: PrimId,
        args: &[LirVar],
        span: SpanId,
        trap_drops: &[LirVar],
    ) -> Result<Value> {
        use PrimId::*;
        // Saturated VM primitives execute operand loads and an opcode.
        // Concurrent opcodes are already charged at dispatch.
        if !crate::vm::prims::is_concurrency(op.name()) {
            self.charge(args.len() as i64 + 1);
        }
        match op {
            BoolEq | CharEq | CharLt => {
                let cc = if op == CharLt {
                    IntCC::UnsignedLessThan
                } else {
                    IntCC::Equal
                };
                Ok(self.tagged_cmp(cc, self.vars[&args[0]], self.vars[&args[1]]))
            }
            Not => Ok(self.b.ins().bxor_imm_u(self.vars[&args[0]], 16)),
            Add | Sub | Mul | IntEq | IntLt | IntLe | IntGt | IntGe | BitAnd | BitOr | BitXor
            | BitNot => self.int_prim(op, args, span, trap_drops),
            _ => {
                self.flush_charge();
                let result = self.prim_call(op, args, span)?;
                self.check(result, trap_drops)?;
                Ok(result)
            }
        }
    }
    fn prim_call(&mut self, op: PrimId, args: &[LirVar], span: SpanId) -> Result<Value> {
        let mut inputs = self.direct_args(args);
        inputs.push(if self.call_span {
            self.runtime("call_span", &[self.ctx], Some(I32))?.unwrap()
        } else {
            self.word(span.0)
        });
        Ok(self.runtime(&symbol(op), &inputs, Some(I64))?.unwrap())
    }
    fn tagged_cmp(&mut self, cc: IntCC, a: Value, b: Value) -> Value {
        let cmp = self.b.ins().icmp(cc, a, b);
        let yes = self.b.ins().iconst(I64, 19);
        let no = self.b.ins().iconst(I64, 3);
        self.b.ins().select(cmp, yes, no)
    }
    fn int_prim(
        &mut self,
        op: PrimId,
        args: &[LirVar],
        span: SpanId,
        trap_drops: &[LirVar],
    ) -> Result<Value> {
        use PrimId::*;
        let a = self.vars[&args[0]];
        let b = args.get(1).map_or(a, |v| self.vars[v]);
        // Only odd, statically typed Ints have the signed 62-bit layout.
        let both = self.b.ins().band(a, b);
        let immediate = self.b.ins().band_imm_u(both, 1);
        let slow = self.split(immediate);
        self.b.set_cold_block(slow);
        let merge = self.b.create_block();
        let result = self.b.append_block_param(merge, I64);
        let fast = match op {
            Add | Sub | Mul => {
                // Overflow in the scaled domain means the result needs boxing
                // or exceeds i64. Let the runtime distinguish those cases.
                let scaled_b = self.b.ins().band_imm_s(b, -4);
                let (value, overflow) = match op {
                    Add => self.b.ins().sadd_overflow(a, scaled_b),
                    Sub => self.b.ins().ssub_overflow(a, scaled_b),
                    _ => {
                        let raw_a = self.b.ins().sshr_imm_u(a, 2);
                        self.b.ins().smul_overflow(raw_a, scaled_b)
                    }
                };
                let tagged = if op == Mul {
                    self.b.ins().bor_imm_u(value, 1)
                } else {
                    value
                };
                self.b
                    .ins()
                    .brif(overflow, slow, &[], merge, &[tagged.into()]);
                None
            }
            IntEq => Some(self.tagged_cmp(IntCC::Equal, a, b)),
            IntLt => Some(self.tagged_cmp(IntCC::SignedLessThan, a, b)),
            IntLe => Some(self.tagged_cmp(IntCC::SignedLessThanOrEqual, a, b)),
            IntGt => Some(self.tagged_cmp(IntCC::SignedGreaterThan, a, b)),
            IntGe => Some(self.tagged_cmp(IntCC::SignedGreaterThanOrEqual, a, b)),
            BitAnd => Some(both),
            BitOr => Some(self.b.ins().bor(a, b)),
            BitXor => {
                let payload_b = self.b.ins().band_imm_s(b, -4);
                Some(self.b.ins().bxor(a, payload_b))
            }
            BitNot => Some(self.b.ins().bxor_imm_s(a, -4)),
            _ => unreachable!(),
        };
        if let Some(fast) = fast {
            self.b.ins().jump(merge, &[fast.into()]);
        }
        self.b.switch_to_block(slow);
        // These helpers never poll or inspect the countdown. Successful paths
        // rejoin with the same pending charge; a trap commits it before cleanup.
        let fallback = self.prim_call(op, args, span)?;
        if matches!(op, Add | Sub | Mul) {
            self.check(fallback, trap_drops)?;
        }
        self.b.ins().jump(merge, &[fallback.into()]);
        self.b.switch_to_block(merge);
        Ok(result)
    }
    fn split(&mut self, test: Value) -> Block {
        let yes = self.b.create_block();
        let no = self.b.create_block();
        self.b.ins().brif(test, yes, &[], no, &[]);
        self.b.switch_to_block(yes);
        no
    }
    fn check(&mut self, v: Value, drops: &[LirVar]) -> Result<()> {
        let failed = self.b.ins().icmp_imm_s(IntCC::Equal, v, 0);
        let next = self.split(failed);
        self.b.set_cold_block(self.b.current_block().unwrap());
        if self.pending_charge != 0 {
            self.debit(self.pending_charge);
        }
        for var in drops {
            self.dec(self.vars[var])?;
        }
        self.b.ins().return_(&[v]);
        self.b.switch_to_block(next);
        Ok(())
    }
    // Accumulate straight-line work in the fiber-local countdown. Only
    // suspend at a poll, where cancellation has an exact drop list.
    fn charge(&mut self, steps: i64) {
        self.pending_charge += steps;
    }
    fn flush_charge(&mut self) {
        let steps = std::mem::take(&mut self.pending_charge);
        if steps != 0 {
            self.debit(steps);
        }
    }
    fn debit(&mut self, steps: i64) -> Value {
        let flags = MemFlagsData::new();
        let left = self.b.ins().load(I64, flags, self.ctx, 0);
        let left = self.b.ins().iadd_imm_s(left, -steps);
        self.store_countdown(left);
        left
    }
    fn store_countdown(&mut self, left: Value) {
        self.b.ins().store(MemFlagsData::new(), left, self.ctx, 0);
    }
    fn poll(&mut self, span: SpanId, drops: &[LirVar]) -> Result<()> {
        let steps = std::mem::take(&mut self.pending_charge);
        let left = self.debit(steps + 1);
        let due = self
            .b
            .ins()
            .icmp_imm_s(IntCC::SignedLessThanOrEqual, left, 0);
        let next = self.split(due);
        self.b.set_cold_block(self.b.current_block().unwrap());
        self.poll_slow(span, drops)?;
        self.b.ins().jump(next, &[]);
        self.b.switch_to_block(next);
        Ok(())
    }
    fn poll_slow(&mut self, span: SpanId, drops: &[LirVar]) -> Result<()> {
        let site = self.word(span.0);
        let result = self.rt("safepoint", &[self.ctx, site])?;
        self.check(result, drops)
    }
    fn loop_back(
        &mut self,
        header: Block,
        args: &[LirVar],
        tail_span: SpanId,
        entry_span: SpanId,
        drops: &[LirVar],
    ) -> Result<()> {
        let args = self
            .values(args)
            .into_iter()
            .map(Into::into)
            .collect::<Vec<_>>();
        // Fuse the tail-site and next entry debits. If due, replay the two
        // poll points in order: each has its own span and a poll may refill.
        let steps = std::mem::take(&mut self.pending_charge);
        let left = self.debit(steps + 2);
        let due = self
            .b
            .ins()
            .icmp_imm_s(IntCC::SignedLessThanOrEqual, left, 0);
        let slow = self.b.create_block();
        self.b.set_cold_block(slow);
        self.b.ins().brif(due, slow, &[], header, &args);
        self.b.switch_to_block(slow);
        let tail_due = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, left, 0);
        let entry_due = self.split(tail_due);
        self.b.set_cold_block(self.b.current_block().unwrap());
        self.b.set_cold_block(entry_due);
        let tail_left = self.b.ins().iadd_imm_s(left, 1);
        self.store_countdown(tail_left);
        self.poll_slow(tail_span, drops)?;
        let left = self.debit(1);
        let due = self
            .b
            .ins()
            .icmp_imm_s(IntCC::SignedLessThanOrEqual, left, 0);
        self.b.ins().brif(due, entry_due, &[], header, &args);
        self.b.switch_to_block(entry_due);
        self.poll_slow(entry_span, drops)?;
        self.b.ins().jump(header, &args);
        Ok(())
    }
    fn matches(&mut self, v: Value, lit: &LirLit) -> Result<Value> {
        match lit {
            LirLit::Int(n) => {
                let raw = self.rt("decode_int", &[v])?;
                Ok(self.b.ins().icmp_imm_s(IntCC::Equal, raw, *n))
            }
            LirLit::String(_) => {
                let s = self.literal(lit)?;
                let zero = self.word(0);
                let eq = self.rt("str_eq", &[self.ctx, v, s, zero])?;
                self.dec(s)?;
                Ok(self.b.ins().icmp_imm_s(IntCC::Equal, eq, 19))
            }
            _ => {
                let expected = self.literal(lit)?;
                Ok(self.b.ins().icmp(IntCC::Equal, v, expected))
            }
        }
    }
    fn case(
        &mut self,
        v: Value,
        arms: &[PerceusCaseArm],
        default: Option<&PerceusExpr>,
        join: Option<Block>,
    ) -> Result<()> {
        let mut tag = None;
        for arm in arms {
            let (body, next) = match arm {
                PerceusCaseArm::Lit { lit, body } => {
                    let test = self.matches(v, lit)?;
                    (body, self.split(test))
                }
                PerceusCaseArm::Ctor {
                    ctor,
                    binders,
                    body,
                    take_fields,
                } => {
                    if tag.is_none() {
                        tag = self.runtime("adt_tag", &[v], Some(I16))?;
                    }
                    let test =
                        self.b
                            .ins()
                            .icmp_imm_s(IntCC::Equal, tag.unwrap(), i64::from(ctor.tag));
                    let next = self.split(test);
                    for (i, (var, _)) in binders.iter().enumerate() {
                        let index = self.word(i as u32);
                        let field = if *take_fields {
                            self.rt("adt_take_field", &[v, index])?
                        } else {
                            let field = self.rt("adt_field", &[v, index])?;
                            self.retain(field)?
                        };
                        self.vars.insert(*var, field);
                    }
                    (body, next)
                }
            };
            self.expr(body, join)?;
            self.b.switch_to_block(next);
        }
        if let Some(body) = default {
            self.expr(body, join)?;
        } else {
            // Verified exhaustive case.
            self.b.ins().trap(TrapCode::unwrap_user(1));
        }
        Ok(())
    }
    fn expr(&mut self, mut e: &PerceusExpr, join: Option<Block>) -> Result<()> {
        use PerceusExpr::*;
        loop {
            e = match e {
                Inc { var, count, body } | RetainEnv { var, count, body } => {
                    let v = self.vars[var];
                    let n = self.word(*count);
                    self.heap_rc("inc_n", v, &[v, n])?;
                    body
                }
                Dec { var, body } | ReleaseEnv { var, body } | DropToken { token: var, body } => {
                    // Environments and non-null reset tokens are ordinary RC handles.
                    self.dec(self.vars[var])?;
                    body
                }
                Reset {
                    token,
                    scrutinee,
                    body,
                    ..
                } => {
                    let ptr = self.rt("reset", &[self.vars[scrutinee]])?;
                    self.vars.insert(*token, ptr);
                    body
                }
                Let {
                    var,
                    op,
                    body,
                    trap_drops,
                    ..
                } => {
                    let result = self.op(op, trap_drops)?;
                    if matches!(
                        op,
                        PerceusOp::Lir(
                            LirOp::Apply { .. }
                                | LirOp::CallDirect { .. }
                                | LirOp::LoadGlobal { .. }
                        )
                    ) {
                        self.check(result, trap_drops)?;
                    }
                    self.vars.insert(*var, result);
                    body
                }
                Join {
                    var, value, body, ..
                } => {
                    self.flush_charge();
                    let cont = self.b.create_block();
                    let param = self.b.append_block_param(cont, I64);
                    self.expr(value, Some(cont))?;
                    self.b.switch_to_block(cont);
                    self.vars.insert(*var, param);
                    body
                }
                If {
                    cond,
                    then_br,
                    else_br,
                    ..
                } => {
                    self.charge(1);
                    self.flush_charge();
                    let test = self.b.ins().icmp_imm_s(IntCC::Equal, self.vars[cond], 19);
                    let other = self.split(test);
                    self.expr(then_br, join)?;
                    self.b.switch_to_block(other);
                    else_br
                }
                Case {
                    scrutinee,
                    arms,
                    default,
                    ..
                } => {
                    self.flush_charge();
                    return self.case(self.vars[scrutinee], arms, default.as_deref(), join);
                }
                Return(v) => {
                    self.flush_charge();
                    let v = self.vars[v];
                    if let Some(block) = join {
                        self.b.ins().jump(block, &[v.into()]);
                    } else {
                        self.b.ins().return_(&[v]);
                    }
                    break;
                }
                TailCallDirect { func, args, span } => {
                    let target = &self.program.functions[func.0 as usize];
                    let drops = target
                        .params
                        .iter()
                        .zip(args)
                        .filter_map(|(p, &arg)| (p.mode == ParamMode::Owned).then_some(arg))
                        .collect::<Vec<_>>();
                    if let Some((id, header)) = self.self_loop {
                        if id == *func {
                            self.loop_back(header, args, *span, target.span, &drops)?;
                            break;
                        }
                    }
                    self.poll(*span, &drops)?;
                    let f = self.direct(func.0 as usize);
                    let args = self.direct_args(args);
                    self.b.ins().return_call(f, &args);
                    break;
                }
                TailApply { func, args, span } => {
                    let mut drops = vec![*func];
                    drops.extend(args);
                    self.poll(*span, &drops)?;
                    let [ptr, n] = self.buffer(args);
                    let s = self.word(span.0);
                    let slot = self.b.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        8,
                        3,
                    ));
                    let out = self.b.ins().stack_addr(I64, slot, 0);
                    let result =
                        self.rt("tail_prepare", &[self.ctx, self.vars[func], ptr, n, s, out])?;
                    let entry = self.b.ins().stack_load(I64, I64, slot, 0);
                    let done = self.split(entry);
                    let sig = self.b.import_signature(tail_signature());
                    self.b
                        .ins()
                        .return_call_indirect(sig, entry, &[self.ctx, result]);
                    self.b.switch_to_block(done);
                    self.b.ins().return_(&[result]);
                    break;
                }
            };
        }
        Ok(())
    }
    fn retain(&mut self, v: Value) -> Result<Value> {
        self.heap_rc("inc", v, &[v])?;
        Ok(v)
    }
    fn adapter(&mut self, i: usize, argv: Value, tail: bool) {
        let mut args = vec![self.ctx];
        for j in 0..self.program.functions[i].params.len() {
            args.push(
                self.b
                    .ins()
                    .load(I64, MemFlagsData::new(), argv, j as i32 * 8),
            );
        }
        let target = self.direct(i);
        if tail {
            self.b.ins().return_call(target, &args);
        } else {
            let result = self.call(target, &args);
            self.b.ins().return_(&[result]);
        }
    }
    fn main(
        &mut self,
        run: FuncId,
        sources: &[SourceFile],
        argc: Value,
        argv: Value,
    ) -> Result<()> {
        let p = self.program;
        let spans = p
            .spans
            .iter()
            .flat_map(|s| [s.file_id, s.start, s.end])
            .flat_map(u32::to_ne_bytes)
            .collect();
        let table = self.obj.data(Some("SPAN_TABLE"), spans, None)?;
        let ptr = self.addr(table);
        let count = self.word(p.spans.len() as u32);
        self.ctx = self.rt("start", &[argc, argv, ptr, count])?;
        let mut files = vec![];
        let mut offsets = vec![];
        for src in sources {
            let path = src.path.to_string_lossy();
            offsets.push((files.len(), path.len(), src.text.len()));
            files.extend(path.as_bytes());
            files.extend(src.text.as_bytes());
        }
        let table = self.obj.data(Some("FILE_TABLE"), files, None)?;
        let base = self.addr(table);
        for (off, pn, tn) in offsets {
            let path = self.b.ins().iadd_imm_s(base, off as i64);
            let text = self.b.ins().iadd_imm_s(path, pn as i64);
            let pn = self.b.ins().iconst(I64, pn as i64);
            let tn = self.b.ins().iconst(I64, tn as i64);
            self.runtime("add_source", &[self.ctx, path, pn, text, tn], None)?;
        }
        let globals = self.addr(self.obj.globals);
        let entry = self.obj.module.declare_func_in_func(run, self.b.func);
        let callback = self.b.ins().func_addr(I64, entry);
        let result = self.rt("run", &[self.ctx, callback])?;
        let n = self.word(p.globals.len() as u32);
        let code = self
            .runtime("finish", &[self.ctx, globals, n, result], Some(I32))?
            .unwrap();
        self.b.ins().return_(&[code]);
        Ok(())
    }
    fn run(&mut self, index: usize) -> Result<()> {
        let p = self.program;
        let globals = self.addr(self.obj.globals);
        let exit = self.b.create_block();
        let result = self.b.append_block_param(exit, I64);
        let pass1 = p.globals.iter().enumerate().filter(|(_, g)| g.is_function);
        let pass2 = p
            .init_order
            .iter()
            .map(|id| id.0 as usize)
            .map(|i| (i, &p.globals[i]))
            .filter(|(_, g)| !g.is_function);
        for (i, g) in pass1.chain(pass2) {
            let f = self.direct(g.init_fn.0 as usize);
            let v = self.call(f, &[self.ctx]);
            let next = self.b.create_block();
            self.b.ins().brif(v, next, &[], exit, &[v.into()]);
            self.b.switch_to_block(next);
            self.b
                .ins()
                .store(MemFlagsData::new(), v, globals, i as i32 * 8);
        }
        let entry = self
            .b
            .ins()
            .load(I64, MemFlagsData::new(), globals, index as i32 * 8);
        self.retain(entry)?;
        let args = self.rt("args", &[self.ctx])?;
        let buf = self.array(&[args]);
        let n = self.word(1);
        let span = self.word(p.functions[p.globals[index].init_fn.0 as usize].span.0);
        let v = self.rt("apply", &[self.ctx, entry, buf, n, span])?;
        self.b.ins().jump(exit, &[v.into()]);
        self.b.switch_to_block(exit);
        self.b.ins().return_(&[result]);
        Ok(())
    }
}
