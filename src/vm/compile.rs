use super::{bytecode::*, heap::GlobalId, prims::PrimId};
use crate::{core::ir::*, diag::Result};
use std::collections::{BTreeMap, BTreeSet};
pub fn compile(program: &CoreProgram) -> Result<Program> {
    crate::core::verify::verify(program)?;
    let mut generation = GenTable::default();
    for d in &program.defs {
        let id = GlobalId(u32::try_from(generation.names.len()).expect("too many globals"));
        generation.definitions.insert(d.id.clone(), id);
        generation.names.push(d.id.clone());
        generation.code.push(0);
    }
    let mut c = Compiler {
        globals: generation.definitions.clone(),
        loop_bodies: vec![],
        code: vec![],
        closures: BTreeMap::new(),
        capture_meta: BTreeMap::new(),
        metadata: vec![],
        ctors: program
            .types
            .iter()
            .flat_map(|t| t.ctors.iter().map(|c| (c.id, c.fields.len())))
            .collect(),
    };
    let mut functions = BTreeSet::new();
    for d in &program.defs {
        let code = c.definition(d);
        generation.code[generation.definitions[&d.id].0 as usize] = code;
        if matches!(d.body, CoreExpr::Lam { .. }) {
            functions.insert(d.id.clone());
        }
    }
    fn visit(
        id: &DefId,
        defs: &BTreeMap<DefId, &CoreDef>,
        seen: &mut BTreeSet<DefId>,
        out: &mut Vec<DefId>,
    ) {
        if !seen.insert(id.clone()) {
            return;
        }
        if let Some(d) = defs.get(id) {
            for dep in &d.deps {
                if let DepRef::Def { id, .. } = dep {
                    visit(id, defs, seen, out)
                }
            }
            out.push(id.clone());
        }
    }
    let defs = program.defs.iter().map(|d| (d.id.clone(), d)).collect();
    let mut seen = BTreeSet::new();
    let mut initializers = vec![];
    for d in &program.defs {
        visit(&d.id, &defs, &mut seen, &mut initializers)
    }
    Ok(Program {
        code: c.code,
        generation,
        initializers,
        functions,
    })
}
// AST identity is only a cache key, never an ordering or emitted artifact input.
// Capture arities affect specialization; outer slot numbers do not affect code.
type ClosureKey = (usize, Vec<(LocalId, u16)>, bool);
type ClosureEntries = (usize, Option<(u16, usize)>);
struct Compiler {
    // Each nested recursive definition supplies the identity of its final body.
    loop_bodies: Vec<(usize, SelfName, Vec<LocalId>)>,
    capture_meta: BTreeMap<usize, (crate::span::Span, Vec<CaptureMeta>)>,
    metadata: Vec<(crate::span::Span, Vec<CaptureMeta>)>,
    closures: BTreeMap<ClosureKey, ClosureEntries>,
    code: Vec<Code>,
    ctors: BTreeMap<CtorId, usize>,
    globals: BTreeMap<DefId, GlobalId>,
}

#[derive(Clone, Copy)]
enum SelfName {
    Global(GlobalId),
    Local(LocalId),
}

struct LoopCall {
    name: SelfName,
    // Compare the lexical slot as well as the LocalId to respect shadowing.
    self_slot: Option<usize>,
    // For a curried final entry, an unused earlier argument has no capture.
    arg_slots: Vec<Option<usize>>,
    temporaries: usize,
    seen: bool,
}
impl LoopCall {
    fn at_entry(
        name: SelfName,
        all_params: &[LocalId],
        captures: &[LocalId],
        arity: usize,
        slots: &Slots,
    ) -> Option<Self> {
        let self_slot = match name {
            // A curried local call can enter the direct body with its usual
            // ApplyN on the first iteration. Loop in that body thereafter.
            SelfName::Local(_) if arity != all_params.len() => return None,
            SelfName::Local(id) => Some(captures.iter().position(|&capture| capture == id)?),
            SelfName::Global(_) => None,
        };
        let arg_slots = if arity == all_params.len() {
            (captures.len()..slots.next).map(Some).collect()
        } else {
            // Only the innermost binder for a reused Core LocalId is visible.
            let mut seen = BTreeSet::new();
            let mut destinations: Vec<_> = all_params
                .iter()
                .rev()
                .map(|id| {
                    if seen.insert(*id) {
                        slots.bindings.get(id).copied()
                    } else {
                        None
                    }
                })
                .collect();
            destinations.reverse();
            destinations
        };
        Some(Self {
            name,
            self_slot,
            arg_slots,
            temporaries: slots.next,
            seen: false,
        })
    }
    fn instruction(&self, span: crate::span::Span) -> Instruction {
        let arity = self.arg_slots.len();
        let contiguous = self.arg_slots[0].filter(|&first| {
            self.arg_slots
                .iter()
                .copied()
                .eq((first..first + arity).map(Some))
        });
        let params = match contiguous {
            Some(first_slot) => LoopParams::Contiguous { first_slot, arity },
            None => LoopParams::Mapped {
                slots: self.arg_slots.clone(),
                temporaries: self.temporaries,
            },
        };
        Instruction::JumpLoop(Box::new(LoopJump {
            params,
            target: 0,
            span,
        }))
    }
}

/// Each lexical scope owns a contiguous suffix of the frame. Restoring a scope
/// makes its slots available to siblings, but never aliases a live outer local.
#[derive(Default)]
struct Slots {
    loop_call: Option<LoopCall>,
    bindings: BTreeMap<LocalId, usize>,
    arities: BTreeMap<usize, u16>,
    next: usize,
    peak: usize,
}
impl Slots {
    fn bind(&mut self, id: LocalId) -> (usize, Option<usize>) {
        let slot = self.next;
        self.next += 1;
        self.peak = self.peak.max(self.next);
        (slot, self.bindings.insert(id, slot))
    }
    fn restore(&mut self, id: LocalId, previous: Option<usize>) {
        self.next -= 1;
        self.arities.remove(&self.next);
        if let Some(slot) = previous {
            self.bindings.insert(id, slot);
        } else {
            self.bindings.remove(&id);
        }
    }
}
fn saturated_primitive(op: PrimId, site: InlineSite) -> Instruction {
    use Instruction as I;
    match op {
        PrimId::Add => I::AddInt(site),
        PrimId::Sub => I::SubInt(site),
        PrimId::Mul => I::MulInt(site),
        PrimId::Div => I::DivInt(site),
        PrimId::Mod => I::ModInt(site),
        PrimId::IntEq => I::EqInt(site),
        PrimId::IntLt => I::LtInt(site),
        PrimId::IntLe => I::LeInt(site),
        PrimId::IntGt => I::GtInt(site),
        PrimId::IntGe => I::GeInt(site),
        PrimId::Not => I::NotBool(site),
        PrimId::VecGet => I::VecGet(site),
        PrimId::VecLen => I::VecLen(site),
        PrimId::StrByteAt => I::StrByteAt(site),
        PrimId::StrByteLen => I::StrByteLen(site),
        _ => I::CallPrim {
            op,
            span: site.span,
            tail: site.tail,
        },
    }
}

// Application operands are collected from right to left. Only these two AST
// leaves can enter the fusion, so it never straddles a branch destination.
fn local_int_const(
    instruction: &Instruction,
    args: &[&CoreExpr],
    slots: &Slots,
) -> Option<Instruction> {
    use Instruction as I;
    let [CoreExpr::Lit {
        val: Literal::Int(rhs),
        ..
    }, CoreExpr::Local { id, .. }] = args
    else {
        return None;
    };
    let (op, site) = match instruction {
        I::AddInt(site) => (IntConstOp::Add, site),
        I::SubInt(site) => (IntConstOp::Sub, site),
        I::MulInt(site) => (IntConstOp::Mul, site),
        I::DivInt(site) => (IntConstOp::Div, site),
        I::ModInt(site) => (IntConstOp::Mod, site),
        I::EqInt(site) => (IntConstOp::Eq, site),
        _ => return None,
    };
    (!site.tail).then(|| I::LocalIntConst {
        slot: slots.bindings[id],
        rhs: *rhs,
        op,
        span: site.span,
    })
}

impl Compiler {
    fn record_loop(&mut self, lambda: &CoreExpr, name: SelfName) {
        let (params, body) = lambda_chain(lambda);
        if !params.is_empty() {
            self.loop_bodies
                .push((body as *const CoreExpr as usize, name, params));
        }
    }
    fn definition(&mut self, def: &CoreDef) -> usize {
        if def
            .deps
            .iter()
            .any(|dep| matches!(dep, DepRef::Def { id, .. } if *id == def.id))
        {
            self.record_loop(&def.body, SelfName::Global(self.globals[&def.id]));
        }
        let start = self.code.len();
        let initializer = self.function(&def.body, &[], None);
        self.loop_bodies.clear();
        for code in &mut self.code[start..] {
            if let Some(entry) = &mut code.loop_entry {
                entry.initializer = initializer;
            }
        }
        initializer
    }
    fn function(&mut self, e: &CoreExpr, captures: &[LocalId], param: Option<LocalId>) -> usize {
        self.entry(
            e,
            captures,
            &param.into_iter().collect::<Vec<_>>(),
            &BTreeMap::new(),
        )
    }
    fn entry(
        &mut self,
        e: &CoreExpr,
        captures: &[LocalId],
        params: &[LocalId],
        arities: &BTreeMap<LocalId, u16>,
    ) -> usize {
        let mut slots = Slots::default();
        for id in captures {
            let (slot, _) = slots.bind(*id);
            if let Some(arity) = arities.get(id) {
                slots.arities.insert(slot, *arity);
            }
        }
        for id in params {
            slots.bind(*id);
        }
        slots.loop_call = self
            .loop_bodies
            .last()
            .filter(|(body, _, _)| *body == e as *const CoreExpr as usize)
            .and_then(|(_, name, all_params)| {
                LoopCall::at_entry(*name, all_params, captures, params.len(), &slots)
            });
        let mut ins = vec![];
        self.expr(e, true, &mut ins, &mut slots);
        ins.push(Instruction::Return);
        let loop_entry = match slots.loop_call {
            Some(LoopCall {
                name: SelfName::Global(global),
                seen: true,
                ..
            }) => Some(Box::new(LoopEntry {
                global,
                initializer: 0,
            })),
            _ => None,
        };
        let id = self.code.len();
        self.metadata.push((crate::span::Span::default(), vec![]));
        self.code.push(Code {
            arity: params.len(),
            instructions: ins,
            locals: slots.peak,
            loop_entry,
        });
        id
    }
    fn closure(
        &mut self,
        e: &CoreExpr,
        slots: &Slots,
        direct: bool,
    ) -> (usize, Option<(u16, usize)>, Vec<usize>) {
        let CoreExpr::Lam { param, body, .. } = e else {
            unreachable!()
        };
        let free: Vec<_> = free(e).into_iter().collect();
        let captures = free.iter().map(|id| slots.bindings[id]).collect();
        let arities: BTreeMap<_, _> = free
            .iter()
            .filter_map(|id| {
                slots
                    .arities
                    .get(&slots.bindings[id])
                    .map(|arity| (*id, *arity))
            })
            .collect();
        let key = (
            e as *const CoreExpr as usize,
            arities.iter().map(|(id, arity)| (*id, *arity)).collect(),
            direct,
        );
        if let Some((code, multi)) = self.closures.get(&key) {
            return (*code, *multi, captures);
        }
        let code = self.entry(body, &free, &[*param], &arities);
        let multi = if direct {
            let (params, body) = lambda_chain(e);
            u16::try_from(params.len())
                .ok()
                .filter(|arity| *arity >= 2)
                .map(|arity| (arity, self.entry(body, &free, &params, &arities)))
        } else {
            None
        };
        if let Some(meta) = self.capture_meta.get(&(e as *const CoreExpr as usize)) {
            self.metadata[code] = meta.clone();
            if let Some((_, direct_code)) = multi {
                self.metadata[direct_code] = meta.clone();
            }
        }
        self.closures.insert(key, (code, multi));
        (code, multi, captures)
    }
    // Charge each elided global load and each intermediate Apply, Closure,
    // Return at its original position. A later argument can trap before the
    // jump; a subsequent evaluation can observe the cancellation poll phase.
    fn named_loop_args(
        &mut self,
        e: &CoreExpr,
        last: bool,
        o: &mut Vec<Instruction>,
        slots: &mut Slots,
    ) {
        match e {
            CoreExpr::Global { id, span, .. } => {
                o.push(Instruction::SelfGlobal(self.globals[id], *span))
            }
            CoreExpr::App { func, arg, span } => {
                self.named_loop_args(func, false, o, slots);
                self.expr(arg, false, o, slots);
                if !last {
                    o.push(Instruction::SelfApply(*span));
                }
            }
            _ => unreachable!("verified named self-call"),
        }
    }
    fn expr(&mut self, e: &CoreExpr, tail: bool, o: &mut Vec<Instruction>, slots: &mut Slots) {
        use CoreExpr::*;
        use Instruction as I;
        match e {
            Lit { val, .. } => o.push(I::Literal(val.clone())),
            Local { id, .. } => o.push(I::Local(slots.bindings[id])),
            Global { id, span, .. } => o.push(I::Global(self.globals[id], *span)),
            Ctor { id, .. } => o.push(I::Ctor(*id, self.ctors[id])),
            Prim { op, .. } => o.push(I::Prim(PrimId::from_op(op).expect("verified primitive"))),
            Lam { .. } => {
                let (code, multi, captures) = self.closure(e, slots, false);
                o.push(I::Closure {
                    code,
                    multi,
                    captures,
                })
            }
            App { func, arg, span } => {
                let mut head = e;
                let mut args = vec![];
                while let App { func, arg, .. } = head {
                    args.push(arg.as_ref());
                    head = func;
                }
                if let Some(call) = &mut slots.loop_call {
                    let same = match (call.name, head) {
                        (SelfName::Global(expected), Global { id, .. }) => {
                            self.globals[id] == expected
                        }
                        (SelfName::Local(expected), Local { id, .. }) => {
                            *id == expected && slots.bindings.get(id) == call.self_slot.as_ref()
                        }
                        _ => false,
                    };
                    if tail && same && args.len() == call.arg_slots.len() {
                        call.seen = true;
                        let jump = call.instruction(*span);
                        if let Some(slot) = call.self_slot {
                            // Preserve the instruction boundary and GC root of
                            // the original Apply/ApplyN, even under fuel limits.
                            o.push(I::Local(slot));
                            for arg in args.into_iter().rev() {
                                self.expr(arg, false, o, slots);
                            }
                        } else {
                            self.named_loop_args(e, true, o, slots);
                        }
                        o.push(jump);
                        return;
                    }
                }
                // A local syntactic lambda chain has effect-free partial steps.
                // Globals retain generation dispatch and curried staging.
                let saturated = match head {
                    Prim { op, .. } => {
                        let op = PrimId::from_op(op).expect("verified primitive");
                        (op.arity() > 0 && args.len() == op.arity())
                            .then(|| saturated_primitive(op, InlineSite { span: *span, tail }))
                    }
                    Ctor { id, .. } if args.len() == self.ctors[id] => u16::try_from(args.len())
                        .ok()
                        .filter(|n| *n > 0)
                        .map(|n| I::MakeAdt(*id, n)),
                    Local { id, .. } => slots
                        .arities
                        .get(&slots.bindings[id])
                        .filter(|arity| usize::from(**arity) == args.len())
                        .map(|arity| I::ApplyN {
                            arity: *arity,
                            tail,
                            span: *span,
                        }),
                    _ => None,
                };
                if let Some(instruction) = saturated {
                    let fused = local_int_const(&instruction, &args, slots);
                    let start = o.len();
                    if matches!(instruction, I::ApplyN { .. }) {
                        self.expr(head, false, o, slots);
                    }
                    for arg in args.into_iter().rev() {
                        self.expr(arg, false, o, slots);
                    }
                    o.push(instruction);
                    if let Some(fused) = fused {
                        debug_assert_eq!(o.len() - start, 3);
                        o[start] = fused;
                    }
                } else {
                    self.expr(func, false, o, slots);
                    self.expr(arg, false, o, slots);
                    o.push(I::Apply { tail, span: *span });
                }
            }
            Let { id, rhs, body, .. } => {
                let arity = if matches!(rhs.as_ref(), Lam { .. }) {
                    let (code, multi, captures) = self.closure(rhs, slots, true);
                    let arity = multi.map(|(arity, _)| arity);
                    o.push(I::Closure {
                        code,
                        multi,
                        captures,
                    });
                    arity
                } else {
                    self.expr(rhs, false, o, slots);
                    None
                };
                let (slot, previous) = slots.bind(*id);
                if let Some(arity) = arity {
                    slots.arities.insert(slot, arity);
                }
                o.push(I::Bind(slot));
                self.expr(body, tail, o, slots);
                o.push(I::Unbind(vec![slot]));
                slots.restore(*id, previous);
            }
            LetRec { bindings, body, .. } => {
                let locals: Vec<_> = bindings.iter().map(|b| slots.bind(b.id)).collect();
                for (b, (slot, _)) in bindings.iter().zip(&locals) {
                    if let Ok(arity) = u16::try_from(lambda_chain(&b.rhs).0.len()) {
                        if arity >= 2 {
                            slots.arities.insert(*slot, arity);
                        }
                    }
                }
                let mut rs = vec![];
                for (b, (slot, _)) in bindings.iter().zip(&locals) {
                    if bindings.len() == 1 {
                        self.record_loop(&b.rhs, SelfName::Local(b.id));
                    }
                    let (code, multi, captures) = self.closure(&b.rhs, slots, true);
                    if bindings.len() == 1 {
                        self.loop_bodies.pop();
                    }
                    rs.push(RecBinding {
                        slot: *slot,
                        code,
                        multi,
                        captures,
                    });
                }
                o.push(I::Rec(rs));
                self.expr(body, tail, o, slots);
                o.push(I::Unbind(locals.iter().map(|(slot, _)| *slot).collect()));
                for (b, (_, previous)) in bindings.iter().zip(locals).rev() {
                    slots.restore(b.id, previous);
                }
            }
            If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                self.expr(cond, false, o, slots);
                let at = o.len();
                o.push(I::Return);
                let yes = o.len();
                self.expr(then_br, tail, o, slots);
                let j = o.len();
                o.push(I::Return);
                let no = o.len();
                self.expr(else_br, tail, o, slots);
                let end = o.len();
                o[at] = I::Branch { yes, no };
                o[j] = I::Jump(end)
            }
            VecLit { elems, .. } => {
                for e in elems {
                    self.expr(e, false, o, slots)
                }
                o.push(I::Vector(elems.len()))
            }
            Case {
                scrutinee,
                arms,
                default,
                ..
            } => {
                self.expr(scrutinee, false, o, slots);
                let at = o.len();
                o.push(I::Return);
                let mut tests = vec![];
                let mut jumps = vec![];
                for a in arms {
                    let mut locals = vec![];
                    let (test, body) = match a {
                        CoreCaseArm::Ctor {
                            ctor,
                            binders,
                            body,
                        } => {
                            for (id, _) in binders {
                                let (slot, previous) = slots.bind(*id);
                                locals.push((*id, slot, previous));
                            }
                            (
                                Test::Ctor(
                                    *ctor,
                                    locals.iter().map(|(_, slot, _)| *slot).collect(),
                                ),
                                body,
                            )
                        }
                        CoreCaseArm::Lit { lit, body } => (Test::Lit(lit.clone()), body),
                    };
                    tests.push((test, o.len()));
                    self.expr(body, tail, o, slots);
                    if !locals.is_empty() {
                        o.push(I::Unbind(locals.iter().map(|(_, slot, _)| *slot).collect()));
                    }
                    for (id, _, previous) in locals.into_iter().rev() {
                        slots.restore(id, previous);
                    }
                    jumps.push(o.len());
                    o.push(I::Return)
                }
                let d = default.as_ref().map(|e| {
                    let start = o.len();
                    self.expr(e, tail, o, slots);
                    start
                });
                let end = o.len();
                for j in jumps {
                    o[j] = I::Jump(end)
                }
                o[at] = I::Case {
                    arms: tests,
                    default: d,
                }
            }
        }
    }
}

fn lambda_chain(mut e: &CoreExpr) -> (Vec<LocalId>, &CoreExpr) {
    let mut params = vec![];
    while let CoreExpr::Lam { param, body, .. } = e {
        params.push(*param);
        e = body;
    }
    (params, e)
}

// Capture exactly lexical free locals; closures never retain unrelated bindings.
fn free(e: &CoreExpr) -> BTreeSet<LocalId> {
    use CoreExpr::*;
    let mut out = BTreeSet::new();
    match e {
        Local { id, .. } => {
            out.insert(*id);
        }
        Lam { param, body, .. } => {
            out = free(body);
            out.remove(param);
        }
        App { func, arg, .. } => {
            out = free(func);
            out.extend(free(arg));
        }
        Let { id, rhs, body, .. } => {
            out = free(body);
            out.remove(id);
            out.extend(free(rhs));
        }
        LetRec { bindings, body, .. } => {
            out = free(body);
            for b in bindings {
                out.extend(free(&b.rhs));
            }
            for b in bindings {
                out.remove(&b.id);
            }
        }
        If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            out = free(cond);
            out.extend(free(then_br));
            out.extend(free(else_br));
        }
        Case {
            scrutinee,
            arms,
            default,
            ..
        } => {
            out = free(scrutinee);
            for a in arms {
                let locals = match a {
                    CoreCaseArm::Ctor { binders, body, .. } => {
                        let mut x = free(body);
                        for (id, _) in binders {
                            x.remove(id);
                        }
                        x
                    }
                    CoreCaseArm::Lit { body, .. } => free(body),
                };
                out.extend(locals);
            }
            if let Some(d) = default {
                out.extend(free(d));
            }
        }
        VecLit { elems, .. } => {
            for e in elems {
                out.extend(free(e));
            }
        }
        Lit { .. } | Global { .. } | Ctor { .. } | Prim { .. } => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{span::Span, vm::prims::PrimOp};

    fn compiler() -> Compiler {
        Compiler {
            loop_bodies: vec![],
            code: vec![],
            closures: BTreeMap::new(),
            capture_meta: BTreeMap::new(),
            metadata: vec![],
            ctors: BTreeMap::new(),
            globals: BTreeMap::new(),
        }
    }
    fn span(start: u32) -> Span {
        Span {
            file_id: 0,
            start,
            end: start + 1,
        }
    }
    fn int(value: i64) -> CoreExpr {
        CoreExpr::Lit {
            val: Literal::Int(value),
            span: span(0),
        }
    }
    fn local(id: u32) -> CoreExpr {
        CoreExpr::Local {
            id: LocalId(id),
            ty_args: vec![],
            span: span(0),
        }
    }
    fn app(func: CoreExpr, arg: CoreExpr, start: u32) -> CoreExpr {
        CoreExpr::App {
            func: Box::new(func),
            arg: Box::new(arg),
            span: span(start),
        }
    }
    fn binding(id: u32, rhs: CoreExpr, body: CoreExpr) -> CoreExpr {
        CoreExpr::Let {
            id: LocalId(id),
            ty_params: vec![],
            val_ty: CoreType::Prim(PrimType::Int),
            rhs: Box::new(rhs),
            body: Box::new(body),
            span: span(0),
        }
    }

    #[test]
    fn sibling_scopes_reuse_slots_and_clear_them() {
        let mut compiler = compiler();
        let expression = CoreExpr::VecLit {
            elem_ty: CoreType::Prim(PrimType::Int),
            elems: vec![binding(8, int(1), local(8)), binding(8, int(2), local(8))],
            span: span(0),
        };
        let code = compiler.function(&expression, &[], None);
        assert_eq!(compiler.code[code].locals, 1);
        let instructions = &compiler.code[code].instructions;
        assert_eq!(
            instructions
                .iter()
                .filter(|i| matches!(i, Instruction::Bind(0)))
                .count(),
            2
        );
        assert_eq!(
            instructions
                .iter()
                .filter(|i| matches!(i, Instruction::Unbind(slots) if slots == &[0]))
                .count(),
            2
        );
    }

    #[test]
    fn captures_precede_parameter_and_exclude_unrelated_locals() {
        let mut compiler = compiler();
        let expression = binding(
            50,
            int(1),
            binding(
                60,
                int(2),
                CoreExpr::Lam {
                    param: LocalId(70),
                    param_ty: CoreType::Prim(PrimType::Int),
                    body: Box::new(binding(80, local(70), local(60))),
                    span: span(0),
                },
            ),
        );
        let outer = compiler.function(&expression, &[], None);
        let (inner, captures) = compiler.code[outer]
            .instructions
            .iter()
            .find_map(|i| {
                if let Instruction::Closure { code, captures, .. } = i {
                    Some((*code, captures))
                } else {
                    None
                }
            })
            .unwrap();
        assert_eq!(captures, &[1]);
        assert_eq!(compiler.code[inner].locals, 3);
        assert!(matches!(compiler.code[inner].instructions.as_slice(), [
            Instruction::Local(1), Instruction::Bind(2), Instruction::Local(0),
            Instruction::Unbind(slots), Instruction::Return,
        ] if slots == &[2]));
    }

    #[test]
    fn saturated_primitive_preserves_argument_order_and_outer_span() {
        let mut compiler = compiler();
        let primitive = CoreExpr::Prim {
            op: PrimOp("-".into()),
            ty_args: vec![],
            span: span(1),
        };
        let expression = app(app(primitive, int(12), 2), int(7), 3);
        let code = compiler.function(&expression, &[], None);
        assert!(matches!(compiler.code[code].instructions.as_slice(), [
            Instruction::Literal(Literal::Int(12)), Instruction::Literal(Literal::Int(7)),
            Instruction::SubInt(InlineSite { span: actual, tail: true }), Instruction::Return,
        ] if *actual == span(3)));
    }

    #[test]
    fn saturated_constructor_uses_direct_construction() {
        let mut compiler = compiler();
        let ctor = CtorId {
            ty: TypeId(42),
            tag: 0,
        };
        compiler.ctors.insert(ctor, 2);
        let expression = app(
            app(
                CoreExpr::Ctor {
                    id: ctor,
                    ty_args: vec![],
                    span: span(1),
                },
                int(12),
                2,
            ),
            int(7),
            3,
        );
        let code = compiler.function(&expression, &[], None);
        assert!(matches!(compiler.code[code].instructions.as_slice(), [
            Instruction::Literal(Literal::Int(12)), Instruction::Literal(Literal::Int(7)),
            Instruction::MakeAdt(actual, 2), Instruction::Return,
        ] if *actual == ctor));
    }

    fn lam(param: u32, body: CoreExpr) -> CoreExpr {
        CoreExpr::Lam {
            param: LocalId(param),
            param_ty: CoreType::Prim(PrimType::Int),
            body: Box::new(body),
            span: span(0),
        }
    }

    #[test]
    fn multi_entry_uses_minimal_captures_then_all_parameters() {
        let mut compiler = compiler();
        let expression = binding(
            50,
            int(1),
            binding(
                60,
                int(2),
                binding(
                    80,
                    lam(
                        70,
                        lam(
                            71,
                            CoreExpr::VecLit {
                                elem_ty: CoreType::Prim(PrimType::Int),
                                elems: vec![local(60), local(70), local(71)],
                                span: span(0),
                            },
                        ),
                    ),
                    app(app(local(80), int(3), 2), int(4), 3),
                ),
            ),
        );
        let outer = compiler.function(&expression, &[], None);
        let (unary, multi, captures) = compiler.code[outer]
            .instructions
            .iter()
            .find_map(|i| {
                if let Instruction::Closure {
                    code,
                    multi: Some((2, multi)),
                    captures,
                } = i
                {
                    Some((*code, *multi, captures))
                } else {
                    None
                }
            })
            .unwrap();
        assert_eq!(captures, &[1]);
        assert_eq!(compiler.code[unary].arity, 1);
        assert_eq!(compiler.code[multi].arity, 2);
        assert_eq!(compiler.code[multi].locals, 3);
        assert!(matches!(
            compiler.code[multi].instructions.as_slice(),
            [
                Instruction::Local(0),
                Instruction::Local(1),
                Instruction::Local(2),
                Instruction::Vector(3),
                Instruction::Return,
            ]
        ));
        assert!(compiler.code[outer].instructions.windows(4).any(|is| matches!(is, [
            Instruction::Local(2), Instruction::Literal(Literal::Int(3)),
            Instruction::Literal(Literal::Int(4)), Instruction::ApplyN { arity: 2, tail: true, span: actual },
        ] if *actual == span(3))));
    }

    #[test]
    fn local_arity_metadata_respects_shadowing_and_capture_scopes() {
        let mut compiler = compiler();
        let call = || app(app(local(10), int(1), 1), int(2), 2);
        let expression = binding(
            10,
            lam(20, lam(21, local(20))),
            CoreExpr::VecLit {
                elem_ty: CoreType::Prim(PrimType::Int),
                elems: vec![
                    binding(10, int(0), call()),
                    call(),
                    lam(10, call()),
                    lam(30, call()),
                ],
                span: span(0),
            },
        );
        let outer = compiler.function(&expression, &[], None);
        let instructions = &compiler.code[outer].instructions;
        assert_eq!(
            instructions
                .iter()
                .filter(|i| matches!(i, Instruction::ApplyN { .. }))
                .count(),
            1
        );
        assert_eq!(
            instructions
                .iter()
                .filter(|i| matches!(i, Instruction::Apply { .. }))
                .count(),
            2
        );
        let closures: Vec<_> = instructions
            .iter()
            .filter_map(|i| match i {
                Instruction::Closure {
                    code,
                    multi: None,
                    captures,
                } => Some((*code, captures)),
                _ => None,
            })
            .collect();
        assert_eq!(closures.len(), 2);
        let (shadowed, captures) = closures[0];
        assert!(captures.is_empty());
        assert!(!compiler.code[shadowed]
            .instructions
            .iter()
            .any(|i| matches!(i, Instruction::ApplyN { .. })));
        let (capturing, captures) = closures[1];
        assert_eq!(captures, &[0]);
        assert!(compiler.code[capturing]
            .instructions
            .iter()
            .any(|i| matches!(i, Instruction::ApplyN { arity: 2, .. })));
    }

    #[test]
    fn expression_between_lambda_stages_prevents_multi_specialization() {
        let mut compiler = compiler();
        let division = CoreExpr::Prim {
            op: PrimOp("/".into()),
            ty_args: vec![],
            span: span(0),
        };
        let rhs = lam(
            20,
            binding(
                21,
                app(app(division, int(1), 1), local(20), 2),
                lam(22, local(21)),
            ),
        );
        let expression = binding(10, rhs, app(app(local(10), int(0), 3), int(2), 4));
        let outer = compiler.function(&expression, &[], None);
        let instructions = &compiler.code[outer].instructions;
        assert!(instructions
            .iter()
            .any(|i| matches!(i, Instruction::Closure { multi: None, .. })));
        assert!(!instructions
            .iter()
            .any(|i| matches!(i, Instruction::ApplyN { .. })));
        assert!(instructions.windows(5).any(|is| matches!(is, [
            Instruction::Local(0), Instruction::Literal(Literal::Int(0)),
            Instruction::Apply { tail: false, span: first }, Instruction::Literal(Literal::Int(2)),
            Instruction::Apply { tail: true, span: second },
        ] if *first == span(3) && *second == span(4))));
    }

    #[test]
    fn nested_local_multi_entries_share_compiled_closure_code() {
        let mut compiler = compiler();
        let mut expression = int(0);
        for id in 0..12 {
            expression = binding(id, lam(100, lam(101, expression)), local(id));
        }
        compiler.function(&expression, &[], None);
        // Each binding adds a unary entry, its curried closure, and a direct
        // entry. Compiling a direct body must not duplicate nested entries.
        assert_eq!(compiler.code.len(), 12 * 3 + 1);
    }

    #[test]
    fn global_calls_keep_curried_application_staging() {
        let mut compiler = compiler();
        let id = DefId("test.f".into());
        compiler.globals.insert(id.clone(), GlobalId(0));
        let expression = app(
            app(
                CoreExpr::Global {
                    id,
                    ty_args: vec![],
                    span: span(1),
                },
                int(12),
                2,
            ),
            int(7),
            3,
        );
        let code = compiler.function(&expression, &[], None);
        assert!(matches!(compiler.code[code].instructions.as_slice(), [
            Instruction::Global(GlobalId(0), _), Instruction::Literal(Literal::Int(12)),
            Instruction::Apply { tail: false, span: first }, Instruction::Literal(Literal::Int(7)),
            Instruction::Apply { tail: true, span: second }, Instruction::Return,
        ] if *first == span(2) && *second == span(3)));
    }

    fn source_program(source: &str) -> Program {
        let resolved = crate::resolve::resolve_source(source).unwrap();
        compile(&crate::types::infer::infer(&resolved).unwrap()).unwrap()
    }

    #[test]
    fn saturated_named_and_lexical_loops_reuse_their_parameter_slots() {
        let program = source_program(
            r#"(module loops)
            (define (one n) (if (int= n 0) 10 (one (- n 1))))
            (define (two n acc) (if (int= n 0) acc (two (- n 1) (+ acc 2))))
            (define (lexical offset)
              (define (down n) (if (int= n 0) offset (down (- n 1))))
              (define (sum n acc) (if (int= n 0) acc (sum (- n 1) (+ acc offset))))
              (+ (down 5) (sum 7 1)))
            (define (main args) (+ (one 10) (+ (two 8 3) (lexical 5))))"#,
        );
        for (name, arity) in [("one", 1), ("two", 2)] {
            let global = program.generation.definitions[&DefId(format!("loops.{name}"))];
            let chunk = program
                .code
                .iter()
                .find(|code| {
                    code.loop_entry
                        .as_ref()
                        .is_some_and(|entry| entry.global == global)
                })
                .unwrap();
            let entry = chunk.loop_entry.as_ref().unwrap();
            assert_eq!(
                entry.initializer,
                program.generation.code[global.0 as usize]
            );
            assert!(chunk
                .instructions
                .iter()
                .any(|i| matches!(i, Instruction::SelfGlobal(id, _) if *id == global)));
            assert_eq!(
                chunk
                    .instructions
                    .iter()
                    .filter(|i| matches!(i, Instruction::SelfApply(_)))
                    .count(),
                arity - 1
            );
            assert!(chunk.instructions.iter().any(|i| matches!(i, Instruction::JumpLoop(jump)
                if jump.target == 0
                && matches!(jump.params, LoopParams::Contiguous { first_slot: 0, arity: n } if n == arity))));
        }
        for arity in [1, 2] {
            let (binding, chunk) = program
                .code
                .iter()
                .flat_map(|code| &code.instructions)
                .filter_map(|i| {
                    if let Instruction::Rec(bs) = i {
                        Some(bs)
                    } else {
                        None
                    }
                })
                .flatten()
                .find_map(|b| {
                    let code = &program.code[b.multi.map_or(b.code, |(_, multi)| multi)];
                    (code.arity == arity).then_some((b, code))
                })
                .unwrap();
            assert!(chunk.instructions.iter().any(|i| matches!(i, Instruction::JumpLoop(jump)
                if jump.target == 0 &&
                matches!(jump.params, LoopParams::Contiguous { first_slot, arity: n } if n == arity && first_slot == binding.captures.len()))));
        }
        let mut vm = crate::vm::vm::Vm::new(program);
        assert_eq!(vm.run(&DefId("loops.main".into()), &[]).unwrap(), 70);
    }

    #[test]
    fn unused_curried_parameter_is_evaluated_and_has_no_capture_slot() {
        let source = r#"(module sparse)
            (define (loop unused n) (if (int= n 0) 7 (loop (/ 4 (- n 1)) (- n 1))))
            (define (main args) (loop 99 5))"#;
        let program = source_program(source);
        assert!(program.code.iter().flat_map(|code| &code.instructions).any(|i|
            matches!(i, Instruction::JumpLoop(jump) if
                matches!(&jump.params, LoopParams::Mapped { slots, temporaries: 1 } if slots == &[None, Some(0)]))));
        let mut vm = crate::vm::vm::Vm::new(program);
        let err = vm.run(&DefId("sparse.main".into()), &[]).unwrap_err();
        assert_eq!(err.message, "division by zero");
        let start = source.find("(/ 4 (- n 1))").unwrap();
        assert_eq!(err.span, Span::new(0, start, start + "(/ 4 (- n 1))".len()));
    }

    #[test]
    fn trapping_arguments_preserve_the_next_evaluations_cancellation_phase() {
        use crate::vm::{heap::Value, vm::Vm};
        use std::sync::{atomic::AtomicBool, Arc};
        let source = r#"(module budget)
            (define (f n acc) (if (int= n 0) acc (f (- n 1) (/ 4 (- n 1)))))
            (define (spin n) (spin (+ n 1)))
            (define (main args) (f 5 0))"#;
        let program = source_program(source);
        let mut polls = vec![];
        for fuel in [None, Some(10_000)] {
            let mut vm = Vm::new(program.clone());
            vm.fuel = fuel;
            let trap = vm.run(&DefId("budget.main".into()), &[]).unwrap_err();
            let expr = "(/ 4 (- n 1))";
            let start = source.find(expr).unwrap();
            assert_eq!(trap.message, "division by zero");
            assert_eq!(trap.span, Span::new(0, start, start + expr.len()));
            vm.cancel = Some(Arc::new(AtomicBool::new(true)));
            vm.fuel = Some(2048);
            let spin = vm.global(&DefId("budget.spin".into())).unwrap();
            let trap = vm.call(spin, Value::Int(0)).unwrap_err();
            assert_eq!(trap.message, "execution interrupted");
            let start = source.find("(spin (+ n 1))").unwrap() + 1;
            assert_eq!(trap.span, Span::new(0, start, start + "spin".len()));
            polls.push(vm.fuel);
        }
        assert_eq!(polls[0], polls[1]);
    }
}

/// Compile one definition of a verified program into a reclaimable arena.
/// Global IDs belong to the caller's immutable generation registry.
pub fn compile_live(
    program: &CoreProgram,
    def: &CoreDef,
    revision: RevisionId,
    def_id: Option<DefId>,
    generation: &GenTable,
    store: &mut CodeStore,
) -> Result<(CodeId, Vec<CodeId>)> {
    crate::core::verify::verify(program)?;
    if !program.defs.contains(def) {
        return Err(crate::diag::Diagnostic::new(
            def.span,
            "live definition is not in verified program",
        ));
    }
    compile_live_verified(program, def, revision, def_id, generation, store)
}

/// Internal publication path: the caller must have independently verified the
/// entire unchanged `program`, and `def` must be one of its definitions. Keeping
/// this boundary crate-private lets LiveSession verify once per atomic candidate
/// instead of once per compiled definition. Public callers use `compile_live`.
pub(crate) fn compile_live_verified(
    program: &CoreProgram,
    def: &CoreDef,
    revision: RevisionId,
    def_id: Option<DefId>,
    generation: &GenTable,
    store: &mut CodeStore,
) -> Result<(CodeId, Vec<CodeId>)> {
    for dependency in &def.deps {
        if let DepRef::Def { id, .. } = dependency {
            if !generation.definitions.contains_key(id) {
                return Err(crate::diag::Diagnostic::new(
                    def.span,
                    format!("missing live global {}", id.0),
                ));
            }
        }
    }
    let mut compiler = Compiler {
        loop_bodies: vec![],
        closures: BTreeMap::new(),
        capture_meta: BTreeMap::new(),
        metadata: vec![],
        code: vec![],
        ctors: program
            .types
            .iter()
            .flat_map(|t| t.ctors.iter().map(|c| (c.id, c.fields.len())))
            .collect(),
        globals: generation.definitions.clone(),
    };
    capture_metadata(&def.body, &mut BTreeMap::new(), &mut compiler.capture_meta);
    let entry = compiler.definition(def);
    compiler.metadata[entry] = (def.span, vec![]);
    // Allocate all IDs before rewriting cross-chunk references, including reused slots.
    let ids: Vec<_> = compiler
        .metadata
        .iter()
        .map(|(span, captures)| {
            store.alloc(CodeChunk {
                code: std::sync::Arc::new(Code::default()),
                meta: CodeMeta {
                    revision,
                    def_id: def_id.clone(),
                    span: *span,
                    captures: captures.clone(),
                },
            })
        })
        .collect();
    for (index, mut code) in compiler.code.into_iter().enumerate() {
        if let Some(entry) = &mut code.loop_entry {
            entry.initializer = ids[entry.initializer].0 as usize;
        }
        for instruction in &mut code.instructions {
            match instruction {
                Instruction::Closure { code, multi, .. } => {
                    *code = ids[*code].0 as usize;
                    if let Some((_, code)) = multi {
                        *code = ids[*code].0 as usize;
                    }
                }
                Instruction::Rec(bindings) => {
                    for binding in bindings {
                        binding.code = ids[binding.code].0 as usize;
                        if let Some((_, code)) = &mut binding.multi {
                            *code = ids[*code].0 as usize;
                        }
                    }
                }
                _ => {}
            }
        }
        store.replace_code(ids[index], code);
    }
    Ok((ids[entry], ids))
}

// The lexical environment is threaded once through the tree. Core permits
// LocalId reuse in disjoint scopes, so restore bindings rather than gathering a
// definition-wide LocalId map (which would silently mislabel captured slots).
fn capture_metadata(
    expr: &CoreExpr,
    locals: &mut BTreeMap<LocalId, CoreType>,
    output: &mut BTreeMap<usize, (crate::span::Span, Vec<CaptureMeta>)>,
) {
    fn restore(locals: &mut BTreeMap<LocalId, CoreType>, id: LocalId, previous: Option<CoreType>) {
        if let Some(ty) = previous {
            locals.insert(id, ty);
        } else {
            locals.remove(&id);
        }
    }
    use CoreExpr::*;
    match expr {
        Lam {
            param,
            param_ty,
            body,
            span,
        } => {
            let captures = free(expr)
                .into_iter()
                .enumerate()
                .map(|(index, id)| CaptureMeta {
                    name: format!("$cap{index}"),
                    ty: locals[&id].clone(),
                })
                .collect();
            output.insert(expr as *const CoreExpr as usize, (*span, captures));
            let previous = locals.insert(*param, param_ty.clone());
            capture_metadata(body, locals, output);
            restore(locals, *param, previous);
        }
        Let {
            id,
            val_ty,
            rhs,
            body,
            ..
        } => {
            capture_metadata(rhs, locals, output);
            let previous = locals.insert(*id, val_ty.clone());
            capture_metadata(body, locals, output);
            restore(locals, *id, previous);
        }
        LetRec { bindings, body, .. } => {
            let previous: Vec<_> = bindings
                .iter()
                .map(|b| (b.id, locals.insert(b.id, b.ty.clone())))
                .collect();
            for binding in bindings {
                capture_metadata(&binding.rhs, locals, output);
            }
            capture_metadata(body, locals, output);
            for (id, previous) in previous.into_iter().rev() {
                restore(locals, id, previous);
            }
        }
        App { func, arg, .. } => {
            capture_metadata(func, locals, output);
            capture_metadata(arg, locals, output);
        }
        If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            for e in [cond, then_br, else_br] {
                capture_metadata(e, locals, output);
            }
        }
        VecLit { elems, .. } => {
            for e in elems {
                capture_metadata(e, locals, output);
            }
        }
        Case {
            scrutinee,
            arms,
            default,
            ..
        } => {
            capture_metadata(scrutinee, locals, output);
            for arm in arms {
                match arm {
                    CoreCaseArm::Ctor { binders, body, .. } => {
                        let previous: Vec<_> = binders
                            .iter()
                            .map(|(id, ty)| (*id, locals.insert(*id, ty.clone())))
                            .collect();
                        capture_metadata(body, locals, output);
                        for (id, previous) in previous.into_iter().rev() {
                            restore(locals, id, previous);
                        }
                    }
                    CoreCaseArm::Lit { body, .. } => capture_metadata(body, locals, output),
                }
            }
            if let Some(e) = default {
                capture_metadata(e, locals, output);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod live_capture_tests {
    use super::*;

    #[test]
    fn retained_partial_dispatches_its_named_recursion_in_the_call_generation() {
        use crate::vm::{heap::Value, vm::Vm};
        use std::sync::Arc;
        let old =
            "(module pinned) (define (loop n acc) (if (int= n 0) acc (loop (- n 1) (+ acc 2))))";
        // Same curried signature, but the new first stage has observable work.
        let new =
            "(module pinned) (define (loop n) (let [base (+ n 100)] (fn [acc] (+ base acc))))";
        let id = DefId("pinned.loop".into());
        let global = GlobalId(0);
        let mut generation = GenTable {
            names: vec![id.clone()],
            definitions: BTreeMap::from([(id.clone(), global)]),
            code: vec![0],
        };
        let mut store = CodeStore::default();
        let mut publish = |source: &str, revision, gen_table: &mut GenTable| {
            let r = crate::resolve::resolve_source(source).unwrap();
            let core = crate::types::infer::infer(&r).unwrap();
            let def = core.defs.iter().find(|d| d.id == id).unwrap();
            let (entry, _) = compile_live(
                &core,
                def,
                RevisionId(revision),
                Some(id.clone()),
                gen_table,
                &mut store,
            )
            .unwrap();
            gen_table.code[global.0 as usize] = entry.0 as usize;
            store.clone()
        };
        let first = publish(old, 1, &mut generation);
        let mut vm = Vm::new_live(first.clone(), Arc::new(generation.clone()));
        vm.install_live(
            first,
            Arc::new(generation.clone()),
            BTreeSet::from([id.clone()]),
        );
        vm.initialize_def(&id).unwrap();
        let named = vm.global(&id).unwrap();
        let partial = vm.call(named, Value::Int(2)).unwrap();
        assert_eq!(vm.call(partial, Value::Int(10)).unwrap(), Value::Int(14));
        vm.set_live_roots(vec![partial]);
        let second = publish(new, 2, &mut generation);
        vm.install_live(second, Arc::new(generation), BTreeSet::from([id.clone()]));
        vm.clear_global(global);
        vm.initialize_def(&id).unwrap();
        // The old body first supplies (1, 12) to the newly installed loop.
        assert_eq!(vm.call(partial, Value::Int(10)).unwrap(), Value::Int(113));
    }

    #[test]
    fn public_live_compilation_verifies_before_allocating() {
        let span = crate::span::Span::new(2, 10, 20);
        let def = CoreDef {
            id: DefId("invalid.value".into()),
            scheme: TypeScheme::mono(CoreType::Prim(PrimType::Int)),
            body: CoreExpr::Lit {
                val: Literal::Bool(true),
                span,
            },
            deps: vec![],
            span,
        };
        let core = CoreProgram {
            types: vec![],
            defs: vec![def.clone()],
        };
        let mut store = CodeStore::default();
        let error = compile_live(
            &core,
            &def,
            RevisionId(1),
            None,
            &GenTable::default(),
            &mut store,
        )
        .unwrap_err();
        assert!(
            error.message.contains("Core type mismatch"),
            "{}",
            error.message
        );
        assert_eq!(error.span, span);
        assert_eq!(store.live(), 0);
    }
    #[test]
    fn live_capture_types_match_the_runtime_environment() {
        let resolved = crate::resolve::resolve_source(
            "(module captures) (define value (let [number 42 text \"ok\"] (fn [ignored] (Pair number text))))",
        ).unwrap();
        let core = crate::types::infer::infer(&resolved).unwrap();
        let def = core
            .defs
            .iter()
            .find(|d| d.id.0 == "captures.value")
            .unwrap();
        let mut generation = GenTable::default();
        generation.definitions.insert(def.id.clone(), GlobalId(0));
        generation.names.push(def.id.clone());
        generation.code.push(0);
        let mut store = CodeStore::default();
        let (entry, ids) = compile_live(
            &core,
            def,
            RevisionId(4),
            Some(def.id.clone()),
            &generation,
            &mut store,
        )
        .unwrap();
        generation.code[0] = entry.0 as usize;
        let mut vm = crate::vm::vm::Vm::new_live(store, std::sync::Arc::new(generation));
        vm.initialize_def(&def.id).unwrap();
        let crate::vm::heap::Value::Heap(id) = vm.global(&def.id).unwrap() else {
            panic!("expected closure")
        };
        let crate::vm::heap::Object::Closure { code, env, .. } = vm.heap.get(id) else {
            panic!("expected closure")
        };
        let meta = &vm.code_store.get(CodeId(*code as u32)).meta;
        assert!(ids.contains(&CodeId(*code as u32)));
        assert_eq!(meta.captures.len(), env.len());
        assert_eq!(
            meta.captures
                .iter()
                .map(|c| c.ty.clone())
                .collect::<Vec<_>>(),
            [
                CoreType::Prim(PrimType::Int),
                CoreType::Prim(PrimType::String)
            ]
        );
        assert_eq!(env[0], crate::vm::heap::Value::Int(42));
        let crate::vm::heap::Value::Heap(text) = env[1] else {
            panic!("expected captured string")
        };
        assert!(matches!(vm.heap.get(text), crate::vm::heap::Object::String(s) if s == "ok"));
    }
}
