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
        code: vec![],
        closures: BTreeMap::new(),
        ctors: program
            .types
            .iter()
            .flat_map(|t| t.ctors.iter().map(|c| (c.id, c.fields.len())))
            .collect(),
    };
    let mut functions = BTreeSet::new();
    for d in &program.defs {
        let code = c.function(&d.body, &[], None);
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
    closures: BTreeMap<ClosureKey, ClosureEntries>,
    code: Vec<Code>,
    ctors: BTreeMap<CtorId, usize>,
    globals: BTreeMap<DefId, GlobalId>,
}

/// Each lexical scope owns a contiguous suffix of the frame. Restoring a scope
/// makes its slots available to siblings, but never aliases a live outer local.
#[derive(Default)]
struct Slots {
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
impl Compiler {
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
        let mut ins = vec![];
        self.expr(e, true, &mut ins, &mut slots);
        ins.push(Instruction::Return);
        let id = self.code.len();
        self.code.push(Code {
            arity: params.len(),
            instructions: ins,
            locals: slots.peak,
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
        self.closures.insert(key, (code, multi));
        (code, multi, captures)
    }
    fn expr(&mut self, e: &CoreExpr, tail: bool, o: &mut Vec<Instruction>, slots: &mut Slots) {
        use CoreExpr::*;
        use Instruction as I;
        match e {
            Lit { val, .. } => o.push(I::Literal(val.clone())),
            Local { id, .. } => o.push(I::Local(slots.bindings[id])),
            Global { id, .. } => o.push(I::Global(self.globals[id])),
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
                // A local syntactic lambda chain has effect-free partial steps.
                // Globals retain generation dispatch and curried staging.
                let saturated = match head {
                    Prim { op, .. } => {
                        let op = PrimId::from_op(op).expect("verified primitive");
                        (op.arity() > 0 && args.len() == op.arity()).then_some(I::CallPrim {
                            op,
                            span: *span,
                            tail,
                        })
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
                    if matches!(instruction, I::ApplyN { .. }) {
                        self.expr(head, false, o, slots);
                    }
                    for arg in args.into_iter().rev() {
                        self.expr(arg, false, o, slots);
                    }
                    o.push(instruction);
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
                    let (code, multi, captures) = self.closure(&b.rhs, slots, true);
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
            code: vec![],
            closures: BTreeMap::new(),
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
            Instruction::CallPrim { op, span: actual, tail: true }, Instruction::Return,
        ] if *op == PrimId::from_op(&PrimOp("-".into())).unwrap() && *actual == span(3)));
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
            Instruction::Global(GlobalId(0)), Instruction::Literal(Literal::Int(12)),
            Instruction::Apply { tail: false, span: first }, Instruction::Literal(Literal::Int(7)),
            Instruction::Apply { tail: true, span: second }, Instruction::Return,
        ] if *first == span(2) && *second == span(3)));
    }
}
