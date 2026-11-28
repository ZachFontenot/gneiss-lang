use super::bytecode::*;
use crate::{core::ir::*, diag::Result};
use std::collections::{BTreeMap, BTreeSet};
pub fn compile(program: &CoreProgram) -> Result<Program> {
    crate::core::verify::verify(program)?;
    let mut c = Compiler {
        code: vec![],
        ctors: program
            .types
            .iter()
            .flat_map(|t| t.ctors.iter().map(|c| (c.id, c.fields.len())))
            .collect(),
    };
    let mut generation = GenTable::default();
    let mut functions = BTreeSet::new();
    for d in &program.defs {
        let code = c.function(&d.body);
        generation.definitions.insert(d.id.clone(), code);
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
struct Compiler {
    code: Vec<Code>,
    ctors: BTreeMap<CtorId, usize>,
}
impl Compiler {
    fn function(&mut self, e: &CoreExpr) -> usize {
        let mut ins = vec![];
        self.expr(e, true, &mut ins);
        ins.push(Instruction::Return);
        let id = self.code.len();
        self.code.push(Code { instructions: ins });
        id
    }
    fn expr(&mut self, e: &CoreExpr, tail: bool, o: &mut Vec<Instruction>) {
        use CoreExpr::*;
        use Instruction as I;
        match e {
            Lit { val, .. } => o.push(I::Literal(val.clone())),
            Local { id, .. } => o.push(I::Local(*id)),
            Global { id, .. } => o.push(I::Global(id.clone())),
            Ctor { id, .. } => o.push(I::Ctor(*id, self.ctors[id])),
            Prim { op, .. } => o.push(I::Prim(op.clone())),
            Lam { param, body, .. } => {
                let code = self.function(body);
                o.push(I::Closure {
                    code,
                    param: *param,
                    captures: free(e).into_iter().collect(),
                })
            }
            App { func, arg, span } => {
                self.expr(func, false, o);
                self.expr(arg, false, o);
                o.push(I::Apply { tail, span: *span })
            }
            Let { id, rhs, body, .. } => {
                self.expr(rhs, false, o);
                o.push(I::Bind(*id));
                self.expr(body, tail, o);
                o.push(I::Unbind(vec![*id]));
            }
            LetRec { bindings, body, .. } => {
                let mut rs = vec![];
                for b in bindings {
                    if let Lam { param, body, .. } = &b.rhs {
                        rs.push((
                            b.id,
                            self.function(body),
                            *param,
                            free(&b.rhs).into_iter().collect(),
                        ))
                    }
                }
                o.push(I::Rec(rs));
                self.expr(body, tail, o);
                o.push(I::Unbind(bindings.iter().map(|b| b.id).collect()))
            }
            If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                self.expr(cond, false, o);
                let at = o.len();
                o.push(I::Return);
                let yes = o.len();
                self.expr(then_br, tail, o);
                let j = o.len();
                o.push(I::Return);
                let no = o.len();
                self.expr(else_br, tail, o);
                let end = o.len();
                o[at] = I::Branch { yes, no };
                o[j] = I::Jump(end)
            }
            VecLit { elems, .. } => {
                for e in elems {
                    self.expr(e, false, o)
                }
                o.push(I::Vector(elems.len()))
            }
            Case {
                scrutinee,
                arms,
                default,
                ..
            } => {
                self.expr(scrutinee, false, o);
                let at = o.len();
                o.push(I::Return);
                let mut tests = vec![];
                let mut jumps = vec![];
                for a in arms {
                    let (test, body) = match a {
                        CoreCaseArm::Ctor {
                            ctor,
                            binders,
                            body,
                        } => (
                            Test::Ctor(*ctor, binders.iter().map(|(id, _)| *id).collect()),
                            body,
                        ),
                        CoreCaseArm::Lit { lit, body } => (Test::Lit(lit.clone()), body),
                    };
                    tests.push((test, o.len()));
                    self.expr(body, tail, o);
                    if let CoreCaseArm::Ctor { binders, .. } = a {
                        o.push(I::Unbind(binders.iter().map(|(id, _)| *id).collect()));
                    }
                    jumps.push(o.len());
                    o.push(I::Return)
                }
                let d = default.as_ref().map(|e| {
                    let start = o.len();
                    self.expr(e, tail, o);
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
