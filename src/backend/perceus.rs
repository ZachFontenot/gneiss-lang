//! Ownership for verified, alpha-renamed ANF. A fallible operation takes
//! ownership *before* testing for failure. Its landing pad owns exactly the
//! surviving caller roots, including loans but never the missing result.
//! Return and Join yield one owner. Dynamic application owns both the PAP
//! and arguments; PAP targets consume every slot, including SharedEnv.
//! Tagged operations skip immediates and immortal cells at runtime (even
//! `Int` may box). SharedEnv retains/releases use the untagged handle ABI.
#![forbid(unsafe_code)]

use super::{lir::*, verify::verify_lir};
use crate::{
    core::ir::{CtorId, TypeId},
    diag::{Diagnostic, Result},
    span::{FileId, Span},
    vm::prims::PrimId,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};
use ParamMode::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamMode {
    Owned,
    Borrowed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerceusParam {
    pub var: LirVar,
    pub ty: LirType,
    pub is_env: bool,
    pub mode: ParamMode,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerceusProgram {
    pub types: BTreeMap<TypeId, TypeLayout>,
    pub functions: Vec<PerceusFn>,
    pub globals: Vec<LirGlobal>,
    pub init_order: Vec<LirGlobalId>,
    pub spans: Vec<Span>,
    pub files: BTreeMap<FileId, PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerceusFn {
    pub params: Vec<PerceusParam>,
    pub result_ty: LirType,
    pub body: PerceusExpr,
    pub span: SpanId,
    pub use_call_span: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PerceusOp {
    /// All results are owned. Alias moves; ProjectEnv and LoadGlobal retain.
    Lir(LirOp),
    /// Consume a Reset token in the same infallible region. A null token means
    /// allocate fresh; a non-null token supplies storage for all fields.
    Reuse {
        token: LirVar,
        ctor: CtorId,
        fields: Vec<LirVar>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PerceusExpr {
    Inc {
        var: LirVar,
        count: u32,
        body: Box<Self>,
    },
    Dec {
        var: LirVar,
        body: Box<Self>,
    },
    /// Environment handles are not tagged scalars. A local SharedEnv owns a
    /// root; a hidden parameter may borrow one. PAPs own their captures.
    RetainEnv {
        var: LirVar,
        count: u32,
        body: Box<Self>,
    },
    ReleaseEnv {
        var: LirVar,
        body: Box<Self>,
    },
    /// Consume the shell. Only rc == 1 reserves the cell, dropping any
    /// remaining fields. Otherwise release normally and yield a null token.
    Reset {
        token: LirVar,
        scrutinee: LirVar,
        size_class: u16,
        body: Box<Self>,
    },
    DropToken {
        token: LirVar,
        body: Box<Self>,
    },
    Let {
        var: LirVar,
        ty: LirType,
        op: PerceusOp,
        /// On TRAP_SENTINEL, release each root once and propagate the trap.
        /// Always empty for operations that cannot trap.
        trap_drops: Vec<LirVar>,
        body: Box<Self>,
    },
    Join {
        var: LirVar,
        ty: LirType,
        value: Box<Self>,
        body: Box<Self>,
    },
    If {
        cond: LirVar,
        then_br: Box<Self>,
        else_br: Box<Self>,
        result_ty: LirType,
    },
    Case {
        scrutinee: LirVar,
        scrutinee_ty: LirType,
        arms: Vec<PerceusCaseArm>,
        default: Option<Box<Self>>,
        result_ty: LirType,
    },
    Return(LirVar),
    TailCallDirect {
        func: LirFnId,
        args: Vec<LirVar>,
        span: SpanId,
    },
    TailApply {
        func: LirVar,
        args: Vec<LirVar>,
        span: SpanId,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PerceusCaseArm {
    Ctor {
        ctor: CtorId,
        binders: Vec<(LirVar, LirType)>,
        /// Projections produce owners. Normally retain each field. When
        /// `take_fields && rc == 1`, move them instead, clearing slots to
        /// Unit. Unchanged edges then cost no Inc/Dec, children can themselves
        /// be unique, and ordinary trap cleanup can still drop the shell.
        take_fields: bool,
        body: PerceusExpr,
    },
    Lit {
        lit: LirLit,
        body: PerceusExpr,
    },
}

/// Sequential primitives borrow and retain escaping results themselves.
/// Only map updates consume their destination, enabling unique-root edits.
pub fn prim_arg_modes(op: PrimId) -> &'static [ParamMode] {
    use PrimId::*;
    match op {
        IntMapInsert | StrMapInsert => &[Borrowed, Borrowed, Owned],
        IntMapRemove | StrMapRemove => &[Borrowed, Owned],
        _ if crate::vm::prims::is_concurrency(op.name()) => &[Owned; 3][..op.arity()],
        _ => &[Borrowed; 3][..op.arity()],
    }
}

type Vars = BTreeSet<LirVar>;
type Modes = Vec<Vec<ParamMode>>;
type Uses = Vec<(LirVar, ParamMode)>;

fn tracked(ty: LirType) -> bool {
    !matches!(ty, LirType::Bool | LirType::Unit | LirType::Char)
}

fn owned(args: &[LirVar]) -> Uses {
    args.iter().map(|&v| (v, Owned)).collect()
}

fn direct(func: LirFnId, args: &[LirVar], modes: &Modes) -> Uses {
    args.iter()
        .copied()
        .zip(modes[func.0 as usize].iter().copied())
        .collect()
}

fn apply(func: LirVar, args: &[LirVar]) -> Uses {
    std::iter::once(func)
        .chain(args.iter().copied())
        .map(|v| (v, Owned))
        .collect()
}

fn operands(op: &LirOp, modes: &Modes) -> Uses {
    use LirOp::*;
    match op {
        Lit(_) | LoadGlobal { .. } => vec![],
        Alias(v) => vec![(*v, Owned)],
        ProjectEnv { env, .. } => vec![(*env, Borrowed)],
        MakeAdt { fields, .. } => owned(fields),
        MakeVec { elems } => owned(elems),
        MakeSharedEnv { captures } => owned(captures),
        MakePap { captured_args, .. } => owned(captured_args),
        CallDirect { func, args, .. } => direct(*func, args, modes),
        Apply { func, args, .. } => apply(*func, args),
        Prim { op, args, .. } => args
            .iter()
            .copied()
            .zip(prim_arg_modes(*op).iter().copied())
            .collect(),
    }
}

fn fallible(op: &LirOp) -> Option<SpanId> {
    match op {
        LirOp::LoadGlobal { span, .. }
        | LirOp::CallDirect { span, .. }
        | LirOp::Apply { span, .. }
        | LirOp::Prim { span, .. } => Some(*span),
        _ => None,
    }
}

// Collect flow constraints once, not a whole body traversal per iteration.
// A join result escapes only if its continuation consumes it.
#[derive(Default)]
struct Facts {
    types: BTreeMap<LirVar, LirType>,
    sources: BTreeMap<LirVar, Vec<LirVar>>,
    escapes: Vars,
    calls: Vec<Call>,
    pap_targets: BTreeSet<LirFnId>,
    tail_apply: bool,
    trap_count: usize,
    fallible_joins: Vars,
    reuse: BTreeMap<LirVar, LirVar>, // allocation binder -> dead scrutinee
    take: Vars,                      // first field of an arm whose shell is reserved for reset
}

struct Call {
    func: LirFnId,
    args: Vec<LirVar>,
    tail: bool,
}

type Sites = BTreeMap<u16, Vec<LirVar>>;

impl Facts {
    fn uses(&mut self, uses: Uses, live: &mut Vars) {
        for (v, mode) in uses {
            live.insert(v);
            if mode == Owned {
                self.escapes.insert(v);
            }
        }
    }

    // `live` includes the join continuation. Each arm offers its unclaimed
    // allocation sites to enclosing arms, innermost match first. Reserving a
    // site allows reset anywhere in the pack's infallible prefix.
    fn scan(
        &mut self,
        e: &LirExpr,
        dest: Option<LirVar>,
        live: &mut Vars,
        sites: &mut Sites,
        modes: &Modes,
    ) {
        use LirExpr::*;
        match e {
            Let { var, ty, op, body } => {
                self.types.insert(*var, *ty);
                self.scan(body, dest, live, sites, modes);
                match op {
                    LirOp::Alias(v) => {
                        self.sources.insert(*var, vec![*v]);
                        live.insert(*v);
                    }
                    _ => {
                        self.trap_count += usize::from(fallible(op).is_some());
                        if let LirOp::MakePap { func, .. } = op {
                            self.pap_targets.insert(*func);
                        }
                        if let LirOp::CallDirect { func, args, .. } = op {
                            self.calls.push(Call {
                                func: *func,
                                args: args.clone(),
                                tail: false,
                            });
                        }
                        if let LirOp::MakeAdt { fields, .. } = op {
                            if let Ok(k @ 1..) = u16::try_from(fields.len()) {
                                sites.entry(k).or_default().push(*var);
                            }
                        }
                        self.uses(operands(op, modes), live);
                    }
                }
                live.remove(var);
            }
            Join {
                var,
                ty,
                value,
                body,
            } => {
                self.types.insert(*var, *ty);
                self.scan(body, dest, live, sites, modes);
                live.remove(var);
                let before = self.trap_count;
                self.scan(value, Some(*var), live, sites, modes);
                if self.trap_count != before {
                    self.fallible_joins.insert(*var);
                }
            }
            Return(v) => {
                live.insert(*v);
                if let Some(d) = dest {
                    self.sources.entry(d).or_default().push(*v);
                } else {
                    self.escapes.insert(*v);
                }
            }
            TailApply { func, args, .. } => {
                self.tail_apply = true;
                self.uses(apply(*func, args), live);
            }
            TailCallDirect { func, args, .. } => {
                live.extend(args);
                self.calls.push(Call {
                    func: *func,
                    args: args.clone(),
                    tail: true,
                });
            }
            If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                let mut other = live.clone();
                self.scan(then_br, dest, live, sites, modes);
                self.scan(else_br, dest, &mut other, sites, modes);
                live.extend(other);
                live.insert(*cond);
            }
            Case {
                scrutinee,
                arms,
                default,
                ..
            } => {
                let after = live.clone();
                for arm in arms {
                    let mut branch = after.clone();
                    match arm {
                        LirCaseArm::Lit { body, .. } => {
                            self.scan(body, dest, &mut branch, sites, modes)
                        }
                        LirCaseArm::Ctor { body, binders, .. } => {
                            self.types.extend(binders.iter().copied());
                            let mut local = Sites::new();
                            self.scan(body, dest, &mut branch, &mut local, modes);
                            for (v, _) in binders {
                                branch.remove(v);
                            }
                            if !branch.contains(scrutinee) {
                                if let Some(target) = u16::try_from(binders.len())
                                    .ok()
                                    .and_then(|k| local.get_mut(&k))
                                    .and_then(Vec::pop)
                                {
                                    self.reuse.insert(target, *scrutinee);
                                    self.take.insert(binders[0].0);
                                    self.escapes.insert(*scrutinee);
                                }
                            }
                            for (k, mut vs) in local {
                                sites.entry(k).or_default().append(&mut vs);
                            }
                        }
                    }
                    live.extend(branch);
                }
                if let Some(body) = default {
                    let mut branch = after;
                    self.scan(body, dest, &mut branch, sites, modes);
                    live.extend(branch);
                }
                live.insert(*scrutinee);
            }
        }
    }
}

fn infer(p: &LirProgram) -> (Vec<Facts>, Modes) {
    let mut modes: Modes = p
        .functions
        .iter()
        .map(|f| vec![Borrowed; f.params.len()])
        .collect();
    // Model possible dynamic back edges through one dispatch vertex, so a
    // direct loan on a mixed tail cycle cannot introduce a cleanup frame.
    let dispatch = p.functions.len();
    let mut targets = BTreeSet::new();
    let mut graph = vec![];
    let facts: Vec<_> = p
        .functions
        .iter()
        .map(|f| {
            let mut info = Facts::default();
            info.types.extend(f.params.iter().map(|p| (p.var, p.ty)));
            info.scan(&f.body, None, &mut Vars::new(), &mut Sites::new(), &modes);
            targets.extend(info.pap_targets.iter().map(|id| id.0 as usize));
            graph.push(
                info.calls
                    .iter()
                    .map(|call| call.func.0 as usize)
                    .chain(info.tail_apply.then_some(dispatch))
                    .collect(),
            );
            info
        })
        .collect();
    for &target in &targets {
        modes[target].fill(Owned);
    }
    graph.push(targets.into_iter().collect());
    for mut group in crate::resolve::scc(&graph) {
        group.retain(|&i| i != dispatch);
        let members: BTreeSet<_> = group.iter().copied().collect();
        loop {
            let mut changed = false;
            for &i in &group {
                let info = &facts[i];
                let mut work: Vec<_> = info.escapes.iter().copied().collect();
                let loans: Vars = p.functions[i]
                    .params
                    .iter()
                    .zip(&modes[i])
                    .filter_map(|(a, m)| (*m == Borrowed).then_some(a.var))
                    .collect();
                for call in &info.calls {
                    let target = call.func.0 as usize;
                    for (slot, &v) in call.args.iter().enumerate() {
                        // A local loan needs a cleanup continuation. On a
                        // recursive edge transfer it instead, so e.g. a boxed
                        // counter cannot turn a tail loop into stack growth.
                        if call.tail
                            && members.contains(&target)
                            && modes[target][slot] == Borrowed
                            && tracked(info.types[&v])
                            && !loans.contains(&v)
                        {
                            modes[target][slot] = Owned;
                            changed = true;
                        }
                        if modes[target][slot] == Owned {
                            work.push(v);
                        }
                    }
                }
                let mut seen = Vars::new();
                while let Some(v) = work.pop() {
                    if seen.insert(v) {
                        if let Some(src) = info.sources.get(&v) {
                            work.extend(src);
                        }
                    }
                }
                for (param, mode) in p.functions[i].params.iter().zip(&mut modes[i]) {
                    if !param.is_env && seen.contains(&param.var) && *mode == Borrowed {
                        *mode = Owned;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    (facts, modes)
}

use PerceusExpr as E;

struct Insert<'a> {
    facts: &'a Facts,
    modes: &'a Modes,
    borrowed: Vars,
    next: u32,
    resets: Vec<(LirVar, LirVar, u16)>,
}

impl Insert<'_> {
    fn fresh(&mut self) -> LirVar {
        while self.facts.types.contains_key(&LirVar(self.next)) {
            self.next += 1;
        }
        let v = LirVar(self.next);
        self.next += 1;
        v
    }

    fn owner(&self, v: LirVar) -> bool {
        tracked(self.facts.types[&v]) && !self.borrowed.contains(&v)
    }

    fn drop(&self, var: LirVar, body: E) -> E {
        let body = Box::new(body);
        if matches!(self.facts.types[&var], LirType::Env(_)) {
            E::ReleaseEnv { var, body }
        } else {
            E::Dec { var, body }
        }
    }

    fn unbind(&self, var: LirVar, live: &mut Vars, body: E) -> E {
        if self.owner(var) && !live.remove(&var) {
            self.drop(var, body)
        } else {
            body
        }
    }

    fn balance(&self, all: &Vars, branch: &Vars, body: E) -> E {
        all.difference(branch).fold(body, |b, &v| self.drop(v, b))
    }

    // Work backwards through the transfer, first pinning *all* loans, then
    // assigning at most one original root per moved operand. The intermediate
    // set is exactly Lean's surviving suffix (n - k).
    fn transfer(&self, uses: Uses, live: &mut Vars, mut body: E) -> E {
        let mut copies = BTreeMap::new();
        for (v, m) in uses {
            if m == Owned && tracked(self.facts.types[&v]) && (!self.owner(v) || !live.insert(v)) {
                *copies.entry(v).or_insert(0) += 1;
            }
        }
        // Copies go before the instruction, last-loan drops after it.
        for (var, count) in copies {
            let next = Box::new(body);
            body = if matches!(self.facts.types[&var], LirType::Env(_)) {
                E::RetainEnv {
                    var,
                    count,
                    body: next,
                }
            } else {
                E::Inc {
                    var,
                    count,
                    body: next,
                }
            };
        }
        body
    }

    fn binding(&mut self, var: LirVar, ty: LirType, op: &LirOp, mut body: E, live: &mut Vars) -> E {
        let uses = operands(op, self.modes);
        let mut trap_drops = vec![];
        for &(v, m) in &uses {
            if m == Borrowed && self.owner(v) && live.insert(v) {
                body = self.drop(v, body);
            }
        }
        if fallible(op).is_some() {
            trap_drops.extend(live.iter().copied());
        }
        let body = Box::new(body);
        let op = if let Some(&scrutinee) = self.facts.reuse.get(&var) {
            let LirOp::MakeAdt { ctor, fields } = op else {
                unreachable!()
            };
            let token = self.fresh();
            self.resets.push((token, scrutinee, fields.len() as u16));
            PerceusOp::Reuse {
                token,
                ctor: *ctor,
                fields: fields.clone(),
            }
        } else {
            PerceusOp::Lir(op.clone())
        };
        let instruction = E::Let {
            var,
            ty,
            op,
            trap_drops,
            body,
        };
        self.transfer(uses, live, instruction)
    }

    // Flush pending resets at arm entry or just after the last trap point.
    // A join value gets a separate region, leaving any resets pending in
    // its continuation untouched until we reach their own boundary.
    fn expr(&mut self, e: &LirExpr, live: &mut Vars, result: LirType) -> E {
        let base = self.resets.len();
        let mut out = self.region(e, live, result);
        while self.resets.len() > base {
            let (token, scrutinee, size_class) = self.resets.pop().unwrap();
            let fresh = live.insert(scrutinee);
            debug_assert!(fresh && self.owner(scrutinee));
            out = E::Reset {
                token,
                scrutinee,
                size_class,
                body: Box::new(out),
            };
        }
        out
    }

    fn region(&mut self, e: &LirExpr, live: &mut Vars, result: LirType) -> E {
        use LirExpr::*;
        match e {
            Let { var, ty, op, body } => {
                let body = if fallible(op).is_some() {
                    self.expr(body, live, result)
                } else {
                    self.region(body, live, result)
                };
                let body = self.unbind(*var, live, body);
                self.binding(*var, *ty, op, body, live)
            }
            Join {
                var,
                ty,
                value,
                body,
            } => {
                let body = if self.facts.fallible_joins.contains(var) {
                    self.expr(body, live, result)
                } else {
                    self.region(body, live, result)
                };
                let body = Box::new(self.unbind(*var, live, body));
                let value = Box::new(self.expr(value, live, *ty));
                E::Join {
                    var: *var,
                    ty: *ty,
                    value,
                    body,
                }
            }
            Return(v) => self.transfer(vec![(*v, Owned)], live, E::Return(*v)),
            TailApply { func, args, span } => self.transfer(
                apply(*func, args),
                live,
                E::TailApply {
                    func: *func,
                    args: args.clone(),
                    span: *span,
                },
            ),
            TailCallDirect { func, args, span } => {
                let uses = direct(*func, args, self.modes);
                // A locally owned loan cannot outlive a hardware tail jump.
                // Keep a cleanup continuation only for these calls.
                if uses.iter().any(|&(v, m)| m == Borrowed && self.owner(v)) {
                    let var = self.fresh();
                    let op = LirOp::CallDirect {
                        func: *func,
                        args: args.clone(),
                        span: *span,
                    };
                    self.binding(var, result, &op, E::Return(var), live)
                } else {
                    self.transfer(
                        uses,
                        live,
                        E::TailCallDirect {
                            func: *func,
                            args: args.clone(),
                            span: *span,
                        },
                    )
                }
            }
            If {
                cond,
                then_br,
                else_br,
                result_ty,
            } => {
                let mut yes = live.clone();
                let mut no = live.clone();
                let then_br = self.expr(then_br, &mut yes, result);
                let else_br = self.expr(else_br, &mut no, result);
                live.extend(&yes);
                live.extend(&no);
                if self.owner(*cond) {
                    live.insert(*cond);
                }
                E::If {
                    cond: *cond,
                    then_br: Box::new(self.balance(live, &yes, then_br)),
                    else_br: Box::new(self.balance(live, &no, else_br)),
                    result_ty: *result_ty,
                }
            }
            Case {
                scrutinee,
                scrutinee_ty,
                arms,
                default,
                result_ty,
            } => {
                let after = live.clone();
                if self.owner(*scrutinee) {
                    live.insert(*scrutinee);
                }
                let mut branches = vec![];
                for arm in arms {
                    let mut local = after.clone();
                    let mut body = match arm {
                        LirCaseArm::Ctor { body, .. } | LirCaseArm::Lit { body, .. } => {
                            self.expr(body, &mut local, result)
                        }
                    };
                    if let LirCaseArm::Ctor { binders, .. } = arm {
                        for &(v, _) in binders {
                            body = self.unbind(v, &mut local, body);
                        }
                    }
                    live.extend(&local);
                    branches.push((arm, body, local));
                }
                let default = default.as_ref().map(|d| {
                    let mut local = after;
                    let body = self.expr(d, &mut local, result);
                    live.extend(&local);
                    Box::new(self.balance(live, &local, body))
                });
                let arms = branches
                    .into_iter()
                    .map(|(arm, body, local)| {
                        let body = self.balance(live, &local, body);
                        match arm {
                            LirCaseArm::Ctor { ctor, binders, .. } => PerceusCaseArm::Ctor {
                                ctor: *ctor,
                                binders: binders.clone(),
                                body,
                                take_fields: binders
                                    .first()
                                    .is_some_and(|(v, _)| self.facts.take.contains(v)),
                            },
                            LirCaseArm::Lit { lit, .. } => PerceusCaseArm::Lit {
                                lit: lit.clone(),
                                body,
                            },
                        }
                    })
                    .collect();
                E::Case {
                    scrutinee: *scrutinee,
                    scrutinee_ty: *scrutinee_ty,
                    arms,
                    default,
                    result_ty: *result_ty,
                }
            }
        }
    }
}

/// Check LIR, infer the direct-call ABI, and insert ownership operations.
pub fn perceus_pass(p: &LirProgram) -> Result<PerceusProgram> {
    verify_lir(p)?;
    let (facts, modes) = infer(p);
    let functions = p
        .functions
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let params: Vec<_> = f
                .params
                .iter()
                .zip(&modes[i])
                .map(|(p, &mode)| PerceusParam {
                    var: p.var,
                    ty: p.ty,
                    is_env: p.is_env,
                    mode,
                })
                .collect();
            let borrowed = params
                .iter()
                .filter(|p| p.mode == Borrowed)
                .map(|p| p.var)
                .collect();
            let mut insert = Insert {
                facts: &facts[i],
                modes: &modes,
                borrowed,
                next: 0,
                resets: Vec::new(),
            };
            let mut live = Vars::new();
            let mut body = insert.expr(&f.body, &mut live, f.result_ty);
            for param in &params {
                body = insert.unbind(param.var, &mut live, body);
            }
            debug_assert!(live.is_empty());
            PerceusFn {
                params,
                result_ty: f.result_ty,
                body,
                span: f.span,
                use_call_span: f.use_call_span,
            }
        })
        .collect();
    Ok(PerceusProgram {
        functions,
        types: p.types.clone(),
        globals: p.globals.clone(),
        init_order: p.init_order.clone(),
        spans: p.spans.clone(),
        files: p.files.clone(),
    })
}

// Independent forward accounting: copies are credits, not new variable names.
// Branch exits must agree on every credit carried into a join continuation.
#[derive(Clone, Default, PartialEq, Eq)]
struct Roots {
    counts: BTreeMap<LirVar, u32>,
    shells: BTreeMap<LirVar, usize>,
    tokens: BTreeMap<LirVar, u16>,
}

#[derive(Clone, Default)]
struct Frame {
    scope: BTreeMap<LirVar, LirType>,
    roots: Roots,
}

struct Check<'a> {
    p: &'a PerceusProgram,
    modes: &'a Modes,
    span: Span,
    bound: Vars,
    borrowed: Vars,
}

impl Check<'_> {
    fn require(&self, ok: bool, msg: &str) -> Result<()> {
        if ok {
            Ok(())
        } else {
            Err(Diagnostic::new(self.span, msg))
        }
    }

    fn bind(&mut self, f: &mut Frame, v: LirVar, ty: LirType) -> Result<()> {
        let unique = self.bound.insert(v);
        self.require(unique, "duplicate Perceus binder")?;
        f.scope.insert(v, ty);
        if tracked(ty) && !self.borrowed.contains(&v) {
            f.roots.counts.insert(v, 1);
        }
        Ok(())
    }

    fn read(&self, f: &Frame, v: LirVar) -> Result<LirType> {
        let ty = *f
            .scope
            .get(&v)
            .ok_or_else(|| Diagnostic::new(self.span, "out-of-scope Perceus variable"))?;
        self.require(!f.roots.shells.contains_key(&v), "use of detached shell")?;
        self.require(
            !tracked(ty) || self.borrowed.contains(&v) || f.roots.counts.contains_key(&v),
            "use after move",
        )?;
        Ok(ty)
    }

    fn consume(&self, f: &mut Frame, v: LirVar) -> Result<()> {
        let n = f
            .roots
            .counts
            .get_mut(&v)
            .ok_or_else(|| Diagnostic::new(self.span, "missing owned reference"))?;
        *n -= 1;
        if *n == 0 {
            f.roots.counts.remove(&v);
            f.roots.shells.remove(&v);
        }
        Ok(())
    }

    fn transfer(&self, f: &mut Frame, uses: Uses) -> Result<()> {
        // Check loans only after *all* moves, regardless of operand order.
        for &(v, m) in &uses {
            if m == Owned && tracked(self.read(f, v)?) {
                self.consume(f, v)?;
            }
        }
        for (v, m) in uses {
            if m == Borrowed {
                self.read(f, v)?;
            }
        }
        Ok(())
    }

    fn arity(&self, id: LirFnId, n: usize) -> Result<()> {
        self.require(
            self.modes
                .get(id.0 as usize)
                .is_some_and(|ms| ms.len() == n),
            "invalid direct call",
        )
    }

    fn ctor(&self, id: CtorId, n: usize) -> Result<()> {
        self.require(
            self.p
                .types
                .get(&id.ty)
                .and_then(|t| t.ctors.get(&id.tag))
                .is_some_and(|c| c.arity == n),
            "invalid constructor layout",
        )
    }

    fn operation(&self, f: &mut Frame, op: &LirOp, drops: &[LirVar]) -> Result<()> {
        match op {
            LirOp::CallDirect { func, args, .. } => self.arity(*func, args.len())?,
            LirOp::MakePap {
                func,
                total_arity,
                captured_args,
            } => {
                self.arity(*func, *total_arity as usize)?;
                self.require(
                    self.modes[func.0 as usize].iter().all(|m| *m == Owned),
                    "borrowed PAP parameter",
                )?;
                self.require(captured_args.len() < *total_arity as usize, "invalid PAP")?;
            }
            LirOp::Prim { op, args, .. } => {
                self.require(args.len() == op.arity(), "invalid primitive arity")?
            }
            LirOp::MakeAdt { ctor, fields } => self.ctor(*ctor, fields.len())?,
            LirOp::LoadGlobal { global, .. } => {
                self.require((global.0 as usize) < self.p.globals.len(), "invalid global")?
            }
            _ => {}
        }
        self.transfer(f, operands(op, self.modes))?;
        if let Some(id) = fallible(op) {
            let site = self
                .p
                .spans
                .get(id.0 as usize)
                .ok_or_else(|| Diagnostic::new(self.span, "invalid operation span"))?;
            if !f.roots.tokens.is_empty() {
                return Err(Diagnostic::new(*site, "live reuse token at trap point"));
            }
            if !f.roots.counts.keys().eq(drops)
                || f.roots.counts.values().any(|&n| n != 1)
                || drops.iter().any(|v| self.borrowed.contains(v))
            {
                return Err(Diagnostic::new(*site, "incorrect trap drops"));
            }
            Ok(())
        } else {
            self.require(drops.is_empty(), "landing on infallible operation")
        }
    }

    fn expr(&mut self, mut f: Frame, mut e: &E, tail: bool) -> Result<Roots> {
        loop {
            match e {
                E::Inc { var, count, body } | E::RetainEnv { var, count, body } => {
                    let ty = self.read(&f, *var)?;
                    self.require(
                        tracked(ty)
                            && *count > 0
                            && matches!(ty, LirType::Env(_)) == matches!(e, E::RetainEnv { .. }),
                        "invalid retain",
                    )?;
                    let n = f.roots.counts.entry(*var).or_default();
                    *n = n
                        .checked_add(*count)
                        .ok_or_else(|| Diagnostic::new(self.span, "retain overflow"))?;
                    e = body;
                }
                E::Dec { var, body } | E::ReleaseEnv { var, body } => {
                    self.require(!self.borrowed.contains(var), "drop of borrowed parameter")?;
                    self.require(
                        matches!(f.scope.get(var), Some(LirType::Env(_)))
                            == matches!(e, E::ReleaseEnv { .. }),
                        "invalid release",
                    )?;
                    self.consume(&mut f, *var)?;
                    e = body;
                }
                E::Reset {
                    token,
                    scrutinee,
                    size_class,
                    body,
                } => {
                    self.require(
                        !self.borrowed.contains(scrutinee),
                        "reset of borrowed parameter",
                    )?;
                    self.require(
                        *size_class > 0
                            && f.roots.shells.get(scrutinee) == Some(&usize::from(*size_class)),
                        "invalid reset size or scrutinee",
                    )?;
                    self.consume(&mut f, *scrutinee)?;
                    let unique = self.bound.insert(*token);
                    self.require(unique, "duplicate token binder")?;
                    f.roots.tokens.insert(*token, *size_class);
                    e = body;
                }
                E::DropToken { token, body } => {
                    self.require(f.roots.tokens.remove(token).is_some(), "unpaired token use")?;
                    e = body;
                }
                E::Let {
                    var,
                    ty,
                    op,
                    trap_drops,
                    body,
                } => {
                    match op {
                        PerceusOp::Lir(op) => self.operation(&mut f, op, trap_drops)?,
                        PerceusOp::Reuse {
                            token,
                            ctor,
                            fields,
                        } => {
                            self.require(
                                f.roots.tokens.remove(token).map(usize::from) == Some(fields.len())
                                    && trap_drops.is_empty(),
                                "invalid reuse token or size",
                            )?;
                            self.ctor(*ctor, fields.len())?;
                            self.transfer(&mut f, owned(fields))?;
                        }
                    }
                    self.bind(&mut f, *var, *ty)?;
                    e = body;
                }
                E::Join {
                    var,
                    ty,
                    value,
                    body,
                } => {
                    let roots = self.expr(f.clone(), value, false)?;
                    self.require(roots.tokens == f.roots.tokens, "token escapes join")?;
                    f.roots = roots;
                    self.require(
                        f.roots.counts.keys().all(|v| f.scope.contains_key(v)),
                        "local escapes join",
                    )?;
                    self.bind(&mut f, *var, *ty)?;
                    e = body;
                }
                E::If {
                    cond,
                    then_br,
                    else_br,
                    ..
                } => {
                    self.read(&f, *cond)?;
                    let yes = self.expr(f.clone(), then_br, tail)?;
                    let no = self.expr(f, else_br, tail)?;
                    self.require(yes == no, "unbalanced if")?;
                    return Ok(yes);
                }
                E::Case {
                    scrutinee,
                    arms,
                    default,
                    ..
                } => {
                    self.read(&f, *scrutinee)?;
                    let mut exit = None;
                    for arm in arms {
                        let mut local = f.clone();
                        let body = match arm {
                            PerceusCaseArm::Ctor {
                                ctor,
                                binders,
                                take_fields,
                                body,
                            } => {
                                self.ctor(*ctor, binders.len())?;
                                if *take_fields {
                                    self.require(
                                        !self.borrowed.contains(scrutinee)
                                            && local.roots.counts.get(scrutinee) == Some(&1)
                                            && !binders.is_empty(),
                                        "invalid field transfer",
                                    )?;
                                    local.roots.shells.insert(*scrutinee, binders.len());
                                }
                                for &(v, ty) in binders {
                                    self.bind(&mut local, v, ty)?;
                                }
                                body
                            }
                            PerceusCaseArm::Lit { body, .. } => body,
                        };
                        let roots = self.expr(local, body, tail)?;
                        self.require(
                            exit.get_or_insert(roots.clone()) == &roots,
                            "unbalanced case",
                        )?;
                    }
                    if let Some(body) = default {
                        let roots = self.expr(f, body, tail)?;
                        self.require(
                            exit.get_or_insert(roots.clone()) == &roots,
                            "unbalanced default",
                        )?;
                    }
                    return exit.ok_or_else(|| Diagnostic::new(self.span, "empty case"));
                }
                E::Return(v) => {
                    self.transfer(&mut f, vec![(*v, Owned)])?;
                    break;
                }
                E::TailApply { func, args, .. } => {
                    self.require(tail, "tail apply in join")?;
                    self.transfer(&mut f, apply(*func, args))?;
                    break;
                }
                E::TailCallDirect { func, args, .. } => {
                    self.require(tail, "tail call in join")?;
                    self.arity(*func, args.len())?;
                    self.transfer(&mut f, direct(*func, args, self.modes))?;
                    break;
                }
            }
        }
        self.require(
            !tail || f.roots.tokens.is_empty(),
            "live reuse token at function exit",
        )?;
        self.require(
            !tail || f.roots.counts.is_empty(),
            "live owners at function exit",
        )?;
        Ok(f.roots)
    }
}

/// Check scope, ownership credits, exact trap landings and linear tokens
/// independently of backwards liveness. Assumes the original verified LIR
/// types and constructor layouts, not a re-inference of erased Core types.
pub fn verify_perceus(p: &PerceusProgram) -> Result<()> {
    let modes = p
        .functions
        .iter()
        .map(|f| f.params.iter().map(|p| p.mode).collect())
        .collect();
    for fun in &p.functions {
        let span = *p
            .spans
            .get(fun.span.0 as usize)
            .ok_or_else(|| Diagnostic::new(Span::default(), "invalid function span"))?;
        let mut check = Check {
            p,
            modes: &modes,
            span,
            bound: Vars::new(),
            borrowed: Vars::new(),
        };
        let mut frame = Frame::default();
        for param in &fun.params {
            check.require(
                param.is_env == matches!(param.ty, LirType::Env(_)),
                "invalid environment mode",
            )?;
            if param.mode == Borrowed {
                check.borrowed.insert(param.var);
            }
            check.bind(&mut frame, param.var, param.ty)?;
        }
        check.expr(frame, &fun.body, true)?;
    }
    Ok(())
}
