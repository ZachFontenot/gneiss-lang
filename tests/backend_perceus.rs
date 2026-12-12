//! Executable ownership oracle for the sequential subset exercised below.
//! The root multiset is independent of the header counts: packing moves
//! roots into edges, projection creates roots, and calls transfer roots.
use gneiss::{
    backend::{lir::*, lower::lower_program, perceus::*},
    core::ir::{CtorId, DefId},
    resolve,
    span::Span,
    types::infer,
    vm::prims::PrimId,
};
use std::{collections::BTreeMap, path::Path};
use PerceusExpr as E;

fn compile(src: &str) -> PerceusProgram {
    let core = infer::infer(&resolve::resolve_source(src).unwrap()).unwrap();
    let lir = lower_program(&core).unwrap();
    let out = perceus_pass(&lir).unwrap();
    verify_perceus(&out).unwrap();
    out
}

fn entry(p: &PerceusProgram, name: &str) -> usize {
    let g = p
        .globals
        .iter()
        .find(|g| g.id == DefId(format!("rc.{name}")))
        .unwrap();
    g.direct_fn.unwrap_or(g.init_fn).0 as usize
}

fn local_callee(p: &PerceusProgram, caller: &str) -> usize {
    let mut expr = &p.functions[entry(p, caller)].body;
    loop {
        match expr {
            E::Let {
                op: PerceusOp::Lir(LirOp::CallDirect { func, .. }),
                ..
            }
            | E::TailCallDirect { func, .. } => return func.0 as usize,
            E::Let { body, .. } | E::Inc { body, .. } => expr = body,
            E::Join { value, .. } => expr = value,
            E::If { then_br, .. } => expr = then_br,
            other => panic!("missing local call: {other:?}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum V {
    I(i64),
    B(bool),
    Unit,
    Null(CtorId),
    Ptr(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tag {
    Adt(CtorId),
    Pap(LirFnId),
    Env,
    Vec,
    Boxed(i64),
    Reserved,
}

struct Cell {
    rc: usize,
    immortal: bool,
    tag: Tag,
    fields: Vec<V>,
}

type Trap = (&'static str, Span);
type Eval = Result<V, Trap>;
type Slots = BTreeMap<LirVar, V>;

#[derive(Default)]
struct Machine {
    cells: Vec<Option<Cell>>,
    roots: Vec<usize>,
    globals: BTreeMap<LirGlobalId, V>,
    reuse_hits: usize,
    live_allocs: usize,
}

impl Machine {
    fn cell(&self, i: usize) -> &Cell {
        self.cells[i].as_ref().expect("use after free")
    }
    fn mutable(&mut self, i: usize) -> &mut Cell {
        let cell = self.cells[i].as_mut().expect("mutation after free");
        assert!(!cell.immortal, "immortal mutation");
        cell
    }
    fn check(&self) {
        let mut counts = vec![0; self.cells.len()];
        for &i in &self.roots {
            counts[i] += 1;
        }
        for c in self.cells.iter().flatten() {
            for &v in &c.fields {
                if let V::Ptr(i) = v {
                    if !self.cell(i).immortal {
                        counts[i] += 1;
                    }
                }
            }
        }
        for (i, c) in self.cells.iter().enumerate() {
            if let Some(c) = c {
                assert_eq!(c.rc, counts[i], "slot {i} {:?}", c.tag);
                assert_eq!(c.rc == 0, c.immortal);
            } else {
                assert_eq!(counts[i], 0, "dangling pointer");
            }
        }
    }
    fn moved(&mut self, v: V) {
        if let V::Ptr(i) = v {
            if !self.cell(i).immortal {
                let pos = self
                    .roots
                    .iter()
                    .position(|&x| x == i)
                    .expect("move without owner");
                self.roots.swap_remove(pos);
            }
        }
    }
    fn inc(&mut self, v: V) -> V {
        if let V::Ptr(i) = v {
            if !self.cell(i).immortal {
                self.mutable(i).rc += 1;
                self.roots.push(i);
            }
        }
        v
    }
    fn dec(&mut self, v: V) {
        self.moved(v);
        self.release(v);
    }
    fn release(&mut self, v: V) {
        let V::Ptr(i) = v else { return };
        if self.cell(i).immortal {
            return;
        }
        let c = self.mutable(i);
        c.rc = c.rc.checked_sub(1).expect("double drop");
        if c.rc == 0 {
            let dead = self.cells[i].take().expect("double free");
            self.live_allocs -= 1;
            for v in dead.fields {
                self.release(v);
            }
        }
    }
    fn pack(&mut self, tag: Tag, fields: Vec<V>, token: Option<usize>) -> V {
        for &v in &fields {
            self.moved(v);
        }
        if let Some(i) = token {
            let c = self.mutable(i);
            assert_eq!((c.tag, c.rc), (Tag::Reserved, 1));
            c.tag = tag;
            c.fields = fields;
            self.reuse_hits += 1;
            return V::Ptr(i);
        }
        if let Tag::Adt(id) = tag {
            if fields.is_empty() {
                return V::Null(id);
            }
        }
        let immortal = matches!(tag, Tag::Pap(_)) && fields.is_empty();
        let i = self.cells.len();
        if !immortal {
            self.live_allocs += 1;
            self.roots.push(i);
        }
        self.cells.push(Some(Cell {
            rc: usize::from(!immortal),
            immortal,
            tag,
            fields,
        }));
        V::Ptr(i)
    }
    fn reset(&mut self, v: V, k: u16) -> Option<usize> {
        let V::Ptr(i) = v else {
            panic!("non-cell reset")
        };
        assert_eq!(self.cell(i).fields.len(), usize::from(k));
        if self.cell(i).rc != 1 {
            self.dec(v);
            return None;
        }
        let c = self.mutable(i);
        c.tag = Tag::Reserved;
        for old in std::mem::take(&mut c.fields) {
            self.release(old);
        }
        Some(i)
    }
    fn int(&mut self, n: i64) -> V {
        if (-(1 << 62)..(1 << 62)).contains(&n) {
            V::I(n)
        } else {
            self.pack(Tag::Boxed(n), vec![], None)
        }
    }
    fn number(&self, v: V) -> i64 {
        match v {
            V::I(n) => n,
            V::Ptr(i) => match self.cell(i).tag {
                Tag::Boxed(n) => n,
                _ => panic!("not an integer"),
            },
            _ => panic!("not an integer"),
        }
    }
    fn render(&self, v: V) -> String {
        match v {
            V::I(n) => n.to_string(),
            V::B(b) => b.to_string(),
            V::Unit => "()".into(),
            V::Null(c) => format!("{}", c.tag),
            V::Ptr(i) => {
                let c = self.cell(i);
                match c.tag {
                    Tag::Boxed(n) => n.to_string(),
                    Tag::Adt(id) => format!(
                        "{}({})",
                        id.tag,
                        c.fields
                            .iter()
                            .map(|&x| self.render(x))
                            .collect::<Vec<_>>()
                            .join(",")
                    ),
                    _ => panic!("unexpected result: {:?}", c.tag),
                }
            }
        }
    }

    fn call(&mut self, p: &PerceusProgram, id: LirFnId, args: Vec<V>, site: SpanId) -> Eval {
        let f = &p.functions[id.0 as usize];
        assert_eq!(f.params.len(), args.len());
        let mut vars = f.params.iter().map(|a| a.var).zip(args).collect();
        self.expr(p, &f.body, &mut vars, f.use_call_span.then_some(site))
    }
    // Dynamic entry owns the PAP and new arguments. Retain captured
    // arguments before releasing the PAP, then transfer every slot.
    fn apply(&mut self, p: &PerceusProgram, fun: V, args: Vec<V>, site: SpanId) -> Eval {
        let V::Ptr(i) = fun else { panic!() };
        let Tag::Pap(id) = self.cell(i).tag else {
            panic!()
        };
        let mut all = self.cell(i).fields.clone();
        for &v in &all {
            self.inc(v);
        }
        self.dec(fun);
        all.extend(args);
        let params = &p.functions[id.0 as usize].params;
        if all.len() < params.len() {
            return Ok(self.pack(Tag::Pap(id), all, None));
        }
        assert!(params.iter().all(|a| a.mode == ParamMode::Owned));
        self.call(p, id, all, site)
    }
    fn op(&mut self, p: &PerceusProgram, op: &LirOp, vars: &Slots, site: Option<SpanId>) -> Eval {
        let values = |xs: &[LirVar]| xs.iter().map(|x| vars[x]).collect::<Vec<_>>();
        use LirOp::*;
        Ok(match op {
            Lit(LirLit::Int(n)) => self.int(*n),
            Lit(LirLit::Bool(b)) => V::B(*b),
            Lit(LirLit::Unit) => V::Unit,
            Alias(v) => vars[v],
            LoadGlobal { global, .. } => self.inc(self.globals[global]),
            MakeAdt { ctor, fields } => self.pack(Tag::Adt(*ctor), values(fields), None),
            MakeSharedEnv { captures } => self.pack(Tag::Env, values(captures), None),
            MakeVec { elems } => self.pack(Tag::Vec, values(elems), None),
            MakePap {
                func,
                captured_args,
                ..
            } => self.pack(Tag::Pap(*func), values(captured_args), None),
            ProjectEnv { env, index } => {
                let V::Ptr(i) = vars[env] else { panic!() };
                assert_eq!(self.cell(i).tag, Tag::Env);
                self.inc(self.cell(i).fields[*index as usize])
            }
            CallDirect { func, args, span } => return self.call(p, *func, values(args), *span),
            Apply { func, args, span } => return self.apply(p, vars[func], values(args), *span),
            Prim { op, args, span } => {
                let xs = values(args);
                if let [x, V::Ptr(i)] = xs.as_slice() {
                    match op {
                        PrimId::VecGet => {
                            assert_eq!(self.cell(*i).tag, Tag::Vec);
                            return Ok(self.inc(self.cell(*i).fields[self.number(*x) as usize]));
                        }
                        PrimId::VecPush => {
                            assert_eq!(self.cell(*i).tag, Tag::Vec);
                            let mut fields = self.cell(*i).fields.clone();
                            for &v in &fields {
                                self.inc(v);
                            }
                            fields.push(self.inc(*x));
                            return Ok(self.pack(Tag::Vec, fields, None));
                        }
                        _ => {}
                    }
                }
                let a = self.number(xs[0]);
                let b = self.number(xs[1]);
                match op {
                    PrimId::Add => self.int(a + b),
                    PrimId::Sub => self.int(a - b),
                    PrimId::IntEq => V::B(a == b),
                    PrimId::Div if b == 0 => {
                        return Err((
                            "division by zero",
                            p.spans[site.unwrap_or(*span).0 as usize],
                        ))
                    }
                    PrimId::Div => self.int(a / b),
                    _ => panic!("unsupported primitive {op:?}"),
                }
            }
            _ => panic!("unsupported {op:?}"),
        })
    }
    fn expr(
        &mut self,
        p: &PerceusProgram,
        mut e: &E,
        vars: &mut Slots,
        site: Option<SpanId>,
    ) -> Eval {
        let mut tokens = BTreeMap::new();
        loop {
            self.check();
            let values = |xs: &[LirVar]| xs.iter().map(|x| vars[x]).collect::<Vec<_>>();
            match e {
                E::Inc { var, count, body } | E::RetainEnv { var, count, body } => {
                    for _ in 0..*count {
                        self.inc(vars[var]);
                    }
                    e = body;
                }
                E::Dec { var, body } | E::ReleaseEnv { var, body } => {
                    self.dec(vars[var]);
                    e = body;
                }
                E::Reset {
                    token: t,
                    scrutinee,
                    size_class,
                    body,
                } => {
                    assert!(tokens
                        .insert(*t, self.reset(vars[scrutinee], *size_class))
                        .is_none());
                    e = body;
                }
                E::DropToken { token: t, body } => {
                    let ptr = tokens.remove(t).unwrap();
                    if let Some(i) = ptr {
                        self.dec(V::Ptr(i));
                    }
                    e = body;
                }
                E::Let {
                    var,
                    op,
                    trap_drops,
                    body,
                    ..
                } => {
                    let out = match op {
                        PerceusOp::Reuse {
                            token: t,
                            ctor,
                            fields,
                        } => {
                            let ptr = tokens.remove(t).unwrap();
                            self.pack(Tag::Adt(*ctor), values(fields), ptr)
                        }
                        PerceusOp::Lir(op) => {
                            if matches!(
                                op,
                                LirOp::Prim { .. }
                                    | LirOp::Apply { .. }
                                    | LirOp::CallDirect { .. }
                                    | LirOp::LoadGlobal { .. }
                            ) {
                                assert!(tokens.is_empty());
                            }
                            match self.op(p, op, vars, site) {
                                Ok(v) => v,
                                Err(trap) => {
                                    for v in trap_drops {
                                        self.dec(vars[v]);
                                    }
                                    self.check();
                                    return Err(trap);
                                }
                            }
                        }
                    };
                    vars.insert(*var, out);
                    e = body;
                }
                E::Join {
                    var, value, body, ..
                } => {
                    let v = self.expr(p, value, vars, site)?;
                    vars.insert(*var, v);
                    e = body;
                }
                E::If {
                    cond,
                    then_br,
                    else_br,
                    ..
                } => {
                    e = if vars[cond] == V::B(true) {
                        then_br
                    } else {
                        else_br
                    }
                }
                E::Case {
                    scrutinee,
                    arms,
                    default,
                    ..
                } => {
                    let v = vars[scrutinee];
                    let mut next = default.as_deref();
                    for arm in arms {
                        match arm {
                            PerceusCaseArm::Ctor {
                                ctor,
                                binders,
                                take_fields,
                                body,
                            } => {
                                let fields = match v {
                                    V::Null(id) if id == *ctor => vec![],
                                    V::Ptr(i) if self.cell(i).tag == Tag::Adt(*ctor) => {
                                        let fields = self.cell(i).fields.clone();
                                        if *take_fields && self.cell(i).rc == 1 {
                                            self.mutable(i).fields.fill(V::Unit);
                                            for &x in &fields {
                                                if let V::Ptr(j) = x {
                                                    if !self.cell(j).immortal {
                                                        self.roots.push(j);
                                                    }
                                                }
                                            }
                                        } else {
                                            for &x in &fields {
                                                self.inc(x);
                                            }
                                        }
                                        fields
                                    }
                                    _ => continue,
                                };
                                for ((x, _), field) in binders.iter().zip(fields) {
                                    vars.insert(*x, field);
                                }
                                next = Some(body);
                                break;
                            }
                            PerceusCaseArm::Lit {
                                lit: LirLit::Int(n),
                                body,
                            } if self.number(v) == *n => {
                                next = Some(body);
                                break;
                            }
                            _ => {}
                        }
                    }
                    e = next.unwrap();
                }
                E::Return(v) => return Ok(vars[v]),
                E::TailCallDirect { func, args, span } => {
                    return self.call(p, *func, values(args), *span)
                }
                E::TailApply { func, args, span } => {
                    return self.apply(p, vars[func], values(args), *span)
                }
            }
        }
    }
}

fn eval_rc(p: &PerceusProgram) -> (Result<String, Trap>, usize) {
    let mut m = Machine::default();
    let mut result = None;
    'init: for functions in [true, false] {
        for &id in &p.init_order {
            let g = &p.globals[id.0 as usize];
            if g.is_function != functions {
                continue;
            }
            match m.call(p, g.init_fn, vec![], p.functions[g.init_fn.0 as usize].span) {
                Ok(v) => {
                    m.globals.insert(id, v);
                    if g.id == DefId("rc.answer".into()) {
                        result = Some(Ok(m.render(v)));
                    }
                }
                Err(t) => {
                    result = Some(Err(t));
                    break 'init;
                }
            }
        }
    }
    m.check();
    for v in std::mem::take(&mut m.globals).into_values() {
        m.dec(v);
    }
    m.check();
    assert!(m.roots.is_empty());
    assert_eq!(m.live_allocs, 0);
    (result.unwrap(), m.reuse_hits)
}

const LIST: &str = "(module rc)
    (define-type List Nil (Cons Int List))
    (decl bump : List -> List)
    (define (bump xs)
      (match xs [Nil Nil] [(Cons x rest) (Cons (+ 1 x) (bump rest))]))";

#[test]
fn recursive_map_reuses_unique_spine_but_preserves_shared_input() {
    let unique = compile(&format!(
        "{LIST}
        (decl answer : List)
        (define answer (bump (Cons 3 (Cons 8 Nil))))"
    ));
    assert_eq!(eval_rc(&unique), (Ok("1(4,1(9,0))".into()), 2));
    let shared = compile(&format!(
        "{LIST}
        (decl answer : Pair List List)
        (define answer (let [xs (Cons 3 (Cons 8 Nil))] (Pair (bump xs) xs)))"
    ));
    assert_eq!(
        eval_rc(&shared),
        (Ok("0(1(4,1(9,0)),1(3,1(8,0)))".into()), 0)
    );
}

#[test]
fn mirror_transfers_unchanged_boxed_fields() {
    let p = compile(
        "(module rc)
        (define-type Tree (Leaf Int) (Fork Tree Tree))
        (decl mirror : Tree -> Tree)
        (define (mirror t) (match t
          [(Leaf x) (Leaf x)]
          [(Fork l r) (Fork (mirror r) (mirror l))]))
        (decl answer : Tree)
        (define answer (mirror (Fork (Leaf 9223372036854775807) (Leaf 2))))",
    );
    assert_eq!(
        eval_rc(&p),
        (Ok("1(0(2),0(9223372036854775807))".into()), 3)
    );
}

#[test]
fn mixed_loans_survive_moves_and_join() {
    let p = compile(
        "(module rc)
        (decl run : Bool -> Int)
        (define (run flag)
          (define (f a b) (if (int= a 0) 3 b))
          (let [x 9223372036854775807]
            (let [y (if flag (f x x) 4)] (- y 1))))
        (decl answer : Int)
        (define answer (run true))",
    );
    let modes: Vec<_> = p.functions[local_callee(&p, "run")]
        .params
        .iter()
        .map(|a| a.mode)
        .collect();
    assert_eq!(modes, [ParamMode::Borrowed, ParamMode::Owned]);
    assert_eq!(eval_rc(&p).0, Ok("9223372036854775806".into()));
}

#[test]
fn captured_owner_escapes_and_dynamic_apply_transfers_environment() {
    let p = compile(
        "(module rc)
        (decl capture : Int -> (Bool -> Int))
        (define (capture x) (let [y x] (fn [b] (if b y 0))))
        (decl invoke : (Bool -> Int) -> Int)
        (define (invoke f) (f true))
        (decl answer : Int)
        (define answer (invoke (capture 9223372036854775807)))",
    );
    assert_eq!(
        p.functions[entry(&p, "capture")].params[0].mode,
        ParamMode::Owned
    );
    assert_eq!(eval_rc(&p).0, Ok("9223372036854775807".into()));
}

#[test]
fn mutual_recursion_pins_one_shared_environment() {
    let p = compile(
        "(module rc)
        (decl run : Int -> Int -> Int)
        (define (run x n)
          (define (even? k) (if (int= k 0) x (odd? (- k 1))))
          (define (odd? k) (if (int= k 0) 0 (even? (- k 1))))
          (even? n))
        (decl answer : Int)
        (define answer (run 9223372036854775807 6))",
    );
    assert_eq!(
        p.functions
            .iter()
            .flat_map(|f| &f.params)
            .filter(|a| a.is_env && a.mode == ParamMode::Borrowed)
            .count(),
        2
    );
    for f in p
        .functions
        .iter()
        .filter(|f| f.params.first().is_some_and(|a| a.is_env))
    {
        let mut body = &f.body;
        loop {
            match body {
                E::Let { body: next, .. } | E::Dec { body: next, .. } => body = next,
                E::If { else_br, .. } => body = else_br,
                E::TailCallDirect { .. } => break,
                other => panic!("lost recursive tail jump: {other:?}"),
            }
        }
    }
    assert_eq!(eval_rc(&p).0, Ok("9223372036854775807".into()));
}

#[test]
fn dynamic_paps_own_join_sources_and_are_immortal() {
    let p = compile(
        "(module rc)
        (decl test : Int -> Bool -> Bool)
        (define (test x b) (int= (if b x 1) 0))
        (decl run : (Int -> Bool -> Bool) -> Bool)
        (define (run f) (f 9223372036854775807 true))
        (decl answer : Bool)
        (define answer (run test))",
    );
    assert_eq!(
        p.functions[entry(&p, "test")].params[0].mode,
        ParamMode::Owned
    );
    assert_eq!(eval_rc(&p).0, Ok("false".into()));
}

#[test]
fn owned_environment_transferred_by_recursive_pap() {
    let p = compile(
        "(module rc)
        (decl run : Int -> Int)
        (define (run x)
            (define (loop k)
                (if (int= k 0) x (let [next loop] (next (- k 1)))))
            (loop 3))
        (decl answer : Int)
        (define answer (run 9223372036854775807))",
    );
    assert_eq!(eval_rc(&p).0, Ok("9223372036854775807".into()));
}

#[test]
fn global_and_vector_selectors_retain_results_across_owner_drops() {
    let p = compile(
        "(module rc)
        (decl big : Int)
        (define big 9223372036854775807)
        (decl run : Vec Int -> Int)
        (define (run input)
          (define (pick xs) (vec-get 2 xs))
          (pick input))
        (decl answer : Int)
        (define answer (let [x big] (run (vec-push x [x x]))))",
    );
    assert_eq!(
        p.functions[local_callee(&p, "run")].params[0].mode,
        ParamMode::Borrowed
    );
    assert_eq!(eval_rc(&p).0, Ok("9223372036854775807".into()));
}

fn traps(src: &str) {
    let p = compile(src);
    let (message, span) = eval_rc(&p).0.unwrap_err();
    assert_eq!(message, "division by zero");
    assert_eq!(&src[span.start as usize..span.end as usize], "(/ x 0)");
}

#[test]
fn nested_non_tail_trap_drops_loans_and_join_continuation() {
    traps(
        "(module rc)
        (decl fail : Int -> Int)
        (define (fail x) (+ 2 (/ x 0)))
        (decl nested : Int -> Pair Int Int)
        (define (nested x) (Pair (if true (fail x) 2) x))
        (decl answer : Pair Int Int)
        (define answer (nested 9223372036854775807))",
    );
}

#[test]
fn recursive_arm_trap_drops_projected_owners_and_pending_shells() {
    traps(&format!(
        "{LIST}
        (decl fail : List -> List)
        (define (fail xs) (match xs
            [Nil Nil]
            [(Cons x rest) (Cons (if (int= x 3) (/ x 0) x) (fail rest))]))
        (decl answer : List)
        (define answer (fail (Cons 9223372036854775807 (Cons 3 (Cons 4 Nil)))))"
    ));
}

#[test]
fn dynamic_trap_consumes_pap_and_unwinds_both_frames() {
    traps(
        "(module rc)
        (decl invoke : (Int -> Int) -> Int -> Pair Int Int)
        (define (invoke f n) (Pair (f n) n))
        (decl run : Int -> Pair Int Int)
        (define (run x) (invoke (fn [n] (+ n (/ x 0))) x))
        (decl answer : Pair Int Int)
        (define answer (run 9223372036854775807))",
    );
}

fn reject(p: &PerceusProgram, msg: &str, span: Span) {
    let err = verify_perceus(p).unwrap_err();
    assert!(err.message.contains(msg), "{err}");
    assert_eq!(err.span, span);
}

#[test]
fn verifier_rejects_missing_landing_and_borrowed_drop() {
    let mut p = compile(
        "(module rc)
        (decl run : Int -> Int)
        (define (run n)
          (define (plus x) (+ x 1))
          (plus n))",
    );
    let i = local_callee(&p, "run");
    let f = &mut p.functions[i];
    let origin = p.spans[f.span.0 as usize];
    let x = f.params[0].var;
    let old = f.body.clone();
    let E::Let { body, .. } = &mut f.body else {
        panic!()
    };
    let E::Let {
        op: PerceusOp::Lir(LirOp::Prim { span, .. }),
        trap_drops,
        ..
    } = body.as_mut()
    else {
        panic!()
    };
    let site = p.spans[span.0 as usize];
    assert_eq!(trap_drops.len(), 1);
    trap_drops.clear();
    reject(&p, "incorrect trap drops", site);
    p.functions[i].body = E::Dec {
        var: x,
        body: Box::new(old),
    };
    reject(&p, "drop of borrowed parameter", origin);
}

#[test]
fn verifier_rejects_unpaired_and_interrupted_tokens() {
    let mut p = compile(
        "(module rc)
        (define-type T (Box Int))
        (decl rebuild : T -> T)
        (define (rebuild t) (match t [(Box x) (Box x)]))",
    );
    let i = entry(&p, "rebuild");
    let span = p.functions[i].span;
    let origin = p.spans[span.0 as usize];
    let mut expr = &mut p.functions[i].body;
    while let E::Let { body, .. } = expr {
        expr = body;
    }
    let E::Case { arms, .. } = expr else { panic!() };
    let PerceusCaseArm::Ctor { body, binders, .. } = &mut arms[0] else {
        panic!()
    };
    let mut expr = body;
    while let E::Let { body, .. } = expr {
        expr = body;
    }
    let E::Reset {
        body: pack, token, ..
    } = expr
    else {
        panic!()
    };
    let t = *token;
    **pack = E::Let {
        var: LirVar(u32::MAX),
        ty: LirType::Int,
        op: PerceusOp::Lir(LirOp::Prim {
            op: PrimId::Add,
            args: vec![binders[0].0; 2],
            span,
        }),
        trap_drops: vec![binders[0].0],
        body: pack.clone(),
    };
    reject(&p, "live reuse token at trap point", origin);
    p.functions[i].body = E::DropToken {
        token: t,
        body: Box::new(E::Return(t)),
    };
    reject(&p, "unpaired token use", origin);
}

#[test]
fn verifier_rejects_unbalanced_tail_and_out_of_scope_operands() {
    let mut p = compile(
        "(module rc)
        (decl id : Int -> Int)
        (define (id x) x)
        (decl relay : Int -> Int)
        (define (relay x) (id x))",
    );
    let i = entry(&p, "relay");
    let f = &mut p.functions[i];
    let origin = p.spans[f.span.0 as usize];
    assert!(matches!(f.body, E::TailCallDirect { .. }));
    f.body = E::Inc {
        var: f.params[0].var,
        count: 1,
        body: Box::new(f.body.clone()),
    };
    reject(&p, "live owners at function exit", origin);
    p.functions[i].body = E::Return(LirVar(u32::MAX));
    reject(&p, "out-of-scope", origin);
}

#[test]
fn stdlib_and_compiler_ast() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut sources = BTreeMap::new();
    for entry in std::fs::read_dir(root.join("stdlib/gneiss")).unwrap() {
        let path = entry.unwrap().path();
        if !path.extension().is_some_and(|s| s == "gneiss") {
            continue;
        }
        let mut text = std::fs::read_to_string(&path).unwrap();
        // The frozen seed can't read syntax-rules. Only these two modules
        // have trailing compile-time forms; retain every runtime definition.
        if let Some((runtime, syntax)) = text.split_once("(define-syntax") {
            assert!(!syntax.contains("\n(define ") && !syntax.contains("\n(decl "));
            text = match path.file_stem().unwrap().to_str().unwrap() {
                "macros" => runtime.split_once("(export").unwrap().0.to_owned(),
                "parse" => runtime.replace("let-parse)", ")"),
                _ => panic!("new syntax module {}", path.display()),
            };
        }
        sources.insert(path.display().to_string(), text);
    }
    assert!(!sources.is_empty());
    let ast = resolve::load_with_roots(
        &root.join("compiler/gneiss/compiler/ast.gneiss"),
        &[
            root.join("stdlib"),
            root.join("compiler"),
            root.join("tools"),
        ],
    )
    .unwrap();
    for resolved in [resolve::resolve_sources(&sources).unwrap(), ast] {
        let core = infer::infer(&resolved).unwrap();
        let lir = lower_program(&core).unwrap();
        let out = perceus_pass(&lir).unwrap();
        verify_perceus(&out).unwrap();
    }
}
