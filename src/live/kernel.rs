//! Stage 7 request boundary. Only the reader and its cancellation token cross
//! threads. Values, code stores and generation handles stay on their owning VM.
use super::{kernel_wire::quote, *};
use crate::{
    syntax::lexer::{Delimiter, Sexp, SexpKind},
    vm::{
        heap::Object,
        host_io::{HostError, HostIo, SandboxHostIo},
        prims::PAIR,
        vm::HostAccess,
    },
};
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    mem,
    rc::Weak,
    sync::{atomic::AtomicBool, Arc},
};

#[path = "harness_module.rs"]
mod harness_module;

type KResult<T> = std::result::Result<T, (&'static str, String)>;
fn invalid(message: impl Into<String>) -> (&'static str, String) {
    ("invalid-request", message.into())
}
// Wire strings use single-line canonical quoting. Consume comments, escaped
// characters and character literals before counting structural delimiters.
fn bounded_wire_nesting(text: &str) -> bool {
    let mut chars = text.chars().peekable();
    let mut depth = 0usize;
    while let Some(c) = chars.next() {
        match c {
            '(' | '[' => {
                depth += 1;
                if depth > 128 {
                    return false;
                }
            }
            ')' | ']' => depth = depth.saturating_sub(1),
            '"' => {
                while let Some(c) = chars.next() {
                    match c {
                        '\\' => {
                            chars.next();
                        }
                        '"' => break,
                        _ => {}
                    }
                }
            }
            ';' => {
                chars.by_ref().take_while(|c| *c != '\n').for_each(drop);
            }
            '#' if chars.next_if_eq(&'\\').is_some() => {
                chars.next();
            }
            _ => {}
        }
    }
    true
}
fn parse_one(text: &str) -> KResult<Sexp> {
    // Wire S-expressions use the same preflight as the Stage 6 server.
    if !bounded_wire_nesting(text) {
        return Err(invalid("request nesting exceeds 128"));
    }
    let mut forms = lexer::read(0, text).map_err(|e| invalid(e.to_string()))?;
    if forms.len() != 1 {
        return Err(invalid("expected one S-expression"));
    }
    Ok(forms.pop().unwrap())
}
fn list(s: &Sexp) -> KResult<&[Sexp]> {
    match &s.kind {
        SexpKind::List(Delimiter::Paren, items) => Ok(items),
        _ => Err(invalid("expected a parenthesized list")),
    }
}
fn string(s: &Sexp) -> KResult<&str> {
    match &s.kind {
        SexpKind::Lit(Literal::String(text)) => Ok(text),
        _ => Err(invalid("expected string")),
    }
}
fn number(s: &Sexp) -> KResult<u64> {
    match &s.kind {
        SexpKind::Lit(Literal::Int(i)) if *i >= 0 => Ok(*i as u64),
        SexpKind::Lit(Literal::String(s)) => {
            s.parse().map_err(|_| invalid("expected unsigned integer"))
        }
        _ => Err(invalid("expected unsigned integer")),
    }
}

const MAIN: &str = "gneiss.harness.main";
fn entry(name: &str) -> DefId {
    DefId(format!("{MAIN}.{name}"))
}
fn targeted(op: &str) -> bool {
    matches!(
        op,
        "stage-and-commit"
            | "inspect-root"
            | "inspect-gc"
            | "scan-obstacles"
            | "why-live"
            | "gc-revisions"
    )
}
fn needs_harness_vm(form: &Sexp) -> bool {
    let Ok([_, op, target, ..]) = list(form) else {
        return false;
    };
    matches!(
        op.atom(),
        Some("stage-harness-module" | "stage-harness-project")
    ) || op.atom().is_some_and(targeted) && string(target) == Ok("harness")
}
fn successful_reply(wire: &str, id: i64) -> bool {
    let Ok(form) = parse_one(wire) else {
        return false;
    };
    let Ok([res, number, body]) = list(&form) else {
        return false;
    };
    res.atom() == Some("res")
        && number.kind == SexpKind::Lit(Literal::Int(id))
        && list(body)
            .ok()
            .and_then(|items| items.first())
            .and_then(Sexp::atom)
            == Some("ok")
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ChannelAbi {
    channel: CtorId,
    send: CtorId,
    broadcast: CtorId,
    stdio: CtorId,
    tcp: CtorId,
    emacs: CtorId,
}

impl ChannelAbi {
    fn read(core: &CoreProgram) -> KResult<Self> {
        let ty = |name: &str| {
            core.types
                .iter()
                .find(|t| t.name == name && t.params.is_empty())
                .ok_or_else(|| ("harness-abi", format!("missing channel type {name}")))
        };
        let ctor = |ty: &CoreTypeDecl, name: &str, fields: &[CoreType]| {
            ty.ctors
                .iter()
                .find(|c| c.name == name && c.fields == fields)
                .map(|c| c.id)
                .ok_or_else(|| ("harness-abi", format!("invalid channel constructor {name}")))
        };
        let id = ty("gneiss.harness.channel.ChannelId")?;
        let kind = ty("gneiss.harness.channel.ChannelKind")?;
        let out = ty("gneiss.harness.channel.ChannelOut")?;
        let string = CoreType::Prim(PrimType::String);
        Ok(Self {
            channel: ctor(id, "ChannelId", std::slice::from_ref(&string))?,
            send: ctor(
                out,
                "SendFrame",
                &[CoreType::Adt(id.id, vec![]), string.clone()],
            )?,
            broadcast: ctor(
                out,
                "BroadcastFrame",
                &[CoreType::Adt(kind.id, vec![]), string],
            )?,
            stdio: ctor(kind, "StdioRepl", &[])?,
            tcp: ctor(kind, "TcpClient", &[])?,
            emacs: ctor(kind, "EmacsWire", &[])?,
        })
    }

    fn frames(self, vm: &Vm, outputs: &[Value], transport: &str) -> KResult<Vec<String>> {
        let mut delivered = Vec::new();
        for value in outputs {
            let Object::Adt(ctor, fields) = object(vm, *value)? else {
                return Err(invalid("expected ChannelOut constructor"));
            };
            let [destination, frame] = fields[..] else {
                return Err(invalid("invalid ChannelOut fields"));
            };
            let Object::Adt(tag, dest) = object(vm, destination)? else {
                return Err(invalid("invalid channel destination"));
            };
            let matches = if *ctor == self.send && *tag == self.channel {
                matches!(&dest[..], [v] if matches!(object(vm,*v)?, Object::String(s) if s == transport))
            } else if *ctor == self.broadcast {
                *tag == self.emacs
                    || if transport == "tcp" {
                        *tag == self.tcp
                    } else {
                        *tag == self.stdio
                    }
            } else {
                return Err(invalid("invalid ChannelOut constructor"));
            };
            if matches {
                let Object::String(frame) = object(vm, frame)? else {
                    return Err(invalid("expected wire frame"));
                };
                delivered.push(frame.clone());
            }
        }
        Ok(delivered)
    }
}

fn check_abi(core: &CoreProgram) -> KResult<CoreType> {
    let init = entry("init-state");
    let state = core
        .defs
        .iter()
        .find(|d| d.id == init && d.scheme.vars.is_empty())
        .ok_or_else(|| ("harness-abi", "expected a monomorphic init-state".into()))?
        .scheme
        .body
        .clone();
    let text = CoreType::Prim(PrimType::String);
    let channel = ChannelAbi::read(core)?;
    let outputs = CoreType::Vec(Box::new(CoreType::Adt(channel.send.ty, vec![])));
    let result = CoreType::Adt(PAIR, vec![state.clone(), outputs]);
    let handler = CoreType::fun(
        state.clone(),
        CoreType::fun(
            CoreType::Adt(channel.channel.ty, vec![]),
            CoreType::fun(text, result),
        ),
    );
    for (name, ty) in [
        ("handle-request", handler),
        (
            "refresh-user-view",
            CoreType::fun(state.clone(), state.clone()),
        ),
    ] {
        let id = entry(name);
        if !core
            .defs
            .iter()
            .any(|d| d.id == id && d.scheme.vars.is_empty() && d.scheme.body == ty)
        {
            return Err(("harness-abi", format!("missing or incompatible {}", id.0)));
        }
    }
    if let Some(merge) = core
        .defs
        .iter()
        .find(|d| d.id == entry("preserve-user-session"))
    {
        let merge_type = CoreType::fun(state.clone(), CoreType::fun(state.clone(), state.clone()));
        if merge.scheme != TypeScheme::mono(merge_type) {
            return Err(("harness-abi", "incompatible preserve-user-session".into()));
        }
    }
    Ok(state)
}

#[derive(Clone, Debug)]
pub struct KernelConfig {
    pub harness_fuel: u64,
    pub probation_fuel: u64,
    pub eval_fuel: Option<u64>,
    pub manifest: Option<ManifestStore>,
    pub project_dir: Option<PathBuf>,
}
impl Default for KernelConfig {
    fn default() -> Self {
        Self {
            harness_fuel: 32_000_000_000,
            probation_fuel: 10_000_000,
            eval_fuel: None,
            manifest: None,
            project_dir: None,
        }
    }
}

pub struct HarnessCheckpoint {
    pub id: SnapshotId,
    pub label: String,
    pub generation: Rc<Generation>,
    pub state_root: Value,
    pub globals: Vec<Option<Value>>,
    pub functions: Vec<bool>,
}
#[derive(PartialEq, Eq, Clone, Copy)]
enum Status {
    Confirmed,
    Probation,
}

// These compiler-side tables belong to a generation. Move them when switching
// branches. A checkpoint never copies the Core syntax trees or source texts.
struct ProjectImage {
    core: CoreProgram,
    sources: BTreeMap<String, String>,
    snapshot: Option<SnapshotId>,
    entry: Option<String>,
}
impl ProjectImage {
    fn take(s: &mut LiveSession) -> Self {
        Self {
            core: mem::take(&mut s.core),
            sources: mem::take(&mut s.sources),
            snapshot: s.active_snapshot.take(),
            entry: s.entry_module.take(),
        }
    }
    fn install(self, s: &mut LiveSession) {
        s.core = self.core;
        s.sources = self.sources;
        s.active_snapshot = self.snapshot;
        s.entry_module = self.entry;
    }
}

enum Boundary {
    Publish(Box<LiveSession>),
    Push(SnapshotId, String),
    Restore(Rc<HarnessCheckpoint>, bool),
    Confirm,
}

// Both ordinary automatic heap collection and explicit revision GC observe
// the same pins. Pushing a checkpoint never walks older checkpoints.
struct Checkpoints {
    good: Rc<HarnessCheckpoint>,
    stack: Vec<Rc<HarnessCheckpoint>>,
}
impl Checkpoints {
    fn iter(&self) -> impl Iterator<Item = &Rc<HarnessCheckpoint>> {
        self.stack.iter().chain(std::iter::once(&self.good))
    }
    fn values(&self) -> Vec<Value> {
        self.iter()
            .flat_map(|pin| {
                std::iter::once(pin.state_root).chain(pin.globals.iter().flatten().copied())
            })
            .collect()
    }
}

struct Control {
    config: KernelConfig,
    user: LiveSession,
    harness: LiveSession,
    state_root: Value,
    state_type: CoreType,
    status: Status,
    checkpoints: Rc<RefCell<Checkpoints>>,
    images: BTreeMap<GenId, ProjectImage>,
    next_id: u64,
    next_gen: u64,
    action: Option<Boundary>,
    outgoing_state: Option<Value>,
}

fn checkpoint(
    session: &LiveSession,
    state_root: Value,
    id: SnapshotId,
    label: String,
) -> Rc<HarnessCheckpoint> {
    let (globals, functions) = session.vm.checkpoint_slots();
    Rc::new(HarnessCheckpoint {
        id,
        label,
        generation: session.active_gen.clone(),
        state_root,
        globals,
        functions,
    })
}

impl Control {
    fn checkpoint_id(&mut self) -> SnapshotId {
        let id = SnapshotId(self.next_id);
        self.next_id += 1;
        id
    }

    fn pins(&mut self) {
        let s = &mut self.harness;
        s.transient_roots.clear();
        s.transient_roots.extend(self.outgoing_state);
        if let Some(Boundary::Publish(candidate)) = &self.action {
            s.transient_roots
                .extend(candidate.vm.checkpoint_slots().0.into_iter().flatten());
        }
        // Expose the current handler state via the same typed root inspection API.
        s.roots.insert(
            "state".into(),
            LiveRoot {
                name: "state".into(),
                value: self.state_root,
                ty: self.state_type.clone(),
                created_gen: s.active_gen.id,
                origin_revision: None,
            },
        );
        s.refresh_gc_roots();
    }

    fn restore(&mut self, pin: &Rc<HarnessCheckpoint>) {
        let s = &mut self.harness;
        if pin.generation.id != s.active_gen.id {
            let image = self
                .images
                .remove(&pin.generation.id)
                .expect("pinned project image");
            self.images.insert(s.active_gen.id, ProjectImage::take(s));
            image.install(s);
        }
        s.active_gen = pin.generation.clone();
        s.vm.restore_slots(pin.generation.table.clone(), &pin.globals, &pin.functions);
        self.outgoing_state = Some(self.state_root);
        self.state_root = pin.state_root;
        self.checkpoints.borrow_mut().good = pin.clone();
        self.status = Status::Confirmed;
        self.pins();
    }

    fn finish(&mut self, next: Value, clean_reply: bool) -> KResult<bool> {
        if self.action.is_none()
            && next == self.state_root
            && (self.status == Status::Confirmed || !clean_reply)
        {
            return Ok(false);
        }
        // A self-edit can return a newly captured value after its publication
        // RPC. Check that final state against the candidate before the swap.
        if next != self.state_root {
            if let Some(Boundary::Publish(candidate)) = &self.action {
                let schemes = candidate
                    .active_gen
                    .revisions
                    .iter()
                    .map(|(id, r)| (id.clone(), candidate.revisions[r].scheme.clone()))
                    .collect();
                let types = candidate.active_gen.types.keys().copied().collect();
                self.harness.roots.get_mut("state").unwrap().value = next;
                let obstacles =
                    super::obstacles::scan(&self.harness, &schemes, &types, &BTreeSet::new());
                self.harness.roots.get_mut("state").unwrap().value = self.state_root;
                if let Some(obstacle) = obstacles.first() {
                    self.action = None;
                    self.pins();
                    return Err(("live-obstacle", ops::condition(obstacle)));
                }
            }
        }
        self.state_root = next;
        let mut refresh = false;
        match self.action.take() {
            Some(Boundary::Publish(mut candidate)) => {
                self.images.insert(
                    self.harness.active_gen.id,
                    ProjectImage::take(&mut self.harness),
                );
                candidate.vm.heap = mem::take(&mut self.harness.vm.heap);
                self.harness = *candidate;
                self.status = Status::Probation;
            }
            Some(Boundary::Restore(pin, pop)) => {
                if pop {
                    self.checkpoints.borrow_mut().stack.pop();
                }
                self.restore(&pin);
                refresh = true;
            }
            Some(Boundary::Push(id, label)) => {
                let pin = checkpoint(&self.harness, next, id, label);
                let mut checkpoints = self.checkpoints.borrow_mut();
                checkpoints.stack.push(pin.clone());
                checkpoints.good = pin;
                self.status = Status::Confirmed;
            }
            Some(Boundary::Confirm) | None if self.status == Status::Probation && clean_reply => {
                let id = self.checkpoint_id();
                self.checkpoints.borrow_mut().good =
                    checkpoint(&self.harness, next, id, "confirmed".into());
                self.status = Status::Confirmed;
            }
            _ => {}
        }
        self.pins();
        Ok(refresh)
    }

    fn stage_harness(&mut self, args: &[Sexp], compiled_here: bool) -> KResult<String> {
        let [gen, _, _, _] = args else {
            return Err(invalid("expected generation, Core, metadata and root plan"));
        };
        self.stage_harness_with(number(gen)?, |candidate| {
            ops::run(candidate, None, "stage-and-commit", args, true, None)?;
            // A public raw Core submission can supply independent source metadata.
            // Check it against the compiler before publishing the staged image.
            if !compiled_here && !list(ops::sexp_arg(&args[2])?.as_ref())?.is_empty() {
                let sysroot = candidate
                    .sysroot
                    .clone()
                    .map_or_else(|| crate::project::discover_sysroot(None), Ok)
                    .map_err(|message| ("sysroot-error", message))?;
                let checked = SelfHostedFrontend::batch(&sysroot, candidate.cache_disabled)
                    .compile_entry(&candidate.sources, MAIN)
                    .map_err(|diagnostic| ("compile-error", diagnostic.to_string()))?;
                if checked.core != candidate.core {
                    return Err((
                        "metadata-mismatch",
                        "source metadata and supplied Core do not agree".into(),
                    ));
                }
            }
            Ok(())
        })
    }

    fn stage_harness_with(
        &mut self,
        expected: u64,
        stage: impl FnOnce(&mut LiveSession) -> KResult<()>,
    ) -> KResult<String> {
        let active = self.harness.active_gen.id.0;
        if expected != active {
            return Err((
                "stale-generation",
                format!("expected generation {expected}, active generation {active}"),
            ));
        }
        // Publication (unlike snapshotting) is transactional. Stage pure
        // initializers on a private heap; the suspended frames must survive GC
        // there, since the caller continues allocating after this RPC returns.
        let mut candidate = self.harness.clone();
        candidate
            .transient_roots
            .extend(candidate.vm.detach_evaluator());
        // GlobalIds are never reused between branches. An older table can
        // predate names allocated in a branch which has since been rewound.
        {
            let gen = Rc::make_mut(&mut candidate.active_gen);
            let table = Rc::make_mut(&mut gen.table);
            table
                .names
                .resize(candidate.global_slots.len(), DefId(String::new()));
            table.code.resize(candidate.global_slots.len(), 0);
            for (name, gid) in &candidate.global_slots {
                table.names[gid.0 as usize] = name.clone();
            }
        }
        let io = candidate.vm.host_io.clone();
        candidate.vm.set_host_io(Rc::new(InitializerIo));
        stage(&mut candidate)?;
        candidate.vm.set_host_io(io);
        if ChannelAbi::read(&candidate.core)? != ChannelAbi::read(&self.harness.core)? {
            return Err((
                "harness-abi",
                "incompatible retained wire channel types".into(),
            ));
        }
        let new_id = self.next_gen;
        self.next_gen += 1;
        Rc::make_mut(&mut candidate.active_gen).id = GenId(new_id);
        // The staged heap is a superset of the running heap at this exact
        // safepoint. Use it for the rest of the call, preserving new-state
        // allocations as well as handles allocated by the initializers.
        self.harness.vm.heap = mem::take(&mut candidate.vm.heap);
        self.harness.vm.code_store = candidate.vm.code_store.clone();
        self.harness.revisions.clone_from(&candidate.revisions);
        self.harness.snapshots.clone_from(&candidate.snapshots);
        self.harness.next_snapshot = candidate.next_snapshot;
        self.harness
            .global_slots
            .clone_from(&candidate.global_slots);
        candidate.transient_roots.clear();
        self.action = Some(Boundary::Publish(Box::new(candidate)));
        self.pins();
        Ok(format!("(gen {new_id})"))
    }

    fn retention_query(&mut self, op: &str, args: &[Sexp]) -> KResult<String> {
        let checkpoints = self.checkpoints.borrow();
        let session = &mut self.harness;
        session.pinned_generations.extend(
            checkpoints
                .iter()
                .map(|p| (p.generation.id, p.generation.clone())),
        );
        if let Some(Boundary::Publish(p)) = &self.action {
            session
                .pinned_generations
                .insert(p.active_gen.id, p.active_gen.clone());
        }
        // Preserve source tables for metadata-only snapshots whose installed
        // revisions all predate the snapshot. Release other inactive images.
        self.images
            .retain(|g, _| session.pinned_generations.contains_key(g));
        let result = if op == "gc-revisions" && args.is_empty() {
            let saved: Vec<_> = self
                .images
                .values()
                .filter_map(|i| i.snapshot)
                .filter_map(|id| session.snapshots.remove_entry(&id))
                .collect();
            let mut report = session.gc_revisions();
            session.snapshots.extend(saved);
            report.live_snapshots = session.snapshots.len();
            Ok(super::kernel_wire::reclaim(&report))
        } else {
            for p in checkpoints.iter() {
                let name = format!("snapshot/{}/state", p.id.0);
                session.roots.insert(
                    name.clone(),
                    LiveRoot {
                        name,
                        value: p.state_root,
                        ty: self.state_type.clone(),
                        created_gen: p.generation.id,
                        origin_revision: None,
                    },
                );
            }
            let result = ops::run(session, None, op, args, true, None);
            for p in checkpoints.iter() {
                session.roots.remove(&format!("snapshot/{}/state", p.id.0));
            }
            result
        };
        session.pinned_generations.clear();
        session.refresh_gc_roots();
        result
    }

    fn rpc(&mut self, form: &Sexp) -> KResult<String> {
        let [tag, op, args @ ..] = list(form)? else {
            return Err(invalid("expected (kreq op ...)"));
        };
        if tag.atom() != Some("kreq") {
            return Err(invalid("expected kreq"));
        }
        let op = op
            .atom()
            .ok_or_else(|| invalid("expected operation name"))?;
        let (harness, args) = if targeted(op) {
            let (target, rest) = args
                .split_first()
                .ok_or_else(|| invalid("expected target"))?;
            match string(target)? {
                "user" => (false, rest),
                "harness" => (true, rest),
                _ => return Err(invalid("expected user or harness target")),
            }
        } else {
            (false, args)
        };
        if self.action.is_some()
            && (matches!(op, "stage-harness-module" | "stage-harness-project")
                || harness && op == "stage-and-commit"
                || matches!(
                    op,
                    "snapshot-push" | "snapshot-pop" | "snapshot-switch" | "harness-confirm"
                ))
        {
            return Err((
                "pending-transition",
                "a harness transition is already staged for this request boundary".into(),
            ));
        }
        match (op, args) {
            ("stage-and-commit", _) if harness => self.stage_harness(args, false),
            ("stage-harness-project", _) => self.stage_harness(args, true),
            ("gc-revisions" | "why-live", _) if harness => self.retention_query(op, args),
            ("stage-harness-module", _) => self.stage_harness_module(args),
            ("harness-module", [owner]) => self.harness_module(owner),
            ("harness-sources", [owner]) => {
                let name = string(owner)?;
                let module =
                    self.harness.active_gen.modules.get(name).ok_or_else(|| {
                        ("unknown-module", format!("unknown harness module {name}"))
                    })?;
                Ok(format!(
                    "(gen {}) (path {}) {}",
                    self.harness.active_gen.id.0,
                    quote(module.path.as_deref().unwrap_or(name)),
                    ops::sources(&self.harness)
                ))
            }
            ("snapshot-list", []) => Ok(format!(
                "(snapshots {})",
                super::kernel_wire::list(self.checkpoints.borrow().stack.iter().map(|p| format!(
                    "({} {} {} confirmed)",
                    p.id.0,
                    p.generation.id.0,
                    quote(&p.label)
                )))
            )),
            ("snapshot-push", [label]) => {
                let label = string(label)?.to_owned();
                let id = self.checkpoint_id();
                self.action = Some(Boundary::Push(id, label));
                Ok(format!(
                    "(snapshot {}) (gen {})",
                    id.0, self.harness.active_gen.id.0
                ))
            }
            ("snapshot-switch", [id]) => {
                let id = SnapshotId(number(id)?);
                let pin = self
                    .checkpoints
                    .borrow()
                    .stack
                    .iter()
                    .find(|p| p.id == id)
                    .ok_or_else(|| ("unknown-snapshot", format!("unknown snapshot {}", id.0)))?
                    .clone();
                self.select(pin, false)
            }
            ("snapshot-pop", []) => {
                let pin = self
                    .checkpoints
                    .borrow()
                    .stack
                    .last()
                    .ok_or_else(|| ("no-rollback-target", "snapshot stack is empty".into()))?
                    .clone();
                self.select(pin, true)
            }
            ("harness-confirm", []) => {
                self.action = Some(Boundary::Confirm);
                Ok(format!("(gen {})", self.harness.active_gen.id.0))
            }
            ("journal-read" | "journal-append" | "journal-compact", _) => {
                journal(op, args, &self.config)
            }
            _ if harness => ops::run(&mut self.harness, None, op, args, true, None),
            _ => ops::run(
                &mut self.user,
                self.config.manifest.as_ref(),
                op,
                args,
                false,
                self.config.eval_fuel,
            ),
        }
    }
    fn select(&mut self, pin: Rc<HarnessCheckpoint>, pop: bool) -> KResult<String> {
        let reply = format!("(snapshot {}) (gen {})", pin.id.0, pin.generation.id.0);
        self.action = Some(Boundary::Restore(pin, pop));
        Ok(reply)
    }
}

// Harness constants include tools whose handlers perform I/O, and compiler
// tables with unreachable panic branches. Run their eager initialization with
// no host capabilities. A trap aborts the staged generation before publication.
struct InitializerIo;
impl HostIo for InitializerIo {
    fn capture_in_vm_buffer(&self) -> bool {
        false
    }
    fn read_file(&self, path: &str) -> std::result::Result<String, HostError> {
        SandboxHostIo.read_file(path)
    }
    fn write_file(&self, path: &str, text: &str) -> std::result::Result<(), HostError> {
        SandboxHostIo.write_file(path, text)
    }
    fn read_bytes(&self, path: &str) -> std::result::Result<Vec<u8>, HostError> {
        SandboxHostIo.read_bytes(path)
    }
    fn write_bytes(&self, path: &str, data: &[u8]) -> std::result::Result<(), HostError> {
        SandboxHostIo.write_bytes(path, data)
    }
    fn is_file(&self, path: &str) -> std::result::Result<bool, HostError> {
        SandboxHostIo.is_file(path)
    }
    fn read_line(&self) -> std::result::Result<Option<String>, String> {
        SandboxHostIo.read_line()
    }
    fn write_stdout(&self, _: &str) -> std::result::Result<(), String> {
        Err("live purity: harness initializer attempted output".into())
    }
    fn write_stderr(&self, _: &str) -> std::result::Result<(), String> {
        Err("live purity: harness initializer attempted output".into())
    }
}
pub struct KernelHostIo {
    control: Weak<RefCell<Control>>,
    pending: Rc<Cell<bool>>,
    clean: Cell<bool>,
    refreshing: Cell<bool>,
    read_vm: RefCell<Option<Sexp>>,
    replies: RefCell<VecDeque<String>>,
}
impl KernelHostIo {
    fn reply(&self, result: KResult<String>) {
        if result.is_err() {
            self.clean.set(false);
        }
        self.replies.borrow_mut().push_back(match result {
            Ok(body) => format!("(kok {body})"),
            Err((code, msg)) => format!("(kerr {code} {})", quote(&msg)),
        });
    }
    fn service(&self, vm: &mut Vm) {
        let Some(form) = self.read_vm.take() else {
            return;
        };
        let control = self.control.upgrade().expect("active kernel");
        let mut c = control.borrow_mut();
        mem::swap(vm, &mut c.harness.vm);
        self.reply(c.rpc(&form));
        mem::swap(vm, &mut c.harness.vm);
    }
}
impl HostIo for KernelHostIo {
    fn capture_in_vm_buffer(&self) -> bool {
        false
    }
    fn read_file(&self, path: &str) -> std::result::Result<String, HostError> {
        SandboxHostIo.read_file(path)
    }
    fn write_file(&self, path: &str, text: &str) -> std::result::Result<(), HostError> {
        SandboxHostIo.write_file(path, text)
    }
    fn read_bytes(&self, path: &str) -> std::result::Result<Vec<u8>, HostError> {
        SandboxHostIo.read_bytes(path)
    }
    fn write_bytes(&self, path: &str, data: &[u8]) -> std::result::Result<(), HostError> {
        SandboxHostIo.write_bytes(path, data)
    }
    fn is_file(&self, path: &str) -> std::result::Result<bool, HostError> {
        SandboxHostIo.is_file(path)
    }
    fn write_stderr(&self, _: &str) -> std::result::Result<(), String> {
        Ok(())
    }
    fn write_stdout(&self, text: &str) -> std::result::Result<(), String> {
        let form = match parse_one(text) {
            Ok(f) => f,
            Err(e) => {
                self.reply(Err(e));
                return Ok(());
            }
        };
        if self.refreshing.get()
            && !matches!(list(&form),Ok([k,op, ..]) if k.atom()==Some("kreq") && matches!(op.atom(),Some("user-summary" | "journal-read")))
        {
            self.reply(Err(invalid(
                "only user-summary and journal-read are available during a view refresh",
            )));
            return Ok(());
        }
        // Operations on the running heap borrow it once the print primitive's
        // operands are back on the VM stack, before the next Gneiss instruction.
        if needs_harness_vm(&form) {
            self.read_vm.replace(Some(form));
            self.pending.set(true);
        } else {
            let c = self.control.upgrade().ok_or("kernel closed")?;
            self.reply(c.borrow_mut().rpc(&form));
        }
        Ok(())
    }
    fn read_line(&self) -> std::result::Result<Option<String>, String> {
        Ok(self.replies.borrow_mut().pop_front())
    }
}

pub struct HarnessKernel {
    channel: ChannelAbi,
    transport: &'static str,
    control: Rc<RefCell<Control>>,
    io: Rc<KernelHostIo>,
    // The live VM is parked in its session between calls. This empty slot
    // lets host callbacks borrow the session without a reentrant RefCell borrow.
    evaluator: Vm,
    access: HostAccess,
    cancel: Arc<AtomicBool>,
    shutdown: bool,
}

impl HarnessKernel {
    /// Load the verified harness for this sysroot and initialize its User VM view.
    pub fn boot(
        user: LiveSession,
        sysroot: &crate::project::Sysroot,
        config: KernelConfig,
    ) -> Result<Self> {
        let project = load_harness(sysroot, user.cache_disabled)?;
        let mut kernel = Self::new(user, project, config)?;
        kernel.control.borrow_mut().harness.sysroot = Some(sysroot.clone());
        kernel
            .refresh()
            .map_err(|(_, message)| Diagnostic::new(Span::default(), message))?;
        Ok(kernel)
    }

    /// Install a cached compilation. Verification and live purity checks also
    /// run on this entry point before either VM is exposed to the transport.
    pub fn new(
        mut user: LiveSession,
        project: CompiledProject,
        config: KernelConfig,
    ) -> Result<Self> {
        validate_compiled_project(&project)?;
        let state_type =
            check_abi(&project.core).map_err(|(_, m)| Diagnostic::new(Span::default(), m))?;
        let channel = ChannelAbi::read(&project.core)
            .map_err(|(_, m)| Diagnostic::new(Span::default(), m))?;
        let mut harness = LiveSession::empty(user.frontend.clone());
        harness.sysroot.clone_from(&user.sysroot);
        harness.cache_disabled = user.cache_disabled;
        let sources = project
            .sources
            .iter()
            .map(|f| (f.path.to_string_lossy().into_owned(), f.text.clone()))
            .collect();
        let cancel = Arc::new(AtomicBool::new(false));
        harness.vm.cancel = Some(cancel.clone());
        harness.vm.fuel = Some(config.harness_fuel);
        harness.vm.set_host_io(Rc::new(InitializerIo));
        harness.stage_publication(sources, project)?;
        user.vm
            .cancel
            .get_or_insert_with(|| Arc::new(AtomicBool::new(false)));
        user.vm.set_host_io(Rc::new(crate::vm::host_io::LiveHostIo));
        let state_root = harness
            .vm
            .global(&entry("init-state"))
            .expect("checked harness ABI");
        let good = checkpoint(&harness, state_root, SnapshotId(0), "boot".into());
        let checkpoints = Rc::new(RefCell::new(Checkpoints {
            good,
            stack: Vec::new(),
        }));
        let trace = checkpoints.clone();
        harness.vm.checkpoint_roots = Some(Rc::new(move || trace.borrow().values()));
        let control = Rc::new(RefCell::new(Control {
            config,
            user,
            harness,
            state_root,
            state_type,
            checkpoints,
            status: Status::Confirmed,
            images: BTreeMap::new(),
            next_id: 1,
            next_gen: 2,
            action: None,
            outgoing_state: None,
        }));
        control.borrow_mut().pins();
        let io = Rc::new(KernelHostIo {
            control: Rc::downgrade(&control),
            pending: Rc::new(Cell::new(false)),
            clean: Cell::new(true),
            refreshing: Cell::new(false),
            read_vm: RefCell::default(),
            replies: RefCell::default(),
        });
        let service = io.clone();
        let access = HostAccess {
            pending: io.pending.clone(),
            service: Rc::new(move |vm| service.service(vm)),
        };
        Ok(Self {
            control,
            io,
            access,
            channel,
            transport: "stdio",
            evaluator: Vm::new_live(CodeStore::default(), Rc::default()),
            cancel,
            shutdown: false,
        })
    }

    pub(super) fn set_transport(&mut self, name: &'static str) {
        self.transport = name;
    }

    pub fn with_user<T>(&self, read: impl FnOnce(&LiveSession) -> T) -> T {
        read(&self.control.borrow().user)
    }
    pub fn with_harness<T>(&self, read: impl FnOnce(&LiveSession) -> T) -> T {
        read(&self.control.borrow().harness)
    }
    pub(super) fn shutdown_requested(&self) -> bool {
        self.shutdown
    }

    fn load_sources(
        &mut self,
        sources: &BTreeMap<String, String>,
    ) -> std::result::Result<(), String> {
        let pairs = kernel_wire::list(
            sources
                .iter()
                .map(|(path, source)| format!("({} {})", quote(path), quote(source))),
        );
        let replies = self.handle_wire_request(&format!("(req 0 load-project (sources {pairs}))"));
        if replies.len() == 1 && successful_reply(&replies[0], 0) {
            Ok(())
        } else {
            Err(replies.join("\n"))
        }
    }

    /// Publish a new user's sources using the same Gneiss policy as subsequent
    /// edits. A readable broken entry starts in the usable default generation
    /// and opens candidate 1 against that generation.
    pub fn load_initial_project(
        &mut self,
        sources: &BTreeMap<String, String>,
    ) -> std::result::Result<(), String> {
        self.load_sources(sources)?;
        if self.with_user(|user| user.active_gen.id.0 != 0) {
            return Ok(());
        }
        {
            let mut control = self.control.borrow_mut();
            control.state_root = control
                .harness
                .vm
                .global(&entry("init-state"))
                .expect("checked harness ABI");
            control.user.candidate_pins.clear();
            control.pins();
        }
        self.refresh()
            .map_err(|(kind, message)| format!("{kind}: {message}"))?;
        self.load_sources(&BTreeMap::from([("user".into(), "(module user)\n".into())]))?;
        if self.with_user(|user| user.active_gen.id.0 == 0) {
            return Err("default user module failed to publish".into());
        }
        self.load_sources(sources)
    }

    fn cancel_token(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    fn evaluate<T>(&mut self, f: impl FnOnce(&mut Vm, Value) -> KResult<T>) -> KResult<T> {
        let state_root = {
            let mut control = self.control.borrow_mut();
            mem::swap(&mut self.evaluator, &mut control.harness.vm);
            self.evaluator.fuel = Some(match control.status {
                Status::Probation => control.config.probation_fuel,
                Status::Confirmed => control.config.harness_fuel,
            });
            control.state_root
        };
        self.io.replies.borrow_mut().clear();
        self.io.clean.set(true);
        self.evaluator.host_access = Some(self.access.clone());
        self.evaluator.set_host_io(self.io.clone());
        let result = f(&mut self.evaluator, state_root);
        self.evaluator.host_access = None;
        mem::swap(
            &mut self.control.borrow_mut().harness.vm,
            &mut self.evaluator,
        );
        result
    }

    fn refresh(&mut self) -> KResult<()> {
        self.io.refreshing.set(true);
        let outgoing = self.control.borrow_mut().outgoing_state.take();
        let result = self.evaluate(|vm, restored| {
            let mut state = restored;
            if let (Some(outgoing), Some(merge)) =
                (outgoing, vm.global(&entry("preserve-user-session")))
            {
                let f = vm.call(merge, outgoing).map_err(runtime_error)?;
                state = vm.call(f, restored).map_err(runtime_error)?;
            }
            call(vm, "refresh-user-view", state)
        });
        self.io.refreshing.set(false);
        let state = result?;
        let mut c = self.control.borrow_mut();
        c.state_root = state;
        c.pins();
        Ok(())
    }

    fn rollback_wire(&mut self, id: i64) -> String {
        let pin = self.control.borrow().checkpoints.borrow().good.clone();
        self.control.borrow_mut().restore(&pin);
        match self.refresh() {
            Ok(()) => format!(
                "(res {id} (ok (rolled-back (gen {}) (snapshot {}))))",
                pin.generation.id.0, pin.id.0
            ),
            Err(e) => wire_error(id, e),
        }
    }

    pub fn handle_wire_request(&mut self, wire: &str) -> Vec<String> {
        if let Some((id, "host-rollback", rest)) = wire_header(wire) {
            if rest.trim() == ")" {
                return vec![self.rollback_wire(id)];
            }
        }
        self.handle_request_with_boundary(wire, || true)
    }

    fn handle_request_with_boundary(
        &mut self,
        wire: &str,
        finish: impl FnOnce() -> bool,
    ) -> Vec<String> {
        let header = wire_header(wire);
        let id = header.map_or(0, |h| h.0);
        let channel_abi = self.channel;
        let transport = self.transport;
        let result = self.evaluate(|vm, state| {
            let f = call(vm, "handle-request", state)?;
            let name = vm.string(transport);
            let channel = vm.heap.alloc(Object::Adt(channel_abi.channel, vec![name]));
            let f = vm.call(f, channel).map_err(runtime_error)?;
            let request = vm.string(wire);
            let pair = vm.call(f, request).map_err(runtime_error)?;
            let Object::Adt(_, fields) = object(vm, pair)? else {
                return Err(invalid("expected handler result pair"));
            };
            let [state, outputs] = fields[..] else {
                return Err(invalid("expected handler result pair"));
            };
            let Object::Vector(outputs) = object(vm, outputs)? else {
                return Err(invalid("expected handler outputs"));
            };
            let outputs = channel_abi.frames(vm, outputs, transport)?;
            Ok((state, outputs))
        });
        if !finish() {
            let mut c = self.control.borrow_mut();
            c.action = None;
            c.pins();
            return vec![];
        }
        match result {
            Ok((next, outputs)) => {
                // A handled wire error (including a rejected self-edit) does
                // not establish a new recovery point.
                let clean = self.io.clean.get()
                    && (self.control.borrow().status == Status::Confirmed
                        || outputs.iter().any(|out| successful_reply(out, id)));
                let refresh = match self.control.borrow_mut().finish(next, clean) {
                    Ok(refresh) => refresh,
                    Err(e) => return vec![wire_error(id, e)],
                };
                if refresh {
                    if let Err(e) = self.refresh() {
                        return vec![wire_error(id, e)];
                    }
                }
                self.shutdown |= matches!(header, Some((_, "shutdown", _)))
                    && outputs.iter().any(|reply| successful_reply(reply, id));
                outputs
            }
            Err(e) => {
                let mut c = self.control.borrow_mut();
                c.action = None;
                if c.status == Status::Probation && e.0 == "harness-trap" {
                    let pin = c.checkpoints.borrow().good.clone();
                    c.restore(&pin);
                    drop(c);
                    if let Err(e) = self.refresh() {
                        return vec![wire_error(id, e)];
                    }
                    return vec![wire_error(id,("harness-rolled-back","harness revision failed or exhausted fuel; rolled back to last known-good generation".into()))];
                }
                c.pins();
                vec![wire_error(id, e)]
            }
        }
    }
}
fn call(vm: &mut Vm, name: &str, arg: Value) -> KResult<Value> {
    let f = vm
        .global(&entry(name))
        .ok_or_else(|| invalid("missing harness entry"))?;
    vm.call(f, arg).map_err(runtime_error)
}
fn runtime_error(e: crate::vm::vm::Trap) -> (&'static str, String) {
    ("harness-trap", e.to_string())
}
fn object(vm: &Vm, v: Value) -> KResult<&Object> {
    if let Value::Heap(id) = v {
        if let Some(obj) = vm.heap.get_opt(id) {
            return Ok(obj);
        }
    }
    Err(invalid("expected heap object from harness"))
}
fn wire_error(id: i64, (code, msg): (&str, String)) -> String {
    format!("(res {id} (err {code} {}))", quote(&msg))
}

/// Select the image by content across the harness and compiler dependency graphs.
pub fn compile_harness(sysroot: &crate::project::Sysroot) -> Result<CompiledProject> {
    load_harness(sysroot, false)
}

fn load_harness(sysroot: &crate::project::Sysroot, no_cache: bool) -> Result<CompiledProject> {
    use crate::{cache, core::sexp, harness_image};
    let diagnostic = |message| Diagnostic::new(Span::default(), message);
    let inputs = harness_image::inputs(sysroot).map_err(diagnostic)?;
    let dir = cache::cache_dir(no_cache);
    let core = if let Some(core) = dir
        .as_ref()
        .and_then(|d| cache::load_verified(d, &inputs.key))
    {
        core
    } else {
        let core = if inputs.key == include_str!(concat!(env!("OUT_DIR"), "/harness.key")) {
            sexp::parse_core(0, include_str!(concat!(env!("OUT_DIR"), "/harness.core")))?
        } else {
            sexp::parse_core(0, &inputs.compile(dir.as_deref()).map_err(diagnostic)?)?
        };
        verify::verify(&core)?;
        if let Some(dir) = &dir {
            cache::store_atomic(dir, &inputs.key, &core);
        }
        core
    };
    CompiledProject::from_core_sources(core, MAIN.into(), inputs.sources)
}
mod ops {
    include!("kernel_user.rs");
    use crate::{
        core::{ir::*, sexp, verify},
        diag::Diagnostic,
        live::{self, kernel_wire as wire, *},
        syntax::lexer::{Delimiter, Sexp, SexpKind},
        vm::{
            bytecode::RevisionId,
            compile,
            heap::{GcId, Object, Value},
            host_io::{HostError, HostIo, SandboxHostIo},
            vm::{Trap, Vm},
        },
    };
    use std::{
        cell::RefCell,
        collections::{BTreeMap, BTreeSet},
        rc::Rc,
    };

    use super::{invalid, list as seq, number, parse_one, string};

    type Error = (&'static str, String);
    type Result<T> = std::result::Result<T, Error>;
    fn diagnostic(d: Diagnostic) -> Error {
        ("invalid-core", d.to_string())
    }
    fn trap(t: Trap) -> Error {
        ("runtime-trap", t.to_string())
    }

    fn optional(s: &Sexp) -> Result<Option<&str>> {
        if s.atom() == Some("nil") {
            Ok(None)
        } else {
            string(s).map(Some)
        }
    }
    pub(super) fn sexp_arg(s: &Sexp) -> Result<std::borrow::Cow<'_, Sexp>> {
        if let SexpKind::Lit(Literal::String(raw)) = &s.kind {
            Ok(std::borrow::Cow::Owned(parse_one(raw)?))
        } else {
            Ok(std::borrow::Cow::Borrowed(s))
        }
    }
    fn guard(session: &LiveSession, expected: &Sexp) -> Result<()> {
        let expected = number(expected)?;
        let active = session.active_gen.id.0;
        if expected == active {
            Ok(())
        } else {
            Err((
                "stale-generation",
                format!("expected generation {expected}, active generation {active}"),
            ))
        }
    }

    // Preserve nominal identities and quantified variable IDs across the host boundary.
    fn type_sexp(ty: &CoreType) -> String {
        match ty {
            CoreType::Prim(p) => format!("{p:?}"),
            CoreType::Var(v) => wire::field("var", v.0),
            CoreType::Vec(t) => wire::field("vec", type_sexp(t)),
            CoreType::IntMap(t) => wire::field("int-map", type_sexp(t)),
            CoreType::StrMap(t) => wire::field("str-map", type_sexp(t)),
            CoreType::Fun(a, b) => format!("(fun {} {})", type_sexp(a), type_sexp(b)),
            CoreType::Adt(id, args) => format!(
                "(adt {} {})",
                wire::quote(&id.0.to_string()),
                wire::list(args.iter().map(type_sexp))
            ),
        }
    }
    fn roots(s: &LiveSession) -> String {
        wire::field(
            "roots",
            wire::list(s.roots.values().map(|r| {
                let gc = match r.value {
                    Value::Heap(id) => format!(
                        "({} {})",
                        id.0,
                        wire::unsigned(s.vm.heap.alloc_generation(id).unwrap())
                    ),
                    _ => "nil".into(),
                };
                format!(
                    "({} {} {} {})",
                    wire::quote(&r.name),
                    type_sexp(&r.ty),
                    gc,
                    r.origin_revision
                        .map_or_else(|| "nil".into(), |r| wire::unsigned(r.0))
                )
            })),
        )
    }
    pub(super) fn sources(s: &LiveSession) -> String {
        wire::field(
            "sources",
            wire::list(
                s.sources
                    .iter()
                    .map(|(k, v)| format!("({} {})", wire::quote(k), wire::quote(v))),
            ),
        )
    }
    pub(super) fn summary(s: &LiveSession) -> String {
        let revisions = wire::list(
            s.active_gen
                .revisions
                .iter()
                .map(|(def, r)| format!("({} {})", wire::quote(&def.0), r.0 as i64)),
        );
        let schemes = wire::list(s.roots.values().map(|r| {
            let mut vars = BTreeSet::new();
            crate::types::lower::free(&r.ty, &mut vars);
            let scheme = TypeScheme {
                vars: vars.into_iter().collect(),
                body: r.ty.clone(),
            };
            format!(
                "({} {})",
                wire::quote(&r.name),
                frontend::scheme_doc(&scheme)
            )
        }));
        format!("(gen {}) (modules {}) {} {} (entry {}) (frontend {}) (revisions {revisions}) (root-schemes {schemes}) (search-roots {})",
            s.active_gen.id.0, wire::list(s.active_gen.modules.keys().map(|m| wire::quote(m))),
            roots(s), sources(s), wire::quote(s.entry_module.as_deref().unwrap_or("")),
            if s.frontend.is_seed() { "seed" } else { "self" },
            wire::list(s.search_roots.iter().map(|p| wire::quote(&p.to_string_lossy())))
        )
    }
    fn get_root<'a>(s: &'a LiveSession, name: &str) -> Result<&'a LiveRoot> {
        s.roots
            .get(name)
            .ok_or_else(|| ("unknown-root", format!("unknown root {name}")))
    }

    // Core-only edits can reuse source metadata in memory. Durable publication requires
    // sources that independently compile to the exact revisions the manifest will restore.
    fn prepare_project(
        session: &LiveSession,
        core: CoreProgram,
        meta: &Sexp,
        durable: bool,
        harness: bool,
        seed_sources: bool,
    ) -> Result<(BTreeMap<String, String>, CompiledProject)> {
        let meta = sexp_arg(meta)?;
        let fields = seq(&meta)?;
        let sources = match fields {
            [] => session.sources.clone(),
            [tag, entries] if tag.atom() == Some("sources") => {
                let mut sources = BTreeMap::new();
                for pair in seq(entries)? {
                    let [key, val] = seq(pair)? else {
                        return Err(invalid("expected (path source)"));
                    };
                    if sources
                        .insert(string(key)?.into(), string(val)?.into())
                        .is_some()
                    {
                        return Err(invalid("duplicate source path"));
                    }
                }
                sources
            }
            _ => return Err(invalid("expected () or (sources ((path source) ...))")),
        };
        let project =
            if !fields.is_empty() && (harness || (!durable && !session.frontend.is_seed())) {
                // The in-process Gneiss compiler assigns file IDs in path order.
                // Rich editor metadata remains a typed value in that same VM.
                let files = sources
                    .iter()
                    .map(|(path, text)| crate::resolve::SourceFile {
                        path: path.into(),
                        text: text.clone(),
                    })
                    .collect();
                CompiledProject::from_core_sources(
                    core,
                    session.entry_module.clone().unwrap_or_default(),
                    files,
                )
                .map_err(diagnostic)?
            } else if durable || !fields.is_empty() {
                let mut project = session
                    .frontend
                    .compile_project(&sources)
                    .map_err(diagnostic)?;
                if seed_sources {
                    verify::verify(&core).map_err(diagnostic)?;
                } else if project.core != core {
                    return Err((
                        "metadata-mismatch",
                        "source metadata and supplied Core do not agree".into(),
                    ));
                }
                if !seed_sources {
                    project.core = core;
                }
                project
            } else {
                let files = session
                    .active_snapshot
                    .and_then(|id| session.snapshots.get(&id))
                    .map(|snap| snap.files.values().cloned().collect())
                    .unwrap_or_default();
                CompiledProject {
                    core,
                    sources: files,
                    modules: session.active_gen.modules.clone(),
                    type_metadata: session.active_gen.type_metadata.clone(),
                    entry: session.entry_module.clone().unwrap_or_default(),
                }
            };
        validate_compiled_project(&project).map_err(diagnostic)?;
        if !harness {
            check_purity(&project.core).map_err(diagnostic)?;
        }
        for ty in &project.core.types {
            if let Some(old) = session.active_gen.types.get(&ty.id) {
                if old.ctors != ty.ctors || old.params != ty.params || old.name != ty.name {
                    return Err((
                        "incompatible-type",
                        format!(
                            "type identity {} reused with a different declaration",
                            ty.id.0
                        ),
                    ));
                }
            }
        }
        Ok((sources, project))
    }
    pub(super) fn condition(c: &Condition) -> String {
        match c {
            Condition::LiveClosureObstacle { reason, .. } => reason.clone(),
            Condition::LiveValueObstacle {
                root, type_name, ..
            } => format!("incompatible live root {root} retains removed type {type_name}"),
            Condition::CompileError { diagnostic } => diagnostic.to_string(),
            Condition::IncompatibleCaller {
                def_id,
                changed_target,
                ..
            } => format!("{} depends on incompatible {}", def_id.0, changed_target.0),
        }
    }
    fn obstacle(c: &Condition) -> String {
        match c {
            Condition::LiveValueObstacle {
                root,
                path,
                gc_id,
                old_type_id,
                type_name,
            } => format!(
                "(value {} {} {} {} {})",
                wire::quote(root),
                wire::gc(*gc_id),
                wire::path(path),
                wire::quote(&old_type_id.0.to_string()),
                wire::quote(type_name)
            ),
            Condition::LiveClosureObstacle {
                root,
                path,
                gc_id,
                revision,
                def_id,
                changed_target,
                reason,
            } => {
                let target = match changed_target {
                    ObstacleTarget::Def(d) => wire::field("def", wire::quote(&d.0)),
                    ObstacleTarget::Type(t) => {
                        wire::field("type-id", wire::quote(&t.0.to_string()))
                    }
                };
                format!(
                    "(closure {} {} {} {} {} {} {})",
                    wire::quote(root),
                    wire::gc(*gc_id),
                    wire::path(path),
                    wire::quote(&revision.0.to_string()),
                    def_id
                        .as_ref()
                        .map_or_else(|| "nil".into(), |d| wire::quote(&d.0)),
                    target,
                    wire::quote(reason)
                )
            }
            _ => unreachable!("heap scan only returns live obstacles"),
        }
    }
    struct StageOptions {
        harness: bool,
        seed_sources: bool,
        eval_fuel: Option<u64>,
    }
    fn stage(
        s: &mut LiveSession,
        persist: Option<&ManifestStore>,
        core: &Sexp,
        metadata: &Sexp,
        plan: &Sexp,
        opts: StageOptions,
    ) -> Result<String> {
        let StageOptions {
            harness,
            seed_sources,
            eval_fuel,
        } = opts;
        let core = sexp::parse_core(0, string(core)?).map_err(diagnostic)?;
        if harness {
            super::check_abi(&core)?;
            let id = super::entry("init-state");
            let active = &s.revisions[&s.active_gen.revisions[&id]].scheme;
            let next = core
                .defs
                .iter()
                .find(|d| d.id == id)
                .expect("checked harness ABI");
            if !compatible_schemes(active, &next.scheme) {
                return Err((
                    "harness-abi",
                    "incompatible retained harness state type".into(),
                ));
            }
        }
        let (sources, project) =
            prepare_project(s, core, metadata, persist.is_some(), harness, seed_sources)?;
        let plan = sexp_arg(plan)?;
        let mut changed_roots = BTreeSet::new();
        let mut replacements = BTreeMap::new();
        for action in seq(&plan)? {
            let (tag, name, tail) = match seq(action)? {
                [tag, name, tail @ ..] => (tag.atom(), string(name)?, tail),
                _ => return Err(invalid("root plan action needs a root name")),
            };
            get_root(s, name)?;
            if harness && name == "state" {
                return Err(invalid("handler returns the replacement harness state"));
            }
            if !changed_roots.insert(name.to_owned()) {
                return Err(invalid("duplicate root plan action"));
            }
            match (tag, tail) {
                (Some("release"), []) => (),
                (Some("replace"), [core, entry, inputs, fuel]) => {
                    replacements
                        .insert(name, (string(core)?, string(entry)?, inputs, number(fuel)?));
                }
                _ => {
                    return Err(invalid(
                        "expected (release name) or (replace name core entry inputs fuel)",
                    ))
                }
            }
        }
        let schemes = project
            .core
            .defs
            .iter()
            .map(|d| (d.id.clone(), d.scheme.clone()))
            .collect();
        let types = project.core.types.iter().map(|t| t.id).collect();
        if let Some(c) = live::obstacles::scan(s, &schemes, &types, &changed_roots).first() {
            return Err(("live-obstacle", condition(c)));
        }
        // Harness initializers stay fuel-bounded for rollback safety; user module
        // initializers honor the configured REPL eval budget (default unlimited).
        let publish = |session: &mut LiveSession| -> Result<String> {
            let old_fuel = session.vm.fuel;
            if harness {
                session.vm.fuel.get_or_insert(10_000_000);
            } else {
                session.vm.fuel = eval_fuel;
            }
            let result = session.stage_publication(sources, project);
            session.vm.fuel = old_fuel;
            let PublishOutcome::Published {
                new_gen,
                updated_defs,
                unchanged_defs,
            } = result.map_err(diagnostic)?
            else {
                return Err(invalid("verified publication did not install a generation"));
            };
            let ids = |defs: &[DefId]| wire::list(defs.iter().map(|d| wire::quote(&d.0)));
            let reply = format!(
                "(gen {}) (updated-defs {}) (unchanged-defs {})",
                new_gen.0,
                ids(&updated_defs),
                ids(&unchanged_defs)
            );
            session.roots.retain(|n, _| !changed_roots.contains(n));
            session.refresh_gc_roots();
            Ok(reply)
        };
        // Releases alone cannot fail after publication. Replacements and persistence
        // use a private candidate until all checks, evaluations, and the rename succeed.
        if persist.is_none() && replacements.is_empty() {
            publish(s)
        } else {
            let mut staged = s.clone();
            let reply = publish(&mut staged)?;
            let io = Rc::clone(&staged.vm.host_io);
            staged.vm.set_host_io(Rc::new(SandboxOutput::default()));
            for (name, (core, entry, inputs, fuel)) in replacements {
                let inputs = root_inputs(&staged, inputs)?;
                if inputs.values().any(|r| changed_roots.contains(&r.name)) {
                    return Err(invalid("replacement inputs must be surviving roots"));
                }
                if let Some(diagnostic) =
                    eval_replacement(&mut staged, core, entry, inputs, name, fuel)?
                {
                    return Ok(format!(
                        "(replacement {} {})",
                        wire::quote(name),
                        diagnostic_node("runtime-trap", &diagnostic)
                    ));
                }
            }
            staged.vm.set_host_io(io);
            let warning = if let Some(manifest) = persist {
                manifest
                    .save(&staged)
                    .map_err(|e| ("manifest-error", e.to_string()))?
                    .dir_sync_warning
            } else {
                None
            };
            *s = staged;
            if let Some(warning) = warning {
                return Ok(format!("{reply} (warning {})", wire::quote(&warning)));
            }
            Ok(reply)
        }
    }

    // Eval accepts a fragment (just its entry), or the same entry bundled with its
    // active dependency definitions. Only the entry is installed in the transient revision.
    fn eval_entry(
        s: &LiveSession,
        text: &str,
        entry: &str,
        inputs: &BTreeMap<DefId, LiveRoot>,
    ) -> Result<CoreDef> {
        let program = sexp::parse_core(0, text).map_err(diagnostic)?;
        let mut seen = BTreeSet::new();
        for t in &program.types {
            let Some(active) = s.active_gen.types.get(&t.id) else {
                return Err(("invalid-core", format!("unknown live TypeId {}", t.id.0)));
            };
            if !seen.insert(t.id)
                || active.ctors != t.ctors
                || active.params != t.params
                || active.name != t.name
            {
                return Err((
                    "invalid-core",
                    format!("inconsistent live TypeId {}", t.id.0),
                ));
            }
        }
        let mut found = None;
        let mut bundled = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for def in program.defs {
            if !seen.insert(def.id.clone()) {
                return Err(("invalid-core", format!("duplicate definition {}", def.id.0)));
            }
            if def.id.0 == entry {
                found = Some(def);
            } else if let Some(root) = inputs.get(&def.id) {
                let mut vars = BTreeSet::new();
                crate::types::lower::free(&root.ty, &mut vars);
                if !compatible_schemes(
                    &def.scheme,
                    &TypeScheme {
                        vars: vars.into_iter().collect(),
                        body: root.ty.clone(),
                    },
                ) {
                    return Err((
                        "invalid-core",
                        format!("retained root {} has incompatible type", root.name),
                    ));
                }
                bundled.insert(def.id.clone(), def);
            } else if let Some(revision) = s.active_gen.revisions.get(&def.id) {
                if !compatible_schemes(&s.revisions[revision].scheme, &def.scheme) {
                    return Err((
                        "invalid-core",
                        format!(
                            "bundled definition {} has a different live scheme",
                            def.id.0
                        ),
                    ));
                }
                bundled.insert(def.id.clone(), def);
            } else {
                return Err((
                    "invalid-core",
                    format!("unknown live definition {}", def.id.0),
                ));
            }
        }
        if !bundled.is_empty() {
            let mut checks = s.core.clone();
            for d in &mut checks.defs {
                if let Some(supplied) = bundled.remove(&d.id) {
                    *d = supplied;
                }
            }
            checks.defs.extend(bundled.into_values());
            verify::verify(&checks).map_err(diagnostic)?;
        }
        found.ok_or_else(|| ("unknown-entry", format!("missing eval entry {entry}")))
    }
    fn root_inputs(s: &LiveSession, node: &Sexp) -> Result<BTreeMap<DefId, LiveRoot>> {
        let mut roots = BTreeMap::new();
        let node = sexp_arg(node)?;
        for pair in seq(&node)? {
            let [name, synthetic] = seq(pair)? else {
                return Err(invalid("expected (root-name synthetic-def-id)"));
            };
            let name = string(name)?;
            let id = DefId(string(synthetic)?.into());
            if id.0 != format!("$root.{name}") || s.active_gen.revisions.contains_key(&id) {
                return Err(invalid(
                    "root input must name its synthetic $root.<name> definition",
                ));
            }
            if roots.insert(id, get_root(s, name)?.clone()).is_some() {
                return Err(invalid("duplicate root input"));
            }
        }
        Ok(roots)
    }
    fn eval(
        s: &mut LiveSession,
        text: &str,
        entry: &str,
        inputs: BTreeMap<DefId, LiveRoot>,
        bind: Option<&str>,
        fuel: u64,
    ) -> Result<EvalOutput> {
        let def = eval_entry(s, text, entry, &inputs)?;
        let old_fuel = s.vm.fuel.replace(fuel);
        let span = def.span;
        let out = s.eval_definition(def, span, inputs, None, bind, false);
        s.vm.fuel = old_fuel;
        out.map_err(|d| ("eval-error", d.to_string()))
    }
    fn output(s: &LiveSession, v: Value, ty: &CoreType, bind: Option<&str>) -> String {
        format!(
            "(value {}) (ty {}) (stdout {}) (stderr {}) (root {})",
            wire::quote(&s.preview(v).summary),
            wire::quote(&format_type(ty, &s.active_gen.types)),
            wire::quote(&s.vm.stdout),
            wire::quote(&s.vm.stderr),
            bind.map_or_else(|| "nil".into(), wire::quote)
        )
    }
    // Instantiate retained polymorphic functions at the concrete argument type.
    fn match_arg(
        expected: &CoreType,
        actual: &CoreType,
        vars: &mut BTreeMap<TyVarId, CoreType>,
    ) -> bool {
        match (expected, actual) {
            (CoreType::Var(v), ty) => vars.entry(*v).or_insert_with(|| ty.clone()) == ty,
            (CoreType::Vec(a), CoreType::Vec(b))
            | (CoreType::StrMap(a), CoreType::StrMap(b))
            | (CoreType::IntMap(a), CoreType::IntMap(b)) => match_arg(a, b, vars),
            (CoreType::Fun(a, b), CoreType::Fun(c, d)) => {
                match_arg(a, c, vars) && match_arg(b, d, vars)
            }
            (CoreType::Adt(a, x), CoreType::Adt(b, y)) => {
                a == b && x.len() == y.len() && x.iter().zip(y).all(|(l, r)| match_arg(l, r, vars))
            }
            _ => expected == actual,
        }
    }
    fn call_root(
        s: &mut LiveSession,
        name: &str,
        text: Option<&str>,
        entry: Option<&str>,
        bind: Option<&str>,
        fuel: u64,
    ) -> Result<String> {
        let root = get_root(s, name)?.clone();
        let mut staged = s.clone();
        let old_fuel = staged.vm.fuel.replace(fuel);
        staged.vm.stdout.clear();
        staged.vm.stderr.clear();
        let (value, ty) = match (text, entry) {
            (None, None) => (root.value, root.ty),
            (Some(text), Some(entry)) => {
                let CoreType::Fun(param, result) = root.ty else {
                    return Err(("type-error", "call-root requires a function".into()));
                };
                let def = eval_entry(&staged, text, entry, &BTreeMap::new())?;
                let mut vars = BTreeMap::new();
                if !match_arg(&param, &def.scheme.body, &mut vars) {
                    return Err(("type-error", "call-root argument type mismatch".into()));
                }
                let span = def.span;
                let arg = staged
                    .eval_definition(def, span, BTreeMap::new(), None, None, false)
                    .map_err(|d| ("eval-error", d.to_string()))?;
                let value = staged.vm.call(root.value, arg.value).map_err(trap)?;
                (value, verify::substitute(&result, &vars))
            }
            _ => return Err(invalid("argument Core and entry must both be present")),
        };
        if let Some(name) = bind {
            staged.roots.insert(
                name.to_owned(),
                LiveRoot {
                    name: name.to_owned(),
                    value,
                    ty: ty.clone(),
                    created_gen: staged.active_gen.id,
                    origin_revision: root.origin_revision,
                },
            );
            staged.refresh_gc_roots();
        }
        staged.vm.fuel = old_fuel;
        let reply = output(&staged, value, &ty, bind);
        *s = staged;
        Ok(reply)
    }

    #[derive(Default)]
    struct SandboxOutput {
        stdout: RefCell<String>,
        stderr: RefCell<String>,
    }
    impl SandboxOutput {
        fn push(buffer: &RefCell<String>, text: &str) -> std::result::Result<(), String> {
            const LIMIT: usize = 1024 * 1024;
            let mut out = buffer.borrow_mut();
            if text.len() > LIMIT - out.len() {
                return Err("sandbox output limit exceeded".into());
            }
            out.push_str(text);
            Ok(())
        }
    }
    impl HostIo for SandboxOutput {
        fn capture_in_vm_buffer(&self) -> bool {
            false
        }
        fn read_file(&self, p: &str) -> std::result::Result<String, HostError> {
            SandboxHostIo.read_file(p)
        }
        fn write_file(&self, p: &str, v: &str) -> std::result::Result<(), HostError> {
            SandboxHostIo.write_file(p, v)
        }
        fn read_bytes(&self, path: &str) -> std::result::Result<Vec<u8>, HostError> {
            SandboxHostIo.read_bytes(path)
        }
        fn write_bytes(&self, path: &str, data: &[u8]) -> std::result::Result<(), HostError> {
            SandboxHostIo.write_bytes(path, data)
        }
        fn is_file(&self, p: &str) -> std::result::Result<bool, HostError> {
            SandboxHostIo.is_file(p)
        }
        fn read_line(&self) -> std::result::Result<Option<String>, String> {
            SandboxHostIo.read_line()
        }
        fn write_stdout(&self, v: &str) -> std::result::Result<(), String> {
            Self::push(&self.stdout, v)
        }
        fn write_stderr(&self, v: &str) -> std::result::Result<(), String> {
            Self::push(&self.stderr, v)
        }
    }

    fn literal_arg(
        vm: &mut Vm,
        node: &Sexp,
        ty: &CoreType,
        vars: &mut BTreeMap<TyVarId, CoreType>,
    ) -> Result<Value> {
        if let (CoreType::Vec(elem), SexpKind::List(Delimiter::Bracket, items)) = (ty, &node.kind) {
            let values = items
                .iter()
                .map(|item| literal_arg(vm, item, elem, vars))
                .collect::<Result<Vec<_>>>()?;
            return Ok(vm.vector(values));
        }
        let literal = match &node.kind {
            SexpKind::Lit(v) => v,
            SexpKind::List(Delimiter::Paren, x) if x.is_empty() => &Literal::Unit,
            _ => return Err(invalid("expected a typed sandbox literal")),
        };
        if !match_arg(ty, &literal.ty(), vars) {
            return Err(("type-error", "sandbox argument type mismatch".into()));
        }
        Ok(match literal {
            Literal::Unit => Value::Unit,
            Literal::Bool(v) => Value::Bool(*v),
            Literal::Int(v) => Value::Int(*v),
            Literal::Char(v) => Value::Char(*v),
            Literal::String(v) => vm.string(v),
        })
    }
    fn sandbox(core: &Sexp, entry: &Sexp, args: &Sexp, fuel: &Sexp) -> Result<String> {
        let program = sexp::parse_core(0, string(core)?).map_err(diagnostic)?;
        let bytecode = compile::compile(&program).map_err(diagnostic)?;
        let id = DefId(string(entry)?.into());
        let def = program
            .defs
            .iter()
            .find(|d| d.id == id)
            .ok_or_else(|| ("unknown-entry", format!("unknown sandbox entry {}", id.0)))?;
        let mut ty = &def.scheme.body;
        let mut vars = BTreeMap::new();
        let mut vm = Vm::new(bytecode);
        vm.fuel = Some(number(fuel)?);
        let capture = Rc::new(SandboxOutput::default());
        vm.set_host_io(capture.clone());
        vm.initialize().map_err(trap)?;
        let mut value = vm
            .global(&id)
            .ok_or_else(|| ("unknown-entry", "uninitialized sandbox entry".into()))?;
        let arguments = sexp_arg(args)?;
        for arg in seq(&arguments)? {
            let CoreType::Fun(param, result) = ty else {
                return Err(("type-error", "excess sandbox arguments".into()));
            };
            let v = literal_arg(&mut vm, arg, param, &mut vars)?;
            value = vm.call(value, v).map_err(trap)?;
            ty = result;
        }
        let shown = match value {
            Value::Int(v) => v.to_string(),
            Value::Bool(v) => v.to_string(),
            Value::Unit => "()".into(),
            Value::Char(c) => format!("#\\{c}"),
            Value::Global(g) => format!("<global {}>", vm.generation.names[g.0 as usize].0),
            Value::Heap(id) => match vm.heap.get(id) {
                Object::String(s) => wire::quote(s),
                Object::Bytes { len, .. } => format!("<bytes len {len}>"),
                Object::Adt(c, _) => program
                    .types
                    .iter()
                    .find(|t| t.id == c.ty)
                    .and_then(|t| t.ctors.get(c.tag as usize))
                    .map(|c| c.name.clone())
                    .unwrap_or_default(),
                Object::Vector(v) => format!("<vector {}>", v.len()),
                _ => format!("<heap {}>", id.0),
            },
        };
        let stdout = wire::quote(&capture.stdout.borrow());
        let stderr = wire::quote(&capture.stderr.borrow());
        Ok(format!(
            "(value {}) (stdout {stdout}) (stderr {stderr})",
            wire::quote(&shown)
        ))
    }

    fn gc_handle(s: &LiveSession, node: &Sexp) -> Result<GcId> {
        let (index, epoch) = match &node.kind {
            SexpKind::List(_, _) => {
                let [index, epoch] = seq(node)? else {
                    return Err(invalid("expected (gc-id allocation-epoch)"));
                };
                (number(index)?, Some(number(epoch)?))
            }
            _ => (number(node)?, None),
        };
        let id = GcId(u32::try_from(index).map_err(|_| invalid("gc-id exceeds u32"))?);
        if s.vm
            .heap
            .alloc_generation(id)
            .is_none_or(|actual| epoch.is_some_and(|epoch| epoch != actual))
        {
            return Err((
                "unknown-gc-id",
                format!("unknown or expired heap handle {index}"),
            ));
        }
        Ok(id)
    }
    fn inspect(s: &LiveSession, value: Value, depth: u64, items: &mut usize) -> String {
        if *items == 0 {
            return "…".into();
        }
        *items -= 1;
        let Value::Heap(id) = value else {
            return wire::quote(&s.preview(value).summary);
        };
        let handle = format!(
            "(gc-id ({} {}))",
            id.0,
            wire::unsigned(s.vm.heap.alloc_generation(id).unwrap())
        );
        let child_values = |values: &[Value], items: &mut usize| {
            let mut out = Vec::new();
            if depth > 0 {
                for v in values {
                    if *items == 0 {
                        break;
                    }
                    out.push(inspect(s, *v, depth - 1, items));
                }
            }
            wire::list(out)
        };
        let detail = match s.vm.heap.get(id) {
            Object::Bytes { len, buf, .. } => {
                format!("bytes (length {len}) (backing-length {})", buf.len())
            }
            Object::String(text) => format!(
                "string (value {})",
                wire::quote(&text.chars().take((*items).min(4096)).collect::<String>())
            ),
            Object::Closure { code, env, .. } => {
                let chunk =
                    s.vm.code_store
                        .get(crate::vm::bytecode::CodeId(*code as u32));
                format!(
                    "closure (code-id {code}) (revision {}) (captures {})",
                    wire::unsigned(chunk.meta.revision.0),
                    child_values(env, items)
                )
            }
            Object::Vector(v) => format!(
                "vector (length {}) (items {})",
                v.len(),
                child_values(v, items)
            ),
            Object::Adt(c, fields) => format!(
                "adt (type {}) (tag {}) (fields {})",
                wire::unsigned(c.ty.0),
                c.tag,
                child_values(fields, items)
            ),
            Object::Ctor { ctor, args, .. } => format!(
                "constructor (type {}) (tag {}) (args {})",
                wire::unsigned(ctor.ty.0),
                ctor.tag,
                child_values(args, items)
            ),
            Object::Prim { op, args } => format!(
                "primitive (name {}) (args {})",
                wire::quote(op.name()),
                child_values(args, items)
            ),
            Object::IntMap(m) => format!("int-map (size {})", m.len()),
            Object::StrMap(m) => format!("str-map (size {})", m.len()),
        };
        format!("({detail} {handle})")
    }
    pub(super) fn run(
        s: &mut LiveSession,
        manifest: Option<&ManifestStore>,
        op: &str,
        args: &[Sexp],
        harness: bool,
        eval_fuel: Option<u64>,
    ) -> Result<String> {
        match (op, args) {
            ("user-summary", []) => Ok(summary(s)),
            ("candidate-pins", [gen, id, revisions]) if !harness => {
                guard(s, gen)?;
                let id = CandidateId(number(id)?);
                let pins = seq(revisions)?
                    .iter()
                    .map(|r| number(r).map(RevisionId))
                    .collect::<Result<_>>()?;
                s.set_candidate_pins(id, pins);
                Ok("(pinned)".into())
            }
            ("stage-and-commit" | "stage-seed-sources", [expected, core, metadata, plan]) => {
                let seed_sources = op == "stage-seed-sources";
                if seed_sources && (harness || !s.frontend.is_seed()) {
                    return Err(invalid(
                        "seed source publication requires the seed user frontend",
                    ));
                }
                guard(s, expected)?;
                stage(
                    s,
                    manifest,
                    core,
                    metadata,
                    plan,
                    StageOptions {
                        harness,
                        seed_sources,
                        eval_fuel,
                    },
                )
            }
            ("list-roots", []) => Ok(format!("(gen {}) {}", s.active_gen.id.0, roots(s))),
            ("release-root", [expected, name]) => {
                guard(s, expected)?;
                let name = string(name)?;
                s.release_root(name)
                    .map_err(|_| ("unknown-root", format!("unknown root {name}")))?;
                Ok(wire::field("released", wire::quote(name)))
            }
            ("eval-live", [expected, core, entry, inputs, bind, fuel]) => {
                guard(s, expected)?;
                let bind = optional(bind)?;
                let v = eval(
                    s,
                    string(core)?,
                    string(entry)?,
                    root_inputs(s, inputs)?,
                    bind,
                    number(fuel)?,
                )?;
                Ok(output(s, v.value, &v.ty, bind))
            }
            ("call-root", [expected, name, core, entry, bind, fuel]) => {
                guard(s, expected)?;
                call_root(
                    s,
                    string(name)?,
                    optional(core)?,
                    optional(entry)?,
                    optional(bind)?,
                    number(fuel)?,
                )
            }
            ("eval-sandbox", [core, entry, args, fuel]) => sandbox(core, entry, args, fuel),
            ("inspect-root" | "inspect-gc", [node, depth, items]) => {
                let v = if op == "inspect-root" {
                    get_root(s, string(node)?)?.value
                } else {
                    Value::Heap(gc_handle(s, node)?)
                };
                Ok(inspect(
                    s,
                    v,
                    number(depth)?.min(32),
                    &mut (number(items)?.min(4096) as usize),
                ))
            }
            ("why-live", [rev]) => Ok(wire::list(
                s.why_live(RevisionId(number(rev)?))
                    .iter()
                    .map(wire::retention),
            )),
            ("gc-revisions", []) => Ok(wire::reclaim(&s.gc_revisions())),
            ("scan-obstacles", [changed_types, changed_defs]) => {
                let mut types = s.active_gen.types.keys().copied().collect::<BTreeSet<_>>();
                let mut defs = s
                    .active_gen
                    .revisions
                    .iter()
                    .map(|(id, r)| (id.clone(), s.revisions[r].scheme.clone()))
                    .collect::<BTreeMap<_, _>>();
                for ty in seq(sexp_arg(changed_types)?.as_ref())? {
                    types.remove(&TypeId(number(ty)?));
                }
                for def in seq(sexp_arg(changed_defs)?.as_ref())? {
                    defs.remove(&DefId(string(def)?.into()));
                }
                Ok(wire::list(
                    live::obstacles::scan(s, &defs, &types, &BTreeSet::new())
                        .iter()
                        .map(obstacle),
                ))
            }
            _ if !harness => run_session_op(s, op, args, eval_fuel),
            _ => Err(invalid(format!(
                "unknown kernel operation or wrong arguments for {op}"
            ))),
        }
    }
}
// Inspect only the three header atoms on the reader thread. Core payloads can
// be large and are parsed exactly once by the request handler.
fn wire_header(frame: &str) -> Option<(i64, &str, &str)> {
    fn atom(input: &str) -> Option<(&str, &str)> {
        let input = input.trim_start();
        let end = input
            .find(|c: char| c.is_whitespace() || "()[];\"".contains(c))
            .unwrap_or(input.len());
        (end != 0).then(|| input.split_at(end))
    }
    let (tag, tail) = atom(frame.trim_start().strip_prefix('(')?)?;
    if tag != "req" {
        return None;
    }
    let (id, tail) = atom(tail)?;
    let (op, tail) = atom(tail)?;
    Some((id.parse().ok()?, op, tail))
}

mod transport {
    use super::{wire_header, HarnessKernel};
    use std::{
        collections::VecDeque,
        io::{self, BufRead, Write},
        sync::{atomic::Ordering, Arc, Condvar, Mutex},
        thread,
    };

    enum Work {
        Request(String),
        InvalidFrame,
        Rollback(i64),
        Eof(io::Result<()>),
    }

    #[derive(Default)]
    struct Inbox {
        requests: VecDeque<Work>,
        rollbacks: VecDeque<i64>,
        active: bool,
        eof: Option<io::Result<()>>,
    }

    impl Inbox {
        fn next(&mut self) -> Option<Work> {
            if let Some(id) = self.rollbacks.pop_front() {
                return Some(Work::Rollback(id));
            }
            if let Some(frame) = self.requests.pop_front() {
                self.active = matches!(frame, Work::Request(_));
                return Some(frame);
            }
            self.eof.take().map(Work::Eof)
        }
    }

    impl HarnessKernel {
        /// Serve a newline-framed connection to EOF. Only the reader and the
        /// cancellation flag cross threads: both heaps stay on their owner.
        pub fn serve_stream(
            &mut self,
            mut reader: impl BufRead + Send + 'static,
            mut writer: impl Write,
        ) -> io::Result<()> {
            let queue = Arc::new((Mutex::new(Inbox::default()), Condvar::new()));
            let inbox = Arc::downgrade(&queue);
            let cancel = self.cancel_token();
            let reader_cancel = Arc::clone(&cancel);
            let reader_thread =
                thread::Builder::new()
                    .name("harness-reader".into())
                    .spawn(move || {
                        let mut bytes = Vec::new();
                        loop {
                            bytes.clear();
                            let result = reader.read_until(b'\n', &mut bytes);
                            if matches!(result, Ok(0)) {
                                break;
                            }
                            let Some(queue) = inbox.upgrade() else { return };
                            let mut state = queue.0.lock().unwrap();
                            match result {
                                Ok(_) => match std::str::from_utf8(&bytes) {
                                    Err(_) => state.requests.push_back(Work::InvalidFrame),
                                    Ok(frame) if frame.trim().is_empty() => continue,
                                    Ok(frame) => match wire_header(frame) {
                                        Some((id, "host-rollback", rest)) if rest.trim() == ")" => {
                                            state.rollbacks.push_back(id);
                                            if state.active {
                                                reader_cancel.store(true, Ordering::Release);
                                            }
                                        }
                                        _ => state.requests.push_back(Work::Request(
                                            frame.trim_end_matches(['\n', '\r']).to_owned(),
                                        )),
                                    },
                                },
                                Err(error) => {
                                    state.eof = Some(Err(error));
                                    queue.1.notify_one();
                                    return;
                                }
                            }
                            queue.1.notify_one();
                        }
                        if let Some(queue) = inbox.upgrade() {
                            queue.0.lock().unwrap().eof = Some(Ok(()));
                            queue.1.notify_one();
                        }
                    })?;

            loop {
                let mut inbox = queue.0.lock().unwrap();
                let work = loop {
                    if let Some(work) = inbox.next() {
                        break work;
                    }
                    inbox = queue.1.wait(inbox).unwrap();
                };
                drop(inbox);
                let replies = match work {
                    Work::InvalidFrame => vec![super::wire_error(
                        0,
                        ("parse-error", "request is not UTF-8".into()),
                    )],
                    Work::Eof(result) => {
                        reader_thread
                            .join()
                            .map_err(|_| io::Error::other("harness reader panicked"))?;
                        return result;
                    }
                    Work::Rollback(id) => {
                        cancel.store(false, Ordering::Release);
                        vec![self.rollback_wire(id)]
                    }
                    Work::Request(frame) => {
                        // The same lock linearizes a completed VM call with the
                        // reader's rollback. Once finish succeeds, promotion is
                        // safe even if rollback arrives before the write below.
                        let mut rollback_id = None;
                        let replies = self.handle_request_with_boundary(&frame, || {
                            let mut inbox = queue.0.lock().unwrap();
                            inbox.active = false;
                            if cancel.load(Ordering::Acquire) {
                                rollback_id = inbox.rollbacks.pop_front();
                            }
                            rollback_id.is_none()
                        });
                        if let Some(rollback_id) = rollback_id {
                            let id = wire_header(&frame).map_or(0, |(id, _, _)| id);
                            // Restore before writing either reply, including when the
                            // interrupted caller has already closed its output.
                            cancel.store(false, Ordering::Release);
                            vec![format!("(res {id} (err harness-rolled-back \"harness request interrupted by host-rollback\"))"), self.rollback_wire(rollback_id)]
                        } else {
                            replies
                        }
                    }
                };
                for reply in replies {
                    writeln!(writer, "{}", reply.trim_end_matches('\n'))?;
                }
                writer.flush()?;
                if self.shutdown {
                    return Ok(());
                }
            }
        }
    }
}

use journal_io::journal;

mod journal_io {
    use super::{invalid, list, parse_one, quote, string, KResult};
    use crate::{
        core::ir::Literal,
        syntax::lexer::{Delimiter, Sexp, SexpKind},
    };
    use std::{
        fmt::Write as _,
        fs::{self, File, OpenOptions},
        io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write},
        path::Path,
        sync::atomic::{AtomicU64, Ordering},
    };

    fn write_form(output: &mut String, form: &Sexp) {
        match &form.kind {
            SexpKind::Atom(atom) => output.push_str(atom),
            SexpKind::List(delim, fields) => {
                let (open, close) = match delim {
                    Delimiter::Paren => ('(', ')'),
                    Delimiter::Bracket => ('[', ']'),
                };
                output.push(open);
                for (i, field) in fields.iter().enumerate() {
                    if i > 0 {
                        output.push(' ');
                    }
                    write_form(output, field);
                }
                output.push(close);
            }
            SexpKind::Lit(value) => match value {
                Literal::String(text) => output.push_str(&quote(text)),
                Literal::Char(ch) => write!(output, "#\\u{{{:x}}}", *ch as u32).unwrap(),
                Literal::Unit => output.push_str("()"),
                Literal::Bool(value) => write!(output, "{value}").unwrap(),
                Literal::Int(value) => write!(output, "{value}").unwrap(),
            },
        }
    }

    fn io_error(error: io::Error) -> (&'static str, String) {
        ("journal-io", error.to_string())
    }

    fn read_entries(path: &Path) -> KResult<String> {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok("(entries ())".into()),
            Err(e) => return Err(io_error(e)),
        };
        let mut input = BufReader::new(file);
        let mut entries = String::from("(entries (");
        let mut line = Vec::new();
        loop {
            line.clear();
            input.read_until(b'\n', &mut line).map_err(io_error)?;
            if !line.ends_with(b"\n") {
                break; // A crash during append can leave one uncommitted suffix.
            }
            let form = std::str::from_utf8(&line)
                .map_err(|e| ("corrupt-journal", e.to_string()))
                .and_then(|text| parse_one(text).map_err(|(_, msg)| ("corrupt-journal", msg)))?;
            write_form(&mut entries, &form);
            entries.push(' ');
        }
        if entries.ends_with(' ') {
            entries.pop();
        }
        entries.push_str("))");
        Ok(entries)
    }

    /// The newline is the record's commit delimiter. Normally the final byte
    /// is enough; scan backwards by blocks only to repair a torn final append.
    fn truncate_partial_record(file: &mut File) -> io::Result<()> {
        let len = file.metadata()?.len();
        let mut end = len;
        let mut block = [0; 4096];
        while end > 0 {
            let start = end.saturating_sub(block.len() as u64);
            file.seek(SeekFrom::Start(start))?;
            let bytes = &mut block[..(end - start) as usize];
            file.read_exact(bytes)?;
            if let Some(last) = bytes.iter().rposition(|&byte| byte == b'\n') {
                end = start + last as u64 + 1;
                break;
            }
            end = start;
        }
        if end != len {
            file.set_len(end)?;
        }
        Ok(())
    }

    fn compact(path: &Path, dir: &Path, records: &str) -> io::Result<()> {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        // A killed compactor may leave its temporary file behind. Never
        // overwrite it or a pre-existing file if the process ID is reused.
        let (mut file, tmp) = loop {
            let next = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let tmp = dir.join(format!(".gneiss-journal.{}.{next}.tmp", std::process::id()));
            if tmp == path {
                continue;
            }
            match OpenOptions::new().write(true).create_new(true).open(&tmp) {
                Ok(file) => break (file, tmp),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        let result = file
            .write_all(records.as_bytes())
            .and_then(|()| file.sync_all())
            .and_then(|()| fs::rename(&tmp, path));
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }

    pub(super) fn journal(
        op: &str,
        args: &[Sexp],
        config: &super::KernelConfig,
    ) -> KResult<String> {
        let (name, rest) = args
            .split_first()
            .ok_or_else(|| invalid("missing journal path"))?;
        let path = Path::new(string(name)?);
        let project_path = (path == Path::new(".gneiss/knowledge.sexp"))
            .then(|| {
                config
                    .manifest
                    .as_ref()
                    .map(|m| m.dir.join("knowledge.sexp"))
                    .or_else(|| config.project_dir.as_ref().map(|d| d.join(path)))
            })
            .flatten();
        let path = project_path.as_deref().unwrap_or(path);
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        if op == "journal-read" && rest.is_empty() {
            return read_entries(path);
        }
        let [contents] = rest else {
            return Err(invalid("expected journal path and S-expression string"));
        };
        let form = parse_one(string(contents)?)?;
        let mut records = String::new();
        match op {
            "journal-append" => {
                write_form(&mut records, &form);
                records.push('\n');
            }
            "journal-compact" => {
                for entry in list(&form)? {
                    write_form(&mut records, entry);
                    records.push('\n');
                }
            }
            _ => return Err(invalid("invalid journal operation or arguments")),
        }
        fs::create_dir_all(dir).map_err(io_error)?;
        // Serializes appends and renames between kernel instances. The parent
        // directory stays at a stable inode across journal compaction.
        let directory = File::open(dir).map_err(io_error)?;
        directory.lock().map_err(io_error)?;
        if op == "journal-compact" {
            compact(path, dir, &records).map_err(io_error)?;
        } else {
            let mut file = OpenOptions::new()
                .read(true)
                .append(true)
                .create(true)
                .open(path)
                .map_err(io_error)?;
            truncate_partial_record(&mut file).map_err(io_error)?;
            file.write_all(records.as_bytes()).map_err(io_error)?;
            file.sync_all().map_err(io_error)?;
        }
        directory.sync_all().map_err(io_error)?;
        Ok("(journal-written)".into())
    }
}
