#![forbid(unsafe_code)]

use gneiss::{
    live::{
        CandidateId, CandidateStatus, Condition, GenId, InspectError, LiveSession, PublishOutcome,
        RepairAction, RepairError, RepairOutcome,
    },
    vm::heap::{GcId, Value},
};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::BTreeMap;
use std::sync::mpsc;
use std::thread;
use tear_host::{
    expect_eq, serve_tests, Choice, Failure, Host, HostCtx, Hosts, Sent, Test, TestInfo, World,
};

const BUG: &str = "stale-gen-bypass";

const INITIAL_APP: &str = r#"(module app)
(define-type Box (Box Int))
(decl scale : Int -> Int)
(define (scale x) (+ x 1))
(decl aux : Int -> Int)
(define (aux x) (+ x 10))
(decl make-adder : Int -> Int -> Int)
(define (make-adder k) (fn [x] (+ (scale x) k)))
(decl box-val : Box -> Int)
(define (box-val b) (match b [(Box n) (scale n)]))
"#;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Action {
    UpdateScale {
        delta: i64,
    },
    BindClosure {
        k: i64,
    },
    BindBox {
        v: i64,
    },
    BindAuxClosure,
    EvalFn,
    EvalBox,
    EvalAux {
        x: i64,
    },
    InspectRoot {
        root: String,
    },
    InspectStaleGcId {
        gc_id: u64,
    },
    ReleaseRoot {
        root: String,
    },
    UndefineAux,
    RedefineAux {
        delta: i64,
    },
    GcRevisions,
    BreakScaleSig,
    BreakBoxType,
    UndefineScale,
    RepairStale {
        candidate: u64,
    },
    RepairRebase {
        candidate: u64,
    },
    RepairDiscard {
        candidate: u64,
        expected_gen: u64,
    },
    RepairShelve {
        candidate: u64,
        expected_gen: u64,
    },
    RepairRetryExpectFail {
        candidate: u64,
        expected_gen: u64,
    },
    RepairStageReleaseRoot {
        candidate: u64,
        expected_gen: u64,
        root: String,
    },
    RepairCommitBoxExtract {
        candidate: u64,
        expected_gen: u64,
        has_box: bool,
        to_arity: u8,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Reply {
    tag: String,
    gen: Option<u64>,
    int_val: Option<i64>,
    gc_id: Option<u64>,
    candidate: Option<u64>,
    base_gen: Option<u64>,
    has_closure_obstacle: bool,
    has_value_obstacle: bool,
    live_revisions: Option<usize>,
    zombie_revisions: usize,
    detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct Snapshot {
    gen: u64,
    roots: Vec<String>,
    open_candidates: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
enum CandKind {
    ScaleSig,
    BoxTo2,
    BoxTo1,
    UndefScale,
    UndefAux,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct CandInfo {
    id: u64,
    kind: CandKind,
    base_gen: u64,
    staged_release_box: bool,
    staged_release_aux: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct ModelState {
    gen: u64,
    scale_delta: i64,
    aux_delta: Option<i64>,
    box_arity: u8,
    fn_k: Option<i64>,
    box_v: Option<i64>,
    has_aux_fn: bool,
    live_fn_gc: Option<u64>,
    live_box_gc: Option<u64>,
    pending_retire_gc_ids: Vec<u64>,
    retired_gc_ids: Vec<u64>,
    open_candidates: Vec<CandInfo>,
}

impl Default for ModelState {
    fn default() -> Self {
        Self {
            gen: 1,
            scale_delta: 1,
            aux_delta: Some(10),
            box_arity: 1,
            fn_k: None,
            box_v: None,
            has_aux_fn: false,
            live_fn_gc: None,
            live_box_gc: None,
            pending_retire_gc_ids: Vec::new(),
            retired_gc_ids: Vec::new(),
            open_candidates: Vec::new(),
        }
    }
}

enum WorkerMsg {
    Act(Action, mpsc::Sender<Reply>),
    Snap(mpsc::Sender<Snapshot>),
    Close,
}

struct LiveApp {
    tx: mpsc::Sender<WorkerMsg>,
    handle: Option<thread::JoinHandle<()>>,
}

impl Drop for LiveApp {
    fn drop(&mut self) {
        let _ = self.tx.send(WorkerMsg::Close);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl LiveApp {
    fn new(bug_stale_bypass: bool) -> Result<Self, Failure> {
        let (tx, rx) = mpsc::channel::<WorkerMsg>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let handle = thread::spawn(move || {
            let mut sources = BTreeMap::new();
            sources.insert("app".to_owned(), INITIAL_APP.to_owned());
            let mut session = match LiveSession::from_sources(sources) {
                Ok(s) => {
                    let _ = ready_tx.send(Ok(()));
                    s
                }
                Err(d) => {
                    let _ = ready_tx.send(Err(d.message));
                    return;
                }
            };
            while let Ok(msg) = rx.recv() {
                match msg {
                    WorkerMsg::Act(action, reply_tx) => {
                        let _ = reply_tx.send(run_action(&mut session, action, bug_stale_bypass));
                    }
                    WorkerMsg::Snap(snap_tx) => {
                        let _ = snap_tx.send(take_snapshot(&session));
                    }
                    WorkerMsg::Close => break,
                }
            }
        });
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx,
                handle: Some(handle),
            }),
            Ok(Err(msg)) => Err(Failure::assert(
                "open-session",
                format!("init failed: {msg}"),
            )),
            Err(e) => Err(Failure::assert("open-session", format!("worker died: {e}"))),
        }
    }

    fn run(&self, action: Action) -> Result<Reply, Failure> {
        let (rtx, rrx) = mpsc::channel();
        self.tx
            .send(WorkerMsg::Act(action, rtx))
            .map_err(|e| Failure::assert("send-act", e.to_string()))?;
        rrx.recv()
            .map_err(|e| Failure::assert("recv-act", e.to_string()))
    }

    fn snapshot(&self) -> Snapshot {
        let (stx, srx) = mpsc::channel();
        let _ = self.tx.send(WorkerMsg::Snap(stx));
        srx.recv().expect("snapshot worker exited")
    }
}

fn take_snapshot(session: &LiveSession) -> Snapshot {
    let mut roots: Vec<String> = session.roots.keys().cloned().collect();
    roots.sort();
    let mut open_candidates: Vec<u64> = session
        .candidates()
        .iter()
        .filter(|(_, c)| c.status == CandidateStatus::Open)
        .map(|(id, _)| id.0)
        .collect();
    open_candidates.sort();
    Snapshot {
        gen: session.active_gen.id.0,
        roots,
        open_candidates,
    }
}

fn reply_base(tag: &str) -> Reply {
    Reply {
        tag: tag.to_owned(),
        gen: None,
        int_val: None,
        gc_id: None,
        candidate: None,
        base_gen: None,
        has_closure_obstacle: false,
        has_value_obstacle: false,
        live_revisions: None,
        zombie_revisions: 0,
        detail: String::new(),
    }
}

fn from_publish(outcome: PublishOutcome) -> Reply {
    match outcome {
        PublishOutcome::Published { new_gen, .. } => Reply {
            gen: Some(new_gen.0),
            ..reply_base("published")
        },
        PublishOutcome::NeedsRepair {
            candidate,
            base_gen,
            conditions,
        } => {
            let has_closure_obstacle = conditions
                .iter()
                .any(|c| matches!(c, Condition::LiveClosureObstacle { .. }));
            let has_value_obstacle = conditions
                .iter()
                .any(|c| matches!(c, Condition::LiveValueObstacle { .. }));
            Reply {
                candidate: Some(candidate.0),
                base_gen: Some(base_gen.0),
                has_closure_obstacle,
                has_value_obstacle,
                detail: format!("{conditions:?}"),
                ..reply_base("needs-repair")
            }
        }
        PublishOutcome::Rejected { diagnostic } => Reply {
            detail: diagnostic.message,
            ..reply_base("rejected")
        },
    }
}

struct LiveHost;

impl Host for LiveHost {
    type App = LiveApp;
    type Action = Action;
    type Reply = Reply;
    type Snap = Snapshot;

    fn open(&self, ctx: &HostCtx) -> Result<LiveApp, Failure> {
        LiveApp::new(ctx.bug.as_deref() == Some(BUG))
    }

    fn act(&self, app: &mut LiveApp, action: Action, _ctx: &HostCtx) -> Result<Reply, Failure> {
        app.run(action)
    }

    fn observe(&self, app: &LiveApp, _ctx: &HostCtx) -> Option<Snapshot> {
        Some(app.snapshot())
    }
}

fn run_action(s: &mut LiveSession, action: Action, bug_stale_bypass: bool) -> Reply {
    match action {
        Action::UpdateScale { delta } => {
            let src = format!("(define (scale x) (+ x {delta}))");
            from_publish(s.define_form("app", &src))
        }
        Action::BindClosure { k } => {
            match s.eval(Some("app"), &format!("(make-adder {k})"), Some("r_fn")) {
                Ok(out) => {
                    let gc_id = match out.value {
                        Value::Heap(g) => Some(g.0),
                        _ => None,
                    };
                    Reply {
                        gen: Some(out.gen.0),
                        gc_id,
                        ..reply_base("eval-ok")
                    }
                }
                Err(d) => Reply {
                    detail: d.message,
                    ..reply_base("eval-err")
                },
            }
        }
        Action::BindBox { v } => {
            let expr = if s.active_gen.modules["app"].source.contains("(Box Int Int)") {
                format!("(Box {v} 0)")
            } else {
                format!("(Box {v})")
            };
            match s.eval(Some("app"), &expr, Some("r_box")) {
                Ok(out) => {
                    let gc_id = match out.value {
                        Value::Heap(g) => Some(g.0),
                        _ => None,
                    };
                    Reply {
                        gen: Some(out.gen.0),
                        gc_id,
                        ..reply_base("eval-ok")
                    }
                }
                Err(d) => Reply {
                    detail: d.message,
                    ..reply_base("eval-err")
                },
            }
        }
        Action::BindAuxClosure => match s.eval(Some("app"), "(fn [x] (aux x))", Some("r_aux")) {
            Ok(out) => Reply {
                gen: Some(out.gen.0),
                ..reply_base("eval-ok")
            },
            Err(d) => Reply {
                detail: d.message,
                ..reply_base("eval-err")
            },
        },
        Action::EvalFn => match s.eval(Some("app"), "(r_fn 10)", None) {
            Ok(out) => Reply {
                gen: Some(out.gen.0),
                int_val: match out.value {
                    Value::Int(n) => Some(n),
                    _ => None,
                },
                ..reply_base("eval-ok")
            },
            Err(d) => Reply {
                detail: d.message,
                ..reply_base("eval-err")
            },
        },
        Action::EvalBox => match s.eval(Some("app"), "(box-val r_box)", None) {
            Ok(out) => Reply {
                gen: Some(out.gen.0),
                int_val: match out.value {
                    Value::Int(n) => Some(n),
                    _ => None,
                },
                ..reply_base("eval-ok")
            },
            Err(d) => Reply {
                detail: d.message,
                ..reply_base("eval-err")
            },
        },
        Action::EvalAux { x } => match s.eval(Some("app"), &format!("(aux {x})"), None) {
            Ok(out) => Reply {
                gen: Some(out.gen.0),
                int_val: match out.value {
                    Value::Int(n) => Some(n),
                    _ => None,
                },
                ..reply_base("eval-ok")
            },
            Err(d) => Reply {
                detail: d.message,
                ..reply_base("eval-err")
            },
        },
        Action::InspectRoot { root } => match s.inspect_root(&root) {
            Ok(_) => reply_base("inspect-ok"),
            Err(e) => Reply {
                detail: format!("{e:?}"),
                ..reply_base("inspect-err")
            },
        },
        Action::InspectStaleGcId { gc_id } => match s.inspect_gc_id(GcId(gc_id)) {
            Err(InspectError::UnknownGcId(_)) => reply_base("unknown-gc-id"),
            Ok(val) => Reply {
                detail: format!("stale gc_id {gc_id} resolved to {val:?}"),
                ..reply_base("stale-gc-hit")
            },
            Err(e) => Reply {
                detail: format!("{e:?}"),
                ..reply_base("other-err")
            },
        },
        Action::ReleaseRoot { root } => match s.release_root(&root) {
            Ok(_) => reply_base("release-ok"),
            Err(e) => Reply {
                detail: format!("{e:?}"),
                ..reply_base("release-err")
            },
        },
        Action::UndefineAux => from_publish(s.undefine("app", "aux")),
        Action::RedefineAux { delta } => {
            let src = format!("(decl aux : Int -> Int)\n(define (aux x) (+ x {delta}))");
            from_publish(s.define_form("app", &src))
        }
        Action::GcRevisions => {
            let report = s.gc_revisions();
            // After GC, EVERY surviving revision MUST have at least one retention reason!
            let zombies: Vec<_> = s
                .revisions
                .keys()
                .copied()
                .filter(|rev| s.why_live(*rev).is_empty())
                .collect();
            Reply {
                live_revisions: Some(report.live_revisions),
                zombie_revisions: zombies.len(),
                detail: format!("report={report:?} zombies={zombies:?}"),
                ..reply_base("gc-ok")
            }
        }
        Action::BreakScaleSig => {
            let src = "(decl scale : Bool -> Int)\n(define (scale b) (if b 1 0))";
            from_publish(s.define_form("app", src))
        }
        Action::BreakBoxType => {
            let is_two = s.active_gen.modules["app"].source.contains("(Box Int Int)");
            let src = if is_two {
                "(define-type Box (Box Int))"
            } else {
                "(define-type Box (Box Int Int))"
            };
            from_publish(s.define_form("app", src))
        }
        Action::UndefineScale => from_publish(s.undefine("app", "scale")),
        Action::RepairStale { candidate } => {
            if bug_stale_bypass {
                return Reply {
                    candidate: Some(candidate),
                    ..reply_base("discarded")
                };
            }
            let stale = GenId(s.active_gen.id.0 + 77);
            match s.repair(RepairAction::Discard {
                candidate: CandidateId(candidate),
                expected_gen: stale,
            }) {
                Err(RepairError::StaleGeneration { .. }) => reply_base("stale-gen"),
                other => Reply {
                    detail: format!("{other:?}"),
                    ..reply_base("unexpected")
                },
            }
        }
        Action::RepairRebase { candidate } => {
            match s.repair(RepairAction::Rebase {
                candidate: CandidateId(candidate),
            }) {
                Ok(RepairOutcome::Rebased { base_gen, .. }) => Reply {
                    candidate: Some(candidate),
                    base_gen: Some(base_gen.0),
                    ..reply_base("rebased")
                },
                other => Reply {
                    detail: format!("{other:?}"),
                    ..reply_base("repair-err")
                },
            }
        }
        Action::RepairDiscard {
            candidate,
            expected_gen,
        } => match s.repair(RepairAction::Discard {
            candidate: CandidateId(candidate),
            expected_gen: GenId(expected_gen),
        }) {
            Ok(RepairOutcome::Discarded { .. }) => Reply {
                candidate: Some(candidate),
                ..reply_base("discarded")
            },
            other => Reply {
                detail: format!("{other:?}"),
                ..reply_base("repair-err")
            },
        },
        Action::RepairShelve {
            candidate,
            expected_gen,
        } => match s.repair(RepairAction::Shelve {
            candidate: CandidateId(candidate),
            expected_gen: GenId(expected_gen),
        }) {
            Ok(RepairOutcome::Shelved { .. }) => Reply {
                candidate: Some(candidate),
                ..reply_base("shelved")
            },
            other => Reply {
                detail: format!("{other:?}"),
                ..reply_base("repair-err")
            },
        },
        Action::RepairRetryExpectFail {
            candidate,
            expected_gen,
        } => match s.repair(RepairAction::RetryCommit {
            candidate: CandidateId(candidate),
            expected_gen: GenId(expected_gen),
        }) {
            Err(RepairError::ConditionsRemain { .. }) => reply_base("conditions-remain"),
            other => Reply {
                detail: format!("{other:?}"),
                ..reply_base("unexpected-retry")
            },
        },
        Action::RepairStageReleaseRoot {
            candidate,
            expected_gen,
            root,
        } => match s.repair(RepairAction::ReleaseRoot {
            candidate: CandidateId(candidate),
            expected_gen: GenId(expected_gen),
            root,
        }) {
            Ok(RepairOutcome::Updated { conditions, .. }) => Reply {
                candidate: Some(candidate),
                detail: format!("remaining={}", conditions.len()),
                ..reply_base("staged-release")
            },
            other => Reply {
                detail: format!("{other:?}"),
                ..reply_base("repair-err")
            },
        },
        Action::RepairCommitBoxExtract {
            candidate,
            expected_gen,
            has_box,
            to_arity,
        } => {
            let cid = CandidateId(candidate);
            let eg = GenId(expected_gen);
            let (fn_src, extract_src, replace_src) = if to_arity == 2 {
                (
                    "(define (box-val b) (match b [(Box n m) (+ (scale n) m)]))",
                    "(match r_box [(Box n) n])",
                    "(Box extracted 0)",
                )
            } else {
                (
                    "(define (box-val b) (match b [(Box n) (scale n)]))",
                    "(match r_box [(Box n m) (+ n m)])",
                    "(Box extracted)",
                )
            };
            let r1 = s.repair(RepairAction::DefineForm {
                candidate: cid,
                expected_gen: eg,
                module: "app".to_owned(),
                source: fn_src.to_owned(),
            });
            if let Err(e) = r1 {
                return Reply {
                    detail: format!("define-form: {e:?}"),
                    ..reply_base("repair-err")
                };
            }
            if has_box {
                let r2 = s.repair(RepairAction::ReplaceRoot {
                    candidate: cid,
                    expected_gen: eg,
                    root: "r_box".to_owned(),
                    module: Some("app".to_owned()),
                    expr: replace_src.to_owned(),
                    extract: Some(extract_src.to_owned()),
                    extract_module: Some("app".to_owned()),
                    bind: Some("extracted".to_owned()),
                });
                if let Err(e) = r2 {
                    return Reply {
                        detail: format!("replace-root: {e:?}"),
                        ..reply_base("repair-err")
                    };
                }
            }
            match s.repair(RepairAction::RetryCommit {
                candidate: cid,
                expected_gen: eg,
            }) {
                Ok(RepairOutcome::Committed { new_gen, .. }) => Reply {
                    candidate: Some(candidate),
                    gen: Some(new_gen.0),
                    ..reply_base("committed")
                },
                other => Reply {
                    detail: format!("retry: {other:?}"),
                    ..reply_base("repair-err")
                },
            }
        }
    }
}

struct LiveSessionTest;

impl Test for LiveSessionTest {
    type State = ModelState;
    type Action = Action;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "gneiss-live-session".to_owned(),
            description: Some(
                "Pass 2 adversarial model test of Gneiss LiveSession: multi-candidate rebase, extract migrations, undefine/redefine GlobalId reuse, stale GcId epochs, and why_live GC completeness".to_owned(),
            ),
            max_steps: Some(30),
            bug: Some(BUG.to_owned()),
            services: None,
            hosts: vec!["live".to_owned()],
            concurrency: None,
            allow_pending: None,
            processes: None,
        }
    }

    fn hosts(&self) -> Hosts {
        Hosts::new().host("live", LiveHost)
    }

    fn state(&self) -> ModelState {
        ModelState::default()
    }

    fn choices(&self, w: &World<'_, ModelState>) -> Vec<Choice<Action>> {
        let s = &w.state;
        let mut out = vec![
            Choice::exact(Action::UpdateScale { delta: 1 }).weight(2),
            Choice::exact(Action::UpdateScale { delta: 2 }).weight(2),
            Choice::exact(Action::UpdateScale { delta: 5 }).weight(2),
            Choice::exact(Action::BindClosure { k: 0 }).weight(2),
            Choice::exact(Action::BindClosure { k: 7 }).weight(2),
            Choice::exact(Action::BindBox { v: 3 }).weight(2),
            Choice::exact(Action::BindBox { v: 42 }).weight(1),
            Choice::exact(Action::GcRevisions).weight(3),
            Choice::exact(Action::BreakScaleSig).weight(2),
            Choice::exact(Action::BreakBoxType).weight(2),
            Choice::exact(Action::UndefineScale).weight(1),
        ];
        if s.aux_delta.is_some() {
            out.push(Choice::exact(Action::EvalAux { x: 4 }).weight(2));
            out.push(Choice::exact(Action::BindAuxClosure).weight(2));
            out.push(Choice::exact(Action::UndefineAux).weight(2));
        } else {
            out.push(Choice::exact(Action::RedefineAux { delta: 20 }).weight(3));
            out.push(Choice::exact(Action::RedefineAux { delta: 10 }).weight(2));
        }
        if s.fn_k.is_some() {
            out.push(Choice::exact(Action::EvalFn).weight(3));
            out.push(
                Choice::exact(Action::InspectRoot {
                    root: "r_fn".into(),
                })
                .weight(1),
            );
            out.push(
                Choice::exact(Action::ReleaseRoot {
                    root: "r_fn".into(),
                })
                .weight(2),
            );
        }
        if s.box_v.is_some() {
            out.push(Choice::exact(Action::EvalBox).weight(3));
            out.push(
                Choice::exact(Action::InspectRoot {
                    root: "r_box".into(),
                })
                .weight(1),
            );
            out.push(
                Choice::exact(Action::ReleaseRoot {
                    root: "r_box".into(),
                })
                .weight(2),
            );
        }
        if s.has_aux_fn {
            out.push(
                Choice::exact(Action::ReleaseRoot {
                    root: "r_aux".into(),
                })
                .weight(2),
            );
        }
        for &gc_id in &s.retired_gc_ids {
            out.push(Choice::exact(Action::InspectStaleGcId { gc_id }).weight(2));
        }
        for c in &s.open_candidates {
            out.push(Choice::exact(Action::RepairStale { candidate: c.id }).weight(1));
            if c.base_gen < s.gen {
                out.push(Choice::exact(Action::RepairRebase { candidate: c.id }).weight(4));
            } else {
                out.push(
                    Choice::exact(Action::RepairDiscard {
                        candidate: c.id,
                        expected_gen: s.gen,
                    })
                    .weight(1),
                );
                out.push(
                    Choice::exact(Action::RepairShelve {
                        candidate: c.id,
                        expected_gen: s.gen,
                    })
                    .weight(1),
                );
                if matches!(c.kind, CandKind::ScaleSig | CandKind::UndefScale) {
                    out.push(
                        Choice::exact(Action::RepairRetryExpectFail {
                            candidate: c.id,
                            expected_gen: s.gen,
                        })
                        .weight(2),
                    );
                }
                if c.kind == CandKind::BoxTo2 && s.box_arity == 1 {
                    if s.box_v.is_some() && !c.staged_release_box {
                        out.push(
                            Choice::exact(Action::RepairStageReleaseRoot {
                                candidate: c.id,
                                expected_gen: s.gen,
                                root: "r_box".into(),
                            })
                            .weight(2),
                        );
                    }
                    out.push(
                        Choice::exact(Action::RepairCommitBoxExtract {
                            candidate: c.id,
                            expected_gen: s.gen,
                            has_box: s.box_v.is_some() && !c.staged_release_box,
                            to_arity: 2,
                        })
                        .weight(3),
                    );
                } else if c.kind == CandKind::BoxTo1 && s.box_arity == 2 {
                    out.push(
                        Choice::exact(Action::RepairCommitBoxExtract {
                            candidate: c.id,
                            expected_gen: s.gen,
                            has_box: s.box_v.is_some() && !c.staged_release_box,
                            to_arity: 1,
                        })
                        .weight(3),
                    );
                }
            }
        }
        out
    }

    fn act(&self, w: &mut World<'_, ModelState>, action: Action) -> Result<(), Failure> {
        w.send("live", action);
        Ok(())
    }

    fn reply(
        &self,
        w: &mut World<'_, ModelState>,
        sent: &Sent,
        raw_reply: JsonValue,
    ) -> Result<(), Failure> {
        let action: Action = serde_json::from_value(sent.action.clone())
            .map_err(|e| Failure::assert("decode-action", e.to_string()))?;
        let r: Reply = serde_json::from_value(raw_reply)
            .map_err(|e| Failure::assert("decode-reply", e.to_string()))?;
        let s = &mut w.state;

        match action {
            Action::UpdateScale { delta } => {
                expect_eq!("compat-publish-tag", r.tag.as_str(), "published");
                expect_eq!("compat-publish-gen", r.gen, Some(s.gen + 1));
                s.gen += 1;
                s.scale_delta = delta;
            }
            Action::BindClosure { k } => {
                expect_eq!("bind-closure-tag", r.tag.as_str(), "eval-ok");
                expect_eq!("bind-closure-gen", r.gen, Some(s.gen));
                if let Some(old) = s.live_fn_gc.take() {
                    s.pending_retire_gc_ids.push(old);
                }
                s.fn_k = Some(k);
                s.live_fn_gc = r.gc_id;
            }
            Action::BindBox { v } => {
                expect_eq!("bind-box-tag", r.tag.as_str(), "eval-ok");
                expect_eq!("bind-box-gen", r.gen, Some(s.gen));
                if let Some(old) = s.live_box_gc.take() {
                    s.pending_retire_gc_ids.push(old);
                }
                s.box_v = Some(v);
                s.live_box_gc = r.gc_id;
            }
            Action::BindAuxClosure => {
                expect_eq!("bind-aux-tag", r.tag.as_str(), "eval-ok");
                expect_eq!("bind-aux-gen", r.gen, Some(s.gen));
                s.has_aux_fn = true;
            }
            Action::EvalFn => {
                expect_eq!("eval-fn-tag", r.tag.as_str(), "eval-ok");
                expect_eq!("eval-fn-gen", r.gen, Some(s.gen));
                expect_eq!(
                    "eval-fn-value",
                    r.int_val,
                    Some(10 + s.scale_delta + s.fn_k.unwrap())
                );
            }
            Action::EvalBox => {
                expect_eq!("eval-box-tag", r.tag.as_str(), "eval-ok");
                expect_eq!("eval-box-gen", r.gen, Some(s.gen));
                expect_eq!(
                    "eval-box-value",
                    r.int_val,
                    Some(s.box_v.unwrap() + s.scale_delta)
                );
            }
            Action::EvalAux { x } => {
                expect_eq!("eval-aux-tag", r.tag.as_str(), "eval-ok");
                expect_eq!("eval-aux-value", r.int_val, Some(x + s.aux_delta.unwrap()));
            }
            Action::InspectRoot { .. } => {
                expect_eq!("inspect-root-tag", r.tag.as_str(), "inspect-ok");
            }
            Action::InspectStaleGcId { .. } => {
                if r.tag != "unknown-gc-id" {
                    return Err(Failure::assert("stale-gc-id-must-fail", r.detail));
                }
            }
            Action::ReleaseRoot { root } => {
                expect_eq!("release-root-tag", r.tag.as_str(), "release-ok");
                if root == "r_fn" {
                    s.fn_k = None;
                    if let Some(old) = s.live_fn_gc.take() {
                        s.pending_retire_gc_ids.push(old);
                    }
                } else if root == "r_box" {
                    s.box_v = None;
                    if let Some(old) = s.live_box_gc.take() {
                        s.pending_retire_gc_ids.push(old);
                    }
                } else if root == "r_aux" {
                    s.has_aux_fn = false;
                }
            }
            Action::UndefineAux => {
                if s.has_aux_fn {
                    expect_eq!("undef-aux-needs-repair", r.tag.as_str(), "needs-repair");
                    if !r.has_closure_obstacle {
                        return Err(Failure::assert(
                            "undef-aux-closure-obstacle",
                            format!("expected closure obstacle for r_aux: {}", r.detail),
                        ));
                    }
                    s.open_candidates.push(CandInfo {
                        id: r.candidate.unwrap(),
                        kind: CandKind::UndefAux,
                        base_gen: r.base_gen.unwrap(),
                        staged_release_box: false,
                        staged_release_aux: false,
                    });
                } else {
                    expect_eq!("undef-aux-published", r.tag.as_str(), "published");
                    expect_eq!("undef-aux-gen", r.gen, Some(s.gen + 1));
                    s.gen += 1;
                    s.aux_delta = None;
                }
            }
            Action::RedefineAux { delta } => {
                expect_eq!("redef-aux-published", r.tag.as_str(), "published");
                expect_eq!("redef-aux-gen", r.gen, Some(s.gen + 1));
                s.gen += 1;
                s.aux_delta = Some(delta);
            }
            Action::GcRevisions => {
                expect_eq!("gc-tag", r.tag.as_str(), "gc-ok");
                if r.live_revisions.unwrap_or(0) < 1 {
                    return Err(Failure::assert("gc-live-revisions", r.detail));
                }
                if r.zombie_revisions > 0 {
                    return Err(Failure::assert("gc-zero-zombie-revisions", r.detail));
                }
                s.retired_gc_ids.append(&mut s.pending_retire_gc_ids);
            }
            Action::BreakScaleSig => {
                expect_eq!("break-scale-tag", r.tag.as_str(), "needs-repair");
                expect_eq!("break-scale-base-gen", r.base_gen, Some(s.gen));
                if s.fn_k.is_some() && !r.has_closure_obstacle {
                    return Err(Failure::assert(
                        "break-scale-closure-obstacle",
                        format!(
                            "expected LiveClosureObstacle when r_fn is live: {}",
                            r.detail
                        ),
                    ));
                }
                s.open_candidates.push(CandInfo {
                    id: r.candidate.unwrap(),
                    kind: CandKind::ScaleSig,
                    base_gen: r.base_gen.unwrap(),
                    staged_release_box: false,
                    staged_release_aux: false,
                });
            }
            Action::BreakBoxType => {
                expect_eq!("break-box-tag", r.tag.as_str(), "needs-repair");
                expect_eq!("break-box-base-gen", r.base_gen, Some(s.gen));
                if s.box_v.is_some() && !r.has_value_obstacle {
                    return Err(Failure::assert(
                        "break-box-value-obstacle",
                        format!(
                            "expected LiveValueObstacle when r_box is live: {}",
                            r.detail
                        ),
                    ));
                }
                s.open_candidates.push(CandInfo {
                    id: r.candidate.unwrap(),
                    kind: if s.box_arity == 1 {
                        CandKind::BoxTo2
                    } else {
                        CandKind::BoxTo1
                    },
                    base_gen: r.base_gen.unwrap(),
                    staged_release_box: false,
                    staged_release_aux: false,
                });
            }
            Action::UndefineScale => {
                expect_eq!("undef-scale-tag", r.tag.as_str(), "needs-repair");
                expect_eq!("undef-scale-base-gen", r.base_gen, Some(s.gen));
                s.open_candidates.push(CandInfo {
                    id: r.candidate.unwrap(),
                    kind: CandKind::UndefScale,
                    base_gen: r.base_gen.unwrap(),
                    staged_release_box: false,
                    staged_release_aux: false,
                });
            }
            Action::RepairStale { .. } => {
                expect_eq!("stale-gen-rejected", r.tag.as_str(), "stale-gen");
            }
            Action::RepairRebase { candidate } => {
                expect_eq!("rebase-tag", r.tag.as_str(), "rebased");
                expect_eq!("rebase-base-gen", r.base_gen, Some(s.gen));
                if let Some(c) = s.open_candidates.iter_mut().find(|c| c.id == candidate) {
                    c.base_gen = s.gen;
                }
            }
            Action::RepairDiscard { candidate, .. } => {
                expect_eq!("discard-tag", r.tag.as_str(), "discarded");
                s.open_candidates.retain(|c| c.id != candidate);
            }
            Action::RepairShelve { candidate, .. } => {
                expect_eq!("shelve-tag", r.tag.as_str(), "shelved");
                s.open_candidates.retain(|c| c.id != candidate);
            }
            Action::RepairRetryExpectFail { .. } => {
                expect_eq!(
                    "retry-conditions-remain",
                    r.tag.as_str(),
                    "conditions-remain"
                );
            }
            Action::RepairStageReleaseRoot {
                candidate, root, ..
            } => {
                expect_eq!("stage-release-tag", r.tag.as_str(), "staged-release");
                if let Some(c) = s.open_candidates.iter_mut().find(|c| c.id == candidate) {
                    if root == "r_box" {
                        c.staged_release_box = true;
                    } else if root == "r_aux" {
                        c.staged_release_aux = true;
                    }
                }
            }
            Action::RepairCommitBoxExtract {
                candidate,
                to_arity,
                ..
            } => {
                if r.tag != "committed" {
                    return Err(Failure::assert("box-extract-commit", r.detail));
                }
                expect_eq!("box-extract-gen", r.gen, Some(s.gen + 1));
                let released_box = s
                    .open_candidates
                    .iter()
                    .find(|c| c.id == candidate)
                    .is_some_and(|c| c.staged_release_box);
                if released_box {
                    s.box_v = None;
                    s.live_box_gc = None;
                }
                s.gen += 1;
                s.box_arity = to_arity;
                s.open_candidates.retain(|c| c.id != candidate);
            }
        }
        Ok(())
    }

    fn check(&self, w: &World<'_, ModelState>) -> Result<(), Failure> {
        let app = w.app::<LiveApp>("live");
        let snap = app.snapshot();
        let s = &w.state;

        expect_eq!("active-gen", snap.gen, s.gen);

        let mut expected_roots = Vec::new();
        if s.fn_k.is_some() {
            expected_roots.push("r_fn".to_owned());
        }
        if s.box_v.is_some() {
            expected_roots.push("r_box".to_owned());
        }
        if s.has_aux_fn {
            expected_roots.push("r_aux".to_owned());
        }
        expected_roots.sort();
        expect_eq!("live-roots", snap.roots, expected_roots);

        let mut expected_cands: Vec<u64> = s.open_candidates.iter().map(|c| c.id).collect();
        expected_cands.sort();
        expect_eq!("open-candidates", snap.open_candidates, expected_cands);

        Ok(())
    }
}

fn main() {
    let tests: Vec<Box<dyn tear_host::ErasedTest>> =
        vec![Box::new(LiveSessionTest), Box::new(PmapTest)];
    if let Err(err) = serve_tests(tests) {
        eprintln!("tear-gneiss-live error: {err}");
        std::process::exit(1);
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum PmapAction {
    Insert { slot: usize, key: i64, val: i64 },
    Remove { slot: usize, key: i64 },
    CloneSlot { from: usize, to: usize },
    ClearSlot { slot: usize },
}

type PmapView = [Vec<(i64, i64)>; 4];
type PmapReply = (PmapView, [usize; 4], [Vec<Option<i64>>; 4]);

struct PmapApp {
    tx: mpsc::Sender<(PmapAction, mpsc::Sender<PmapReply>)>,
}

struct PmapHost;
impl Host for PmapHost {
    type App = PmapApp;
    type Action = PmapAction;
    type Reply = PmapReply;
    type Snap = ();

    fn open(&self, ctx: &HostCtx) -> Result<PmapApp, Failure> {
        let bug = ctx.bug.as_deref() == Some("alias-leak");
        let (tx, rx) = mpsc::channel::<(PmapAction, mpsc::Sender<PmapReply>)>();
        thread::spawn(move || {
            use gneiss::vm::pmap::PersistentMap;
            let mut maps: [PersistentMap<i64, i64>; 4] =
                std::array::from_fn(|_| PersistentMap::new());
            // Group IDs track the sharing that a broken mutable implementation might leak through.
            let mut groups = [0, 1, 2, 3];
            let mut next_group = 4;
            while let Ok((action, tx)) = rx.recv() {
                match action {
                    PmapAction::Insert { slot, key, val } => {
                        let changed = maps[slot].insert(key, val);
                        if bug && !maps[slot].is_empty() {
                            for i in 0..4 {
                                if i != slot && groups[i] == groups[slot] {
                                    maps[i] = changed.clone();
                                }
                            }
                        }
                        maps[slot] = changed;
                        groups[slot] = next_group;
                        next_group += 1;
                    }
                    PmapAction::Remove { slot, key } => {
                        maps[slot] = maps[slot].remove(&key);
                        groups[slot] = next_group;
                        next_group += 1;
                    }
                    PmapAction::CloneSlot { from, to } => {
                        maps[to] = maps[from].clone();
                        groups[to] = groups[from];
                    }
                    PmapAction::ClearSlot { slot } => {
                        maps[slot] = PersistentMap::new();
                        groups[slot] = next_group;
                        next_group += 1;
                    }
                }
                let entries = std::array::from_fn(|i| {
                    let mut entries = Vec::new();
                    maps[i].for_each(&mut |k, v| entries.push((*k, *v)));
                    entries
                });
                let lengths = std::array::from_fn(|i| maps[i].len());
                let gets = std::array::from_fn(|i| {
                    (0..10).map(|key| maps[i].get(&key).copied()).collect()
                });
                if tx.send((entries, lengths, gets)).is_err() {
                    break;
                }
            }
        });
        Ok(PmapApp { tx })
    }

    fn act(
        &self,
        app: &mut PmapApp,
        action: PmapAction,
        _: &HostCtx,
    ) -> Result<PmapReply, Failure> {
        let (tx, rx) = mpsc::channel();
        app.tx
            .send((action, tx))
            .map_err(|e| Failure::assert("pmap-send", e.to_string()))?;
        rx.recv()
            .map_err(|e| Failure::assert("pmap-recv", e.to_string()))
    }
}

struct PmapTest;
impl Test for PmapTest {
    type State = [BTreeMap<i64, i64>; 4];
    type Action = PmapAction;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "gneiss-vm-pmap".into(),
            description: Some("Persistent map snapshot isolation and BTreeMap equivalence".into()),
            max_steps: Some(30),
            bug: Some("alias-leak".into()),
            services: None,
            hosts: vec!["pmap".into()],
            concurrency: None,
            allow_pending: None,
            processes: None,
        }
    }
    fn hosts(&self) -> Hosts {
        Hosts::new().host("pmap", PmapHost)
    }
    fn state(&self) -> Self::State {
        std::array::from_fn(|_| BTreeMap::new())
    }
    fn choices(&self, _: &World<'_, Self::State>) -> Vec<Choice<PmapAction>> {
        let mut choices = Vec::new();
        for slot in 0..4 {
            for key in 0..10 {
                for val in -3..4 {
                    choices.push(Choice::exact(PmapAction::Insert { slot, key, val }));
                }
                choices.push(Choice::exact(PmapAction::Remove { slot, key }).weight(7));
            }
            choices.push(Choice::exact(PmapAction::ClearSlot { slot }).weight(10));
            for to in 0..4 {
                if slot != to {
                    choices
                        .push(Choice::exact(PmapAction::CloneSlot { from: slot, to }).weight(20));
                }
            }
        }
        choices
    }
    fn act(&self, w: &mut World<'_, Self::State>, action: PmapAction) -> Result<(), Failure> {
        w.send("pmap", action);
        Ok(())
    }
    fn reply(
        &self,
        w: &mut World<'_, Self::State>,
        sent: &Sent,
        raw: JsonValue,
    ) -> Result<(), Failure> {
        let action: PmapAction = serde_json::from_value(sent.action.clone())
            .map_err(|e| Failure::assert("pmap-action", e.to_string()))?;
        let (entries, lengths, gets): PmapReply = serde_json::from_value(raw)
            .map_err(|e| Failure::assert("pmap-reply", e.to_string()))?;
        match action {
            PmapAction::Insert { slot, key, val } => {
                w.state[slot].insert(key, val);
            }
            PmapAction::Remove { slot, key } => {
                w.state[slot].remove(&key);
            }
            PmapAction::CloneSlot { from, to } => {
                w.state[to] = w.state[from].clone();
            }
            PmapAction::ClearSlot { slot } => {
                w.state[slot].clear();
            }
        }
        for slot in 0..4 {
            let expected: Vec<_> = w.state[slot].iter().map(|(&k, &v)| (k, v)).collect();
            let expected_gets: Vec<_> = (0..10)
                .map(|key| w.state[slot].get(&key).copied())
                .collect();
            expect_eq!("pmap-len", lengths[slot], w.state[slot].len());
            expect_eq!("pmap-get", &gets[slot], &expected_gets);
            expect_eq!("pmap-order", &entries[slot], &expected);
        }
        Ok(())
    }
}
