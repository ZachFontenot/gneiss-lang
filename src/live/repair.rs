//! Candidate ownership, guarded repair actions, and atomic root publication.
use super::*;
use crate::vm::heap::GcId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CandidateId(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateStatus {
    Open,
    Shelved,
    Committed,
    Discarded,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathStep {
    Root(String),
    VecIndex(usize),
    AdtField { ctor: String, field: usize },
    ClosureCapture { index: usize, name: String },
    CtorArg(usize),
    PrimArg(usize),
    IntMapValue(i64),
    StrMapValue(String),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetainingPath(pub Vec<PathStep>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObstacleTarget {
    Def(DefId),
    Type(TypeId),
}
#[derive(Clone, Debug)]
pub enum Condition {
    CompileError {
        diagnostic: Diagnostic,
    },
    IncompatibleCaller {
        def_id: DefId,
        changed_target: DefId,
        expected_scheme: TypeScheme,
        actual_scheme: Option<TypeScheme>,
        span: Span,
    },
    LiveClosureObstacle {
        root: String,
        path: RetainingPath,
        gc_id: Option<GcId>,
        revision: RevisionId,
        def_id: Option<DefId>,
        changed_target: ObstacleTarget,
        reason: String,
    },
    LiveValueObstacle {
        root: String,
        path: RetainingPath,
        gc_id: Option<GcId>,
        old_type_id: TypeId,
        type_name: String,
    },
}
#[derive(Clone, Debug)]
pub enum RepairAction {
    DefineForm {
        candidate: CandidateId,
        expected_gen: GenId,
        module: String,
        source: String,
    },
    EditSources {
        candidate: CandidateId,
        expected_gen: GenId,
        edits: BTreeMap<String, String>,
    },
    ReplaceRoot {
        candidate: CandidateId,
        expected_gen: GenId,
        root: String,
        module: Option<String>,
        expr: String,
    },
    ReleaseRoot {
        candidate: CandidateId,
        expected_gen: GenId,
        root: String,
    },
    RetryCommit {
        candidate: CandidateId,
        expected_gen: GenId,
    },
    Shelve {
        candidate: CandidateId,
        expected_gen: GenId,
    },
    Discard {
        candidate: CandidateId,
        expected_gen: GenId,
    },
    Rebase {
        candidate: CandidateId,
    },
}
#[derive(Clone, Debug)]
pub enum RepairError {
    StaleGeneration {
        expected: GenId,
        active: GenId,
    },
    UnknownCandidate(CandidateId),
    CandidateNotOpen {
        candidate: CandidateId,
        status: CandidateStatus,
    },
    UnknownModule(String),
    UnknownRoot(String),
    SpliceFailed(Diagnostic),
    InvalidReplacement {
        root: String,
        diagnostic: Diagnostic,
    },
    ConditionsRemain {
        candidate: CandidateId,
        conditions: Vec<Condition>,
    },
    RuntimeTrap(Diagnostic),
}
#[derive(Clone, Debug)]
pub enum RepairOutcome {
    Updated {
        candidate: CandidateId,
        base_gen: GenId,
        conditions: Vec<Condition>,
    },
    Committed {
        new_gen: GenId,
        updated_defs: Vec<DefId>,
        unchanged_defs: Vec<DefId>,
        replaced_roots: Vec<String>,
        released_roots: Vec<String>,
    },
    Shelved(CandidateId),
    Discarded(CandidateId),
    Rebased {
        candidate: CandidateId,
        base_gen: GenId,
        conditions: Vec<Condition>,
    },
}
#[derive(Clone, Debug)]
pub(super) enum SourceEdit {
    Module {
        key: String,
        source: Option<String>,
    },
    Form {
        key: String,
        file: u32,
        source: String,
    },
    Remove {
        key: String,
        file: u32,
        name: String,
    },
}
#[derive(Clone, Debug)]
pub enum RootPlan {
    Replace {
        module: Option<String>,
        expr: String,
    },
    Release,
}
#[derive(Clone, Debug)]
pub struct Candidate {
    pub id: CandidateId,
    pub base_gen: GenId,
    pub status: CandidateStatus,
    pub sources: BTreeMap<String, String>,
    pub conditions: Vec<Condition>,
    pub recovered_types: BTreeMap<TypeId, CoreTypeDecl>,
    pub root_plan: BTreeMap<String, RootPlan>,
    pub(super) edits: Vec<SourceEdit>,
}
impl Candidate {
    fn finish(&mut self, status: CandidateStatus) {
        self.status = status;
        self.sources.clear();
        self.edits = Vec::new();
        self.root_plan.clear();
        self.conditions = Vec::new();
        self.recovered_types.clear();
    }
}
impl LiveSession {
    pub fn candidate(&self, id: CandidateId) -> Option<&Candidate> {
        self.candidates.get(&id)
    }
    pub fn candidates(&self) -> &BTreeMap<CandidateId, Candidate> {
        &self.candidates
    }
    pub(super) fn open_candidate(
        &mut self,
        sources: BTreeMap<String, String>,
        conditions: Vec<Condition>,
        recovered_types: BTreeMap<TypeId, CoreTypeDecl>,
    ) -> PublishOutcome {
        let id = CandidateId(self.next_candidate);
        self.next_candidate += 1;
        let edits = self
            .sources
            .keys()
            .chain(sources.keys())
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .filter(|key| self.sources.get(key) != sources.get(key))
            .map(|key| SourceEdit::Module {
                source: sources.get(&key).cloned(),
                key,
            })
            .collect();
        self.candidates.insert(
            id,
            Candidate {
                id,
                base_gen: self.active_gen.id,
                status: CandidateStatus::Open,
                sources,
                conditions: conditions.clone(),
                recovered_types,
                root_plan: BTreeMap::new(),
                edits,
            },
        );
        PublishOutcome::NeedsRepair {
            candidate: id,
            base_gen: self.active_gen.id,
            conditions,
        }
    }
    fn source_key(&self, candidate: &Candidate, module: &str) -> String {
        self.active_gen
            .modules
            .get(module)
            .and_then(|m| m.path.clone())
            .or_else(|| {
                candidate.sources.iter().find_map(|(path, source)| {
                    source_header(0, source)
                        .ok()
                        .filter(|m| m.name == module)
                        .map(|_| path.clone())
                })
            })
            .unwrap_or_else(|| module.to_owned())
    }
    fn replacement_scope(&self, candidate: &Candidate, compiled: &CompiledProject) -> Result<Self> {
        let mut staged = self.clone();
        let core = &compiled.core;
        let mut generation = (*self.active_gen).clone();
        generation.modules = compiled.modules.clone();
        generation.type_metadata = compiled.type_metadata.clone();
        generation.types = core.types.iter().map(|t| (t.id, t.clone())).collect();
        generation.def_indices = core
            .defs
            .iter()
            .enumerate()
            .map(|(index, def)| (def.id.clone(), index))
            .collect();
        staged.active_gen = Rc::new(generation);
        staged.core = core.clone();
        staged
            .roots
            .retain(|name, _| !candidate.root_plan.contains_key(name));
        Ok(staged)
    }
    fn check_replacements(
        &self,
        candidate: &Candidate,
        compiled: &CompiledProject,
    ) -> std::result::Result<(), RepairError> {
        let mut scope = self
            .replacement_scope(candidate, compiled)
            .map_err(RepairError::SpliceFailed)?;
        for (root, plan) in &candidate.root_plan {
            if !self.roots.contains_key(root) {
                return Err(RepairError::UnknownRoot(root.clone()));
            }
            if let RootPlan::Replace { module, expr } = plan {
                scope
                    .eval_checked(module.as_deref(), expr, None, true)
                    .map_err(|diagnostic| RepairError::InvalidReplacement {
                        root: root.clone(),
                        diagnostic,
                    })?;
            }
        }
        Ok(())
    }
    pub fn repair(
        &mut self,
        action: RepairAction,
    ) -> std::result::Result<RepairOutcome, RepairError> {
        use RepairAction::*;
        let (id, expected) = match &action {
            DefineForm {
                candidate,
                expected_gen,
                ..
            }
            | EditSources {
                candidate,
                expected_gen,
                ..
            }
            | ReplaceRoot {
                candidate,
                expected_gen,
                ..
            }
            | ReleaseRoot {
                candidate,
                expected_gen,
                ..
            }
            | RetryCommit {
                candidate,
                expected_gen,
            }
            | Shelve {
                candidate,
                expected_gen,
            }
            | Discard {
                candidate,
                expected_gen,
            } => (*candidate, Some(*expected_gen)),
            Rebase { candidate } => (*candidate, None),
        };
        if let Some(expected) = expected {
            if expected != self.active_gen.id {
                return Err(RepairError::StaleGeneration {
                    expected,
                    active: self.active_gen.id,
                });
            }
        }
        let mut candidate = self
            .candidates
            .get(&id)
            .cloned()
            .ok_or(RepairError::UnknownCandidate(id))?;
        let rebase = matches!(action, Rebase { .. });
        if candidate.status != CandidateStatus::Open
            && !(rebase && candidate.status == CandidateStatus::Shelved)
        {
            return Err(RepairError::CandidateNotOpen {
                candidate: id,
                status: candidate.status,
            });
        }
        if !rebase && candidate.base_gen != self.active_gen.id {
            return Err(RepairError::StaleGeneration {
                expected: candidate.base_gen,
                active: self.active_gen.id,
            });
        }
        let committing = matches!(action, RetryCommit { .. });
        match action {
            DefineForm { module, source, .. } => {
                let key = self.source_key(&candidate, &module);
                let old = candidate
                    .sources
                    .get(&key)
                    .ok_or_else(|| RepairError::UnknownModule(module.clone()))?;
                let file = self
                    .active_gen
                    .modules
                    .get(&module)
                    .map_or(0, |m| m.file_id);
                let edited =
                    splice::define_form(file, old, &source).map_err(RepairError::SpliceFailed)?;
                candidate.sources.insert(key.clone(), edited);
                candidate.edits.push(SourceEdit::Form { key, file, source });
            }
            EditSources { edits, .. } => {
                for (module, source) in edits {
                    let key = self.source_key(&candidate, &module);
                    candidate.sources.insert(key.clone(), source.clone());
                    candidate.edits.push(SourceEdit::Module {
                        key,
                        source: Some(source),
                    });
                }
            }
            ReplaceRoot {
                root, module, expr, ..
            } => {
                if !self.roots.contains_key(&root) {
                    return Err(RepairError::UnknownRoot(root));
                }
                let file = candidate.sources.len() as u32;
                let parsed = (|| {
                    let forms = lexer::read(file, &expr)?;
                    if forms.len() != 1 {
                        return Err(Diagnostic::new(
                            Span::new(file, 0, expr.len()),
                            "eval requires one expression",
                        ));
                    }
                    Ok(())
                })();
                parsed.map_err(|diagnostic| RepairError::InvalidReplacement {
                    root: root.clone(),
                    diagnostic,
                })?;
                candidate
                    .root_plan
                    .insert(root, RootPlan::Replace { module, expr });
            }
            ReleaseRoot { root, .. } => {
                if !self.roots.contains_key(&root) {
                    return Err(RepairError::UnknownRoot(root));
                }
                candidate.root_plan.insert(root, RootPlan::Release);
            }
            Shelve { .. } | Discard { .. } => {
                let shelved = matches!(action, Shelve { .. });
                if shelved {
                    candidate.status = CandidateStatus::Shelved;
                } else {
                    candidate.finish(CandidateStatus::Discarded);
                }
                self.candidates.insert(id, candidate);
                return Ok(if shelved {
                    RepairOutcome::Shelved(id)
                } else {
                    RepairOutcome::Discarded(id)
                });
            }
            Rebase { .. } => {
                let mut sources = self.sources.clone();
                for edit in &candidate.edits {
                    match edit {
                        SourceEdit::Module { key, source } => {
                            if let Some(source) = source {
                                sources.insert(key.clone(), source.clone());
                            } else {
                                sources.remove(key);
                            }
                        }
                        SourceEdit::Form { key, file, source } => {
                            let old = sources
                                .get(key)
                                .ok_or_else(|| RepairError::UnknownModule(key.clone()))?;
                            let edited = splice::define_form(*file, old, source)
                                .map_err(RepairError::SpliceFailed)?;
                            sources.insert(key.clone(), edited);
                        }
                        SourceEdit::Remove { key, file, name } => {
                            let old = sources
                                .get(key)
                                .ok_or_else(|| RepairError::UnknownModule(key.clone()))?;
                            let edited = splice::undefine(*file, old, name)
                                .map_err(RepairError::SpliceFailed)?;
                            sources.insert(key.clone(), edited);
                        }
                    }
                }
                candidate.sources = sources;
                candidate.base_gen = self.active_gen.id;
                candidate.status = CandidateStatus::Open;
                for root in candidate.root_plan.keys() {
                    if !self.roots.contains_key(root) {
                        return Err(RepairError::UnknownRoot(root.clone()));
                    }
                }
            }
            RetryCommit { .. } => (),
        }
        let skipped = candidate.root_plan.keys().cloned().collect();
        let (prepared, conditions, recovered_types) =
            analysis::analyze(self, &candidate.sources, &skipped);
        candidate.conditions = conditions.clone();
        candidate.recovered_types = recovered_types;
        if let Some(compiled) = &prepared {
            self.check_replacements(&candidate, compiled)?;
        }
        if committing {
            if !conditions.is_empty() {
                return Err(RepairError::ConditionsRemain {
                    candidate: id,
                    conditions,
                });
            }
            let compiled = prepared.expect("condition-free candidate has verified Core");
            let mut staged = self.clone();
            // Preserve old roots as GC roots during constant initialization. They are
            // removed from expression scope only after the generation is staged.
            let published = staged
                .stage_publication(candidate.sources.clone(), compiled)
                .map_err(RepairError::RuntimeTrap)?;
            staged
                .roots
                .retain(|root, _| !candidate.root_plan.contains_key(root));
            let mut replacements = BTreeMap::new();
            let mut released_roots = Vec::new();
            for (root, plan) in &candidate.root_plan {
                match plan {
                    RootPlan::Release => released_roots.push(root.clone()),
                    RootPlan::Replace { module, expr } => {
                        let result = staged
                            .eval(module.as_deref(), expr, None)
                            .map_err(RepairError::RuntimeTrap)?;
                        replacements.insert(
                            root.clone(),
                            LiveRoot {
                                name: root.clone(),
                                value: result.value,
                                ty: result.ty,
                                created_gen: staged.active_gen.id,
                                origin_revision: Some(result.revision),
                            },
                        );
                        // Protect earlier replacement values from GC while later ones run.
                        staged.transient_roots = replacements.values().map(|r| r.value).collect();
                    }
                }
            }
            let replaced_roots = replacements.keys().cloned().collect();
            staged.roots.extend(replacements);
            staged.transient_roots.clear();
            staged.vm.set_live_roots(staged.retained_values());
            candidate.finish(CandidateStatus::Committed);
            staged.candidates.insert(id, candidate);
            *self = staged;
            let PublishOutcome::Published {
                new_gen,
                updated_defs,
                unchanged_defs,
            } = published
            else {
                unreachable!()
            };
            return Ok(RepairOutcome::Committed {
                new_gen,
                updated_defs,
                unchanged_defs,
                replaced_roots,
                released_roots,
            });
        }
        let base_gen = candidate.base_gen;
        self.candidates.insert(id, candidate);
        Ok(if rebase {
            RepairOutcome::Rebased {
                candidate: id,
                base_gen,
                conditions,
            }
        } else {
            RepairOutcome::Updated {
                candidate: id,
                base_gen,
                conditions,
            }
        })
    }
}
