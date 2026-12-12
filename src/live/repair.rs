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
        extract: Option<String>,
        extract_module: Option<String>,
        bind: Option<String>,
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
        extract: Option<String>,
        extract_module: Option<String>,
        bind: Option<String>,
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
fn expression_span(file: u32, source: &str) -> Result<Span> {
    match sexp_scan::read(file, source)?.as_slice() {
        [form] => Ok(form.span),
        _ => Err(Diagnostic::new(
            Span::new(file, 0, source.len()),
            "eval requires one expression",
        )),
    }
}

fn is_binding_name(name: &str) -> bool {
    // Binding names are unqualified value identifiers, excluding literals and special forms.
    lexer::lower(name)
        && !matches!(
            name,
            "module"
                | "import"
                | "as"
                | "export"
                | "define-type"
                | "define-record"
                | "decl"
                | "define"
                | "define-fn"
                | "fn"
                | "let"
                | "if"
                | "match"
                | "and"
                | "or"
                | "~>"
                | "->"
                | "true"
                | "false"
        )
        && !(name.starts_with('-') && name.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
}

fn nonportable(ty: &CoreType, types: Option<&BTreeMap<TypeId, CoreTypeDecl>>) -> Option<String> {
    match ty {
        CoreType::Fun(..) => Some("contains a function type".into()),
        CoreType::Adt(id, _) if types.is_some_and(|types| !types.contains_key(id)) => Some(
            format!("nominal type {:016x} is absent from the candidate", id.0),
        ),
        CoreType::Fiber(_)
        | CoreType::Chan(_)
        | CoreType::Prim(
            PrimType::Switch
            | PrimType::Clock
            | PrimType::Fs
            | PrimType::Net
            | PrimType::Source
            | PrimType::Sink,
        )
        | CoreType::Adt(crate::vm::prims::ENV, _) => Some("contains a runtime handle".into()),
        CoreType::Adt(_, args) => args.iter().find_map(|arg| nonportable(arg, types)),
        CoreType::Vec(t) | CoreType::IntMap(t) | CoreType::StrMap(t) => nonportable(t, types),
        CoreType::Prim(_) | CoreType::Var(_) => None,
    }
}

fn eval_root(name: &str, output: EvalOutput) -> LiveRoot {
    LiveRoot {
        static_scheme: output.static_scheme,
        static_type: output.static_type,
        name: name.to_owned(),
        value: output.value,
        ty: output.ty,
        created_gen: output.gen,
        origin_revision: Some(output.revision),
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
    fn replacement_scope(&self, candidate: &Candidate, compiled: &CompiledProject) -> Self {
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
        staged.update_entry_module(&generation.modules);
        staged.active_gen = Rc::new(generation);
        staged.core = core.clone();
        staged.sources.clone_from(&candidate.sources);
        staged
            .roots
            .retain(|name, _| !candidate.root_plan.contains_key(name));
        staged
    }

    /// Evaluate with a lexical migration binding. A root shadowed here must stay
    /// alive during evaluation and be visible again to the next replacement.
    fn construct(
        &mut self,
        module: Option<&str>,
        expr: &str,
        binding: Option<LiveRoot>,
        check_only: bool,
    ) -> Result<EvalOutput> {
        let shadow = binding.map(|binding| {
            let name = binding.name.clone();
            let prior = self.roots.insert(name.clone(), binding);
            if let Some(root) = &prior {
                self.transient_roots.push(root.value);
            }
            (name, prior)
        });
        let file = self.active_gen.modules.len() as u32;
        let result = self
            .eval_checked(module, expr, None, check_only)
            .map_err(|d| d.with_inline_source(file, expr));
        if let Some((name, prior)) = shadow {
            if let Some(prior) = prior {
                self.roots.insert(name, prior);
                self.transient_roots.pop();
            } else {
                self.roots.remove(&name);
            }
        }
        result
    }

    /// The same projection and portability rule is used in the dry run and on
    /// the private commit heap. Only the latter executes user code.
    fn extract_root(
        &mut self,
        root: &str,
        plan: &RootPlan,
        types: Option<&BTreeMap<TypeId, CoreTypeDecl>>,
        check_only: bool,
    ) -> std::result::Result<Option<LiveRoot>, RepairError> {
        let RootPlan::Replace {
            module,
            extract: Some(expr),
            extract_module,
            bind,
            ..
        } = plan
        else {
            return Ok(None);
        };
        let file = self.active_gen.modules.len() as u32;
        let invalid = |d: Diagnostic| RepairError::InvalidReplacement {
            root: root.to_owned(),
            diagnostic: d.with_inline_source(file, expr),
        };
        let result = self
            .eval_checked(
                extract_module.as_deref().or(module.as_deref()),
                expr,
                None,
                check_only,
            )
            .map_err(|d| {
                if check_only {
                    invalid(d)
                } else {
                    RepairError::RuntimeTrap(d.with_inline_source(file, expr))
                }
            })?;
        if let Some(reason) = nonportable(&result.ty, types) {
            let span = expression_span(file, expr).map_err(invalid)?;
            let ty = info::format_type(&result.ty, &self.active_gen.types);
            return Err(invalid(Diagnostic::new(
                span,
                format!("extracted type {ty} is not portable across generations: {reason}"),
            )));
        }
        Ok(Some(eval_root(bind.as_deref().unwrap_or("old"), result)))
    }

    fn check_replacements(
        &mut self,
        candidate: &Candidate,
        compiled: Option<&CompiledProject>,
    ) -> std::result::Result<(), RepairError> {
        let mut scope = None;
        // With verified Core, analyze supplied its exact type declarations.
        let types = compiled.map(|_| &candidate.recovered_types);
        for (root, plan) in &candidate.root_plan {
            if let RootPlan::Replace { module, expr, .. } = plan {
                if !self.roots.contains_key(root) {
                    return Err(RepairError::UnknownRoot(root.clone()));
                }
                let binding = self.extract_root(root, plan, types, true)?;
                if let Some(compiled) = compiled {
                    let scope =
                        scope.get_or_insert_with(|| self.replacement_scope(candidate, compiled));
                    scope
                        .construct(module.as_deref(), expr, binding, true)
                        .map_err(|diagnostic| RepairError::InvalidReplacement {
                            root: root.clone(),
                            diagnostic,
                        })?;
                }
            }
        }
        Ok(())
    }

    /// Keep each intermediate traced across later extracts, initializers and constructors.
    fn extract_roots(
        &mut self,
        candidate: &Candidate,
        compiled: &CompiledProject,
    ) -> std::result::Result<BTreeMap<String, LiveRoot>, RepairError> {
        let mut extracted = BTreeMap::new();
        for (root, plan) in &candidate.root_plan {
            if let Some(binding) =
                self.extract_root(root, plan, Some(&candidate.recovered_types), false)?
            {
                self.transient_roots.push(binding.value);
                extracted.insert(root.clone(), binding);
            }
        }
        if !extracted.is_empty() {
            let types = candidate.recovered_types.keys().copied().collect();
            let schemes = compiled
                .core
                .defs
                .iter()
                .map(|d| (d.id.clone(), d.scheme.clone()))
                .collect();
            if let Some(condition) = obstacles::scan_roots(self, &schemes, &types, &extracted)
                .into_iter()
                .next()
            {
                let (root, reason) = match condition {
                    Condition::LiveClosureObstacle { root, reason, .. } => (root, reason),
                    Condition::LiveValueObstacle {
                        root, type_name, ..
                    } => (root, format!("retains removed type {type_name}")),
                    _ => unreachable!("heap scans only report live obstacles"),
                };
                let revision =
                    &self.revisions[&extracted[&root].origin_revision.expect("extracted by eval")];
                let span = revision.span;
                let source = &self.snapshots[&revision.snapshot].files[&span.file_id].text;
                return Err(RepairError::InvalidReplacement {
                    root,
                    diagnostic: Diagnostic::new(
                        span,
                        format!("extracted value is not portable across generations: {reason}"),
                    )
                    .with_inline_source(span.file_id, source),
                });
            }
        }
        Ok(extracted)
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
                root,
                module,
                expr,
                extract,
                extract_module,
                bind,
                ..
            } => {
                if !self.roots.contains_key(&root) {
                    return Err(RepairError::UnknownRoot(root));
                }
                let invalid = |diagnostic| RepairError::InvalidReplacement {
                    root: root.clone(),
                    diagnostic,
                };
                let file = candidate.sources.len() as u32;
                expression_span(file, &expr)
                    .map_err(|d| invalid(d.with_inline_source(file, &expr)))?;
                if let Some(name) = &bind {
                    if !is_binding_name(name) {
                        return Err(invalid(
                            Diagnostic::new(
                                Span::new(file, 0, name.len()),
                                "bind must be a simple identifier",
                            )
                            .with_inline_source(file, name),
                        ));
                    }
                }
                candidate.root_plan.insert(
                    root,
                    RootPlan::Replace {
                        module,
                        expr,
                        extract,
                        extract_module,
                        bind,
                    },
                );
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
            }
            RetryCommit { .. } => (),
        }
        // An external release satisfies a staged release. Rebase also drops
        // replacements for roots that no longer exist in the live session.
        candidate.root_plan.retain(|root, plan| {
            self.roots.contains_key(root) || (!rebase && matches!(plan, RootPlan::Replace { .. }))
        });
        let skipped = candidate.root_plan.keys().cloned().collect();
        let (prepared, conditions, recovered_types) =
            analysis::analyze(self, &candidate.sources, &skipped);
        candidate.conditions = conditions.clone();
        candidate.recovered_types = recovered_types;
        self.check_replacements(&candidate, prepared.as_ref())?;
        if committing {
            if !conditions.is_empty() {
                return Err(RepairError::ConditionsRemain {
                    candidate: id,
                    conditions,
                });
            }
            let compiled = prepared.expect("condition-free candidate has verified Core");
            let mut staged = self.clone();
            let mut extracted = staged.extract_roots(&candidate, &compiled)?;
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
                    RootPlan::Replace { module, expr, .. } => {
                        let result = staged
                            .construct(module.as_deref(), expr, extracted.remove(root), false)
                            .map_err(RepairError::RuntimeTrap)?;
                        staged.transient_roots.push(result.value);
                        replacements.insert(root.clone(), eval_root(root, result));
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
