//! Verified, transactional live evaluation and compatible publication.
mod analysis;
mod formatter;
pub mod frontend;
pub use frontend::*;
pub mod protocol;
mod protocol_encode;
pub mod server;
pub use server::LiveServer;
pub mod gc;
pub mod info;
pub mod inspect;
pub mod manifest;
pub use gc::*;
pub use info::*;
pub use inspect::*;
pub use manifest::*;
mod obstacles;
mod pure_init;
pub mod repair;
pub use repair::*;
pub mod splice;
pub mod store;
pub mod test_cache;
pub use test_cache::*;
use crate::{
    core::{ir::*, verify},
    diag::{Diagnostic, Result},
    resolve, sexp_scan,
    span::{FileId, Span},
    syntax::lexer,
    vm::{
        bytecode::{CodeStore, GenTable, RevisionId},
        compile,
        heap::{GlobalId, Value},
        vm::Vm,
    },
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};
pub use store::*;

/// Default cooperative fuel for one pure live test. Evidence-based tests are
/// tiny; a non-terminating test is bounded rather than allowed to lock a server.
const TEST_FUEL: u64 = 10_000_000;

struct DiscoveredTest {
    module: String,
    name: String,
    def: CoreDef,
    key: TestKey,
}

#[derive(Clone, Debug)]
pub struct EvalOutput {
    /// Compiler-owned static type, including sealed module capabilities.
    pub static_scheme: Option<String>,
    pub static_type: Option<String>,
    pub value: Value,
    pub ty: CoreType,
    pub stdout: String,
    pub stderr: String,
    pub gen: GenId,
    pub revision: RevisionId,
}
#[derive(Clone, Debug)]
pub enum PublishOutcome {
    Published {
        new_gen: GenId,
        updated_defs: Vec<DefId>,
        unchanged_defs: Vec<DefId>,
    },
    Rejected {
        diagnostic: Diagnostic,
    },
    NeedsRepair {
        candidate: CandidateId,
        base_gen: GenId,
        conditions: Vec<Condition>,
    },
}
#[derive(Clone)]
pub struct LiveSession {
    pub active_gen: Rc<Generation>,
    pub roots: BTreeMap<String, LiveRoot>,
    pub revisions: BTreeMap<RevisionId, Revision>,
    pub snapshots: BTreeMap<SnapshotId, SourceSnapshot>,
    pub vm: Vm,
    frontend: Rc<dyn Frontend>,
    candidates: BTreeMap<CandidateId, Candidate>,
    next_candidate: u64,
    core: CoreProgram,
    sources: BTreeMap<String, String>,
    search_roots: Vec<PathBuf>,
    next_snapshot: u64,
    transient_roots: Vec<Value>,
    pinned_generations: BTreeMap<GenId, Rc<Generation>>,
    active_snapshot: Option<SnapshotId>,
    global_slots: BTreeMap<DefId, GlobalId>,
    entry_module: Option<String>,
    sysroot: Option<crate::project::Sysroot>,
    cache_disabled: bool,
    formatter: Rc<std::cell::RefCell<Option<formatter::WarmFormatter>>>,
    test_cache: TestVerdictCache,
    last_publish_used_delta: bool,
}
impl LiveSession {
    /// Heap roots shared by explicit and automatic collections.
    fn retained_values(&self) -> Vec<Value> {
        self.roots
            .values()
            .map(|root| root.value)
            .chain(self.transient_roots.iter().copied())
            .chain(
                self.pinned_generations
                    .values()
                    .flat_map(|generation| generation.constants.values().copied()),
            )
            .collect()
    }

    pub fn from_sources(sources: BTreeMap<String, String>) -> Result<Self> {
        Self::from_sources_with_frontend(sources, Rc::new(SeedFrontend))
    }
    pub fn with_frontend(
        sources: BTreeMap<String, String>,
        frontend: Box<dyn Frontend>,
    ) -> Result<Self> {
        Self::from_sources_with_frontend(sources, Rc::from(frontend))
    }
    pub fn from_sources_with_frontend(
        sources: BTreeMap<String, String>,
        frontend: Rc<dyn Frontend>,
    ) -> Result<Self> {
        let table = Arc::new(GenTable::default());
        let mut session = Self {
            active_gen: Rc::new(Generation {
                id: GenId(0),
                table: table.clone(),
                modules: BTreeMap::new(),
                types: BTreeMap::new(),
                type_metadata: BTreeMap::new(),
                revisions: BTreeMap::new(),
                constants: BTreeMap::new(),
                type_dependents: BTreeMap::new(),
                def_dependents: BTreeMap::new(),
                def_indices: BTreeMap::new(),
            }),
            roots: BTreeMap::new(),
            revisions: BTreeMap::new(),
            snapshots: BTreeMap::new(),
            vm: Vm::new_live(CodeStore::default(), table),
            frontend,
            candidates: BTreeMap::new(),
            next_candidate: 1,
            core: CoreProgram::default(),
            sources: BTreeMap::new(),
            search_roots: Vec::new(),
            next_snapshot: 1,
            transient_roots: Vec::new(),
            pinned_generations: BTreeMap::new(),
            active_snapshot: None,
            global_slots: BTreeMap::new(),
            entry_module: None,
            sysroot: None,
            cache_disabled: false,
            formatter: Rc::new(std::cell::RefCell::new(None)),
            test_cache: TestVerdictCache::new(),
            last_publish_used_delta: false,
        };
        match session.publish(sources) {
            PublishOutcome::Published { .. } => Ok(session),
            PublishOutcome::Rejected { diagnostic } => Err(diagnostic),
            PublishOutcome::NeedsRepair { conditions, .. } => {
                let diagnostic = conditions
                    .into_iter()
                    .find_map(|c| match c {
                        Condition::CompileError { diagnostic } => Some(diagnostic),
                        _ => None,
                    })
                    .expect("initial load has no retained obstacles");
                Err(diagnostic)
            }
        }
    }
    /// Select the module used by eval when no module is supplied. Initially this
    /// is the first dependency root in deterministic resolver order; unrelated
    /// roots are ambiguous, so callers with an explicit entry should set it.
    pub fn set_entry_module(&mut self, module: &str) -> Result<()> {
        if !self.active_gen.modules.contains_key(module) {
            return Err(Diagnostic::new(
                Span::default(),
                format!("unknown module: {module}"),
            ));
        }
        self.entry_module = Some(module.to_owned());
        Ok(())
    }
    /// Keep an explicit entry if it survives, otherwise select the same
    /// dependency root for both candidate checks and published evaluations.
    fn update_entry_module(&mut self, modules: &BTreeMap<String, LoadedModule>) {
        if self
            .entry_module
            .as_ref()
            .is_none_or(|entry| !modules.contains_key(entry))
        {
            let imported: BTreeSet<_> = modules
                .values()
                .flat_map(|module| &module.forms)
                .filter(|form| form.kind == "import")
                .filter_map(|form| form.name.as_deref())
                .collect();
            self.entry_module = modules
                .keys()
                .find(|name| !imported.contains(name.as_str()))
                .cloned();
        }
    }
    pub fn load_project(&mut self, sources: BTreeMap<String, String>) -> PublishOutcome {
        self.publish(sources)
    }
    pub fn set_search_roots(&mut self, roots: Vec<PathBuf>) {
        self.search_roots = roots;
    }
    pub fn with_search_roots(mut self, roots: Vec<PathBuf>) -> Self {
        self.set_search_roots(roots);
        self
    }
    pub fn apply_edits(&mut self, edits: BTreeMap<String, String>) -> PublishOutcome {
        let mut sources = self.sources.clone();
        for (key, source) in edits {
            let path = self
                .active_gen
                .modules
                .get(&key)
                .and_then(|m| m.path.clone())
                .unwrap_or(key);
            sources.insert(path, source);
        }
        self.publish(sources)
    }
    pub fn load_module(&mut self, path: Option<&str>, source: &str) -> PublishOutcome {
        let module = match source_header(0, source) {
            Ok(m) => m,
            Err(_) => {
                let key = path
                    .map(str::to_owned)
                    .or_else(|| {
                        (self.sources.len() == 1)
                            .then(|| self.sources.keys().next().unwrap().clone())
                    })
                    .unwrap_or_else(|| "<module>".to_owned());
                return self.apply_edits(BTreeMap::from([(key, source.to_owned())]));
            }
        };
        let key = self
            .active_gen
            .modules
            .get(&module.name)
            .and_then(|m| m.path.clone())
            .unwrap_or_else(|| path.unwrap_or(&module.name).to_owned());
        let mut edits = BTreeMap::from([(key, source.to_owned())]);
        let roots: Vec<_> = path
            .and_then(|path| Path::new(path).parent())
            .map(Path::to_path_buf)
            .into_iter()
            .chain(self.search_roots.iter().cloned())
            .collect();
        let mut visited = BTreeSet::from([module.name.clone()]);
        let mut pending = vec![module];
        while let Some(module) = pending.pop() {
            for import in module.imports {
                if self.active_gen.modules.contains_key(&import.module)
                    || !visited.insert(import.module.clone())
                {
                    continue;
                }
                let relative = format!("{}.gneiss", import.module.replace('.', "/"));
                let Some(file) = roots
                    .iter()
                    .map(|root| root.join(&relative))
                    .find(|p| p.is_file())
                else {
                    continue;
                };
                let key = file.to_string_lossy().into_owned();
                if edits.contains_key(&key) || self.sources.contains_key(&key) {
                    continue;
                }
                let Ok(text) = std::fs::read_to_string(file) else {
                    continue;
                };
                if let Ok(imported) = source_header(0, &text) {
                    // A mismatched disk module must not replace a loaded or pending module.
                    if self.active_gen.modules.contains_key(&imported.name)
                        || (imported.name != import.module
                            && !visited.insert(imported.name.clone()))
                    {
                        continue;
                    }
                    pending.push(imported);
                }
                edits.insert(key, text);
            }
        }
        self.apply_edits(edits)
    }
    pub fn define_form(&mut self, module: &str, source: &str) -> PublishOutcome {
        self.last_publish_used_delta = false;
        let Some(m) = self.active_gen.modules.get(module) else {
            return PublishOutcome::Rejected {
                diagnostic: Diagnostic::new(Span::default(), format!("unknown module {module}")),
            };
        };
        let spliced = match splice::define_form(m.file_id, &m.source, source) {
            Ok(spliced) => spliced,
            Err(diagnostic) => return PublishOutcome::Rejected { diagnostic },
        };
        let key = m.path.clone().unwrap_or_else(|| module.to_owned());
        let file_id = m.file_id;
        let base_sources = self.sources.clone();
        let mut sources = self.sources.clone();
        sources.insert(key, spliced.clone());
        // An open repair candidate keeps the existing full publication path,
        // which owns the incompatible-change protocol. Terminal (committed or
        // discarded) candidates must not block the delta fast path.
        if !self
            .candidates
            .values()
            .any(|c| matches!(c.status, CandidateStatus::Open | CandidateStatus::Shelved))
        {
            if let Some(Ok(delta)) =
                self.frontend
                    .compile_scc_delta(module, source, &base_sources, &sources)
            {
                if let Some(outcome) = self.publish_delta(module, &sources, delta) {
                    self.frontend.commit_delta_cache();
                    return outcome;
                }
                self.frontend.rollback_delta_cache();
            }
        }
        let outcome = self.publish(sources);
        if let PublishOutcome::NeedsRepair { candidate, .. } = &outcome {
            self.candidates.get_mut(candidate).unwrap().edits = vec![repair::SourceEdit::Form {
                key: self.active_gen.modules[module]
                    .path
                    .clone()
                    .unwrap_or_else(|| module.to_owned()),
                file: file_id,
                source: source.to_owned(),
            }];
        }
        outcome
    }
    /// True when the most recent publication took the single-SCC delta path.
    pub fn last_publish_used_delta(&self) -> bool {
        self.last_publish_used_delta
    }
    /// The active independently verified Core program.
    pub fn core(&self) -> &CoreProgram {
        &self.core
    }
    /// Trust-boundary and purity checks for an untrusted delta. Any failure is a
    /// clean fallback to the full publication path.
    fn publish_delta(
        &mut self,
        module: &str,
        sources: &BTreeMap<String, String>,
        delta: SccDelta,
    ) -> Option<PublishOutcome> {
        if delta.defs.is_empty()
            || delta
                .defs
                .iter()
                .any(|def| !self.core.defs.iter().any(|existing| existing.id == def.id))
        {
            return None;
        }
        // Every replacement definition must belong to the edited module; a
        // cross-module or malformed `DefId` is an untrusted frontend signal that
        // forces the full publication path.
        if delta.defs.iter().any(|def| {
            def.id
                .0
                .rsplit_once('.')
                .is_none_or(|(owner, _)| owner != module)
        }) {
            return None;
        }
        verify::verify_delta(&self.core, &delta.defs).ok()?;
        let mut core = self.core.clone();
        for def in &delta.defs {
            let slot = core
                .defs
                .iter_mut()
                .find(|existing| existing.id == def.id)?;
            *slot = def.clone();
        }
        check_purity(&core).ok()?;
        let mut modules = self.active_gen.modules.clone();
        for (name, refreshed) in delta.modules {
            if let Some(previous) = modules.get(&name) {
                if previous.file_id != refreshed.file_id || previous.path != refreshed.path {
                    return None;
                }
            }
            modules.insert(name, refreshed);
        }
        let edited = modules.get(module)?;
        let path = edited.path.clone()?;
        if sources.get(&path).map(String::as_str) != Some(edited.source.as_str()) {
            return None;
        }
        let mut type_metadata = self.active_gen.type_metadata.clone();
        for (id, metadata) in delta.type_metadata {
            type_metadata.insert(id, metadata);
        }
        let count = modules
            .values()
            .map(|module| module.file_id as usize + 1)
            .max()
            .unwrap_or(0);
        let mut files = vec![
            resolve::SourceFile {
                path: PathBuf::new(),
                text: String::new(),
            };
            count
        ];
        for module in modules.values() {
            if let Some(path) = &module.path {
                if let Some(text) = sources.get(path) {
                    files[module.file_id as usize] = resolve::SourceFile {
                        path: path.clone().into(),
                        text: text.clone(),
                    };
                }
            }
        }
        let project = CompiledProject {
            core: core.clone(),
            entry: self.entry_module.clone().unwrap_or_default(),
            sources: files,
            modules: modules.clone(),
            type_metadata: type_metadata.clone(),
        };
        validate_compiled_project(&project).ok()?;
        let outcome = self
            .stage_delta_publication(sources.clone(), core, modules, type_metadata, &delta.defs)
            .ok()?;
        self.last_publish_used_delta = true;
        Some(outcome)
    }
    pub fn undefine(&mut self, module: &str, name: &str) -> PublishOutcome {
        let outcome = self.splice_update(module, |m| splice::undefine(m.file_id, &m.source, name));
        if let PublishOutcome::NeedsRepair { candidate, .. } = &outcome {
            let m = &self.active_gen.modules[module];
            self.candidates.get_mut(candidate).unwrap().edits = vec![repair::SourceEdit::Remove {
                key: m.path.clone().unwrap_or_else(|| module.to_owned()),
                file: m.file_id,
                name: name.to_owned(),
            }];
        }
        outcome
    }
    fn splice_update(
        &mut self,
        module: &str,
        edit: impl FnOnce(&LoadedModule) -> Result<String>,
    ) -> PublishOutcome {
        let Some(m) = self.active_gen.modules.get(module) else {
            return PublishOutcome::Rejected {
                diagnostic: Diagnostic::new(Span::default(), format!("unknown module {module}")),
            };
        };
        let source = match edit(m) {
            Ok(s) => s,
            Err(diagnostic) => return PublishOutcome::Rejected { diagnostic },
        };
        self.apply_edits(BTreeMap::from([(module.to_owned(), source)]))
    }
    fn publish(&mut self, sources: BTreeMap<String, String>) -> PublishOutcome {
        self.last_publish_used_delta = false;
        let (prepared, conditions, recovered_types) =
            analysis::analyze(self, &sources, &BTreeSet::new());
        if !conditions.is_empty() {
            return self.open_candidate(sources, conditions, recovered_types);
        }
        let compiled = prepared.expect("condition-free analysis has verified Core");
        match self.stage_publication(sources.clone(), compiled) {
            Ok(outcome) => outcome,
            Err(diagnostic) => self.open_candidate(
                sources,
                vec![Condition::CompileError { diagnostic }],
                recovered_types,
            ),
        }
    }
    fn stage_publication(
        &mut self,
        sources: BTreeMap<String, String>,
        compiled: CompiledProject,
    ) -> Result<PublishOutcome> {
        let CompiledProject {
            core,
            modules,
            type_metadata,
            sources: compiled_sources,
            ..
        } = compiled;
        let ids = revision_ids(&core);
        let mut table = (*self.active_gen.table).clone();
        let current: BTreeSet<_> = core.defs.iter().map(|d| d.id.clone()).collect();
        table.definitions.retain(|id, _| current.contains(id));
        let mut global_slots = self.global_slots.clone();
        for d in &core.defs {
            let gid = *global_slots.entry(d.id.clone()).or_insert_with(|| {
                let gid = GlobalId(table.names.len() as u32);
                table.names.push(d.id.clone());
                table.code.push(0);
                gid
            });
            table.definitions.insert(d.id.clone(), gid);
        }
        let snapshot = SnapshotId(self.next_snapshot);
        let mut revisions = self.revisions.clone();
        let mut store = self.vm.code_store.clone();
        let docs: BTreeMap<_, _> = modules
            .values()
            .map(|module| (module.file_id, &module.docs))
            .collect();
        let mut updated_defs = Vec::new();
        let mut unchanged_defs = Vec::new();
        for d in &core.defs {
            let id = ids[&d.id];
            if self.active_gen.revisions.get(&d.id) == Some(&id) {
                unchanged_defs.push(d.id.clone());
            } else {
                updated_defs.push(d.id.clone());
            }
            if let std::collections::btree_map::Entry::Vacant(entry) = revisions.entry(id) {
                let (entry_code, code_ids) = compile::compile_live_verified(
                    &core,
                    d,
                    id,
                    Some(d.id.clone()),
                    &table,
                    &mut store,
                )?;

                entry.insert(Revision {
                    id,
                    def_id: Some(d.id.clone()),
                    core_def: d.clone(),
                    scheme: d.scheme.clone(),
                    deps: d.deps.clone(),
                    code_ids,
                    entry_code,
                    is_function: matches!(d.body, CoreExpr::Lam { .. }),
                    snapshot,
                    span: d.span,
                    doc: docs
                        .get(&d.span.file_id)
                        .and_then(|file| file.get(d.id.0.rsplit('.').next().unwrap()))
                        .cloned(),
                });
            }
            table.code[table.definitions[&d.id].0 as usize] = revisions[&id].entry_code.0 as usize;
        }
        let functions = core
            .defs
            .iter()
            .filter(|d| matches!(d.body, CoreExpr::Lam { .. }))
            .map(|d| d.id.clone())
            .collect();
        let table = Arc::new(table);
        let mut vm = self.vm.clone();
        vm.install_live(store, table.clone(), functions);
        vm.set_live_roots(self.retained_values());
        for id in &updated_defs {
            vm.clear_global(table.definitions[id]);
        }
        initialize_definitions(&mut vm, &core, core.defs.iter().map(|d| &d.id))?;
        let (type_dependents, def_dependents) = dependency_maps(&core);
        let new_gen = GenId(self.active_gen.id.0 + 1);
        let generation = Generation {
            id: new_gen,
            table,
            modules,
            types: core.types.iter().map(|t| (t.id, t.clone())).collect(),
            type_metadata,
            revisions: ids,
            constants: vm.constants(),
            type_dependents,
            def_dependents,
            def_indices: core
                .defs
                .iter()
                .enumerate()
                .map(|(i, d)| (d.id.clone(), i))
                .collect(),
        };
        self.snapshots.insert(
            snapshot,
            SourceSnapshot {
                id: snapshot,
                files: compiled_sources
                    .into_iter()
                    .enumerate()
                    .map(|(i, f)| (i as u32, f))
                    .collect(),
            },
        );
        self.update_entry_module(&generation.modules);
        self.global_slots = global_slots;
        self.next_snapshot += 1;
        self.vm = vm;
        self.active_snapshot = Some(snapshot);
        self.revisions = revisions;
        self.active_gen = Rc::new(generation);
        self.core = core;
        self.sources = sources;
        let keys = self.test_keys();
        let affected = self.test_cache.affected_count(&keys);
        self.test_cache.note_generation(&keys, affected);
        Ok(PublishOutcome::Published {
            new_gen,
            updated_defs,
            unchanged_defs,
        })
    }
    fn stage_delta_publication(
        &mut self,
        sources: BTreeMap<String, String>,
        core: CoreProgram,
        modules: BTreeMap<String, LoadedModule>,
        type_metadata: BTreeMap<TypeId, TypeMetadata>,
        delta_defs: &[CoreDef],
    ) -> Result<PublishOutcome> {
        let delta_ids: BTreeSet<DefId> = delta_defs.iter().map(|d| d.id.clone()).collect();
        let full_ids = revision_ids(&core);
        // Revision identity is content addressed and includes dependency
        // revisions, so unchanged callers of an edited SCC also acquire new
        // ids (exactly as a full publication would). Their bytecode is reused.
        let mut ids = self.active_gen.revisions.clone();
        for d in &core.defs {
            let Some(revision) = full_ids.get(&d.id) else {
                return Err(Diagnostic::new(
                    Span::default(),
                    "definition is missing from the revision graph",
                ));
            };
            ids.insert(d.id.clone(), *revision);
        }
        let snapshot = SnapshotId(self.next_snapshot);
        let mut table = (*self.active_gen.table).clone();
        let current: BTreeSet<_> = core.defs.iter().map(|d| d.id.clone()).collect();
        table.definitions.retain(|id, _| current.contains(id));
        let mut global_slots = self.global_slots.clone();
        for d in &core.defs {
            let gid = *global_slots.entry(d.id.clone()).or_insert_with(|| {
                let gid = GlobalId(table.names.len() as u32);
                table.names.push(d.id.clone());
                table.code.push(0);
                gid
            });
            table.definitions.insert(d.id.clone(), gid);
        }
        let mut revisions = self.revisions.clone();
        let mut store = self.vm.code_store.clone();
        let docs: BTreeMap<_, _> = modules
            .values()
            .map(|module| (module.file_id, &module.docs))
            .collect();
        let mut updated_defs = Vec::new();
        let mut unchanged_defs = Vec::new();
        for d in &core.defs {
            let id = ids[&d.id];
            let previous = self.active_gen.revisions.get(&d.id).copied();
            if previous != Some(id) {
                updated_defs.push(d.id.clone());
            } else {
                unchanged_defs.push(d.id.clone());
            }
            if delta_ids.contains(&d.id) {
                if let std::collections::btree_map::Entry::Vacant(entry) = revisions.entry(id) {
                    let (entry_code, code_ids) = compile::compile_live_verified(
                        &core,
                        d,
                        id,
                        Some(d.id.clone()),
                        &table,
                        &mut store,
                    )?;
                    entry.insert(Revision {
                        id,
                        def_id: Some(d.id.clone()),
                        core_def: d.clone(),
                        scheme: d.scheme.clone(),
                        deps: d.deps.clone(),
                        code_ids,
                        entry_code,
                        is_function: matches!(d.body, CoreExpr::Lam { .. }),
                        snapshot,
                        span: d.span,
                        doc: docs
                            .get(&d.span.file_id)
                            .and_then(|file| file.get(d.id.0.rsplit('.').next().unwrap()))
                            .cloned(),
                    });
                }
            } else if previous != Some(id) {
                // The dependent's bytecode is unchanged; only its revision
                // identity advanced through the edited dependency.
                if let (Some(previous), std::collections::btree_map::Entry::Vacant(entry)) =
                    (previous, revisions.entry(id))
                {
                    if let Some(mut replayed) = self.revisions.get(&previous).cloned() {
                        replayed.id = id;
                        entry.insert(replayed);
                    }
                }
            }
            table.code[table.definitions[&d.id].0 as usize] =
                revisions[&id].entry_code.0 as usize;
        }
        let functions = core
            .defs
            .iter()
            .filter(|d| matches!(d.body, CoreExpr::Lam { .. }))
            .map(|d| d.id.clone())
            .collect();
        let table = Arc::new(table);
        let mut vm = self.vm.clone();
        vm.install_live(store, table.clone(), functions);
        vm.set_live_roots(self.retained_values());
        for id in &updated_defs {
            vm.clear_global(table.definitions[id]);
        }
        // Clearing `updated_defs` also clears dependent non-function constants
        // (e.g. `(define d (+ base 1))`), so re-initialize every cleared
        // definition — not just the edited SCC — or those constants trap with
        // `uninitialized global` the moment they are evaluated.
        initialize_definitions(&mut vm, &core, updated_defs.iter())?;
        let (type_dependents, def_dependents) = dependency_maps(&core);
        let new_gen = GenId(self.active_gen.id.0 + 1);
        let generation = Generation {
            id: new_gen,
            table,
            modules,
            types: core.types.iter().map(|t| (t.id, t.clone())).collect(),
            type_metadata,
            revisions: ids,
            constants: vm.constants(),
            type_dependents,
            def_dependents,
            def_indices: core
                .defs
                .iter()
                .enumerate()
                .map(|(i, d)| (d.id.clone(), i))
                .collect(),
        };
        let files = snapshot_files(&generation.modules, &sources);
        self.snapshots.insert(
            snapshot,
            SourceSnapshot {
                id: snapshot,
                files,
            },
        );
        self.update_entry_module(&generation.modules);
        self.global_slots = global_slots;
        self.next_snapshot += 1;
        self.vm = vm;
        self.active_snapshot = Some(snapshot);
        self.revisions = revisions;
        self.active_gen = Rc::new(generation);
        self.core = core;
        self.sources = sources;
        let keys = self.test_keys();
        let affected = self.test_cache.affected_count(&keys);
        self.test_cache.note_generation(&keys, affected);
        Ok(PublishOutcome::Published {
            new_gen,
            updated_defs,
            unchanged_defs,
        })
    }
    fn discover_tests(&self, module: Option<&str>) -> Vec<DiscoveredTest> {
        let defs = def_index(&self.core);
        let mut tests: Vec<_> = self
            .core
            .defs
            .iter()
            .filter(|def| is_test_def(def))
            .filter_map(|def| {
                let (module_name, name) = test_name_parts(&def.id)?;
                if module.is_some_and(|wanted| wanted != module_name) {
                    return None;
                }
                let key = compute_test_key_with_index(def, &defs, &self.active_gen.revisions);
                Some(DiscoveredTest {
                    module: module_name.to_owned(),
                    name: name.to_owned(),
                    def: def.clone(),
                    key,
                })
            })
            .collect();
        tests.sort_by(|a, b| (&a.module, &a.name).cmp(&(&b.module, &b.name)));
        tests
    }
    fn test_keys(&self) -> Vec<TestKey> {
        self.discover_tests(None)
            .into_iter()
            .map(|test| test.key)
            .collect()
    }
    pub fn test_count(&self) -> usize {
        self.core.defs.iter().filter(|def| is_test_def(def)).count()
    }
    /// Number of tests affected by the most recently published generation.
    pub fn affected_test_count(&self) -> usize {
        self.test_cache.last_affected()
    }
    /// Run cached pure live tests in deterministic `(module, name)` order.
    ///
    /// Cache hits never cross the VM boundary, so unrelated tests are exact
    /// 0 ms cache hits. Every executed test runs under [`SandboxHostIo`] with a
    /// cooperative fuel budget and the active server cancellation flag.
    pub fn run_tests(
        &mut self,
        module: Option<&str>,
        only_affected: bool,
        fresh: bool,
    ) -> Result<TestRunReport> {
        if let Some(module) = module {
            if !self.active_gen.modules.contains_key(module) {
                return Err(Diagnostic::new(
                    Span::default(),
                    format!("unknown module {module}"),
                ));
            }
        }
        let _ = only_affected;
        let tests = self.discover_tests(module);
        let started = std::time::Instant::now();
        let mut vm = self.vm.clone();
        vm.set_host_io(Rc::new(crate::vm::host_io::SandboxHostIo));
        let per_test_fuel = vm.fuel.unwrap_or(TEST_FUEL);
        vm.cancel = self.vm.cancel.clone();
        vm.set_live_roots(self.retained_values());
        let mut report = TestRunReport::default();
        for test in tests {
            let cached = if fresh {
                None
            } else {
                self.test_cache.lookup(test.key)
            };
            let (cached, verdict) = match cached {
                Some(verdict) => (true, verdict),
                None => {
                    // A fuel budget is per-test: an earlier spinning test must
                    // never starve the tests that follow it.
                    vm.fuel = Some(per_test_fuel);
                    let verdict = self.execute_test(&mut vm, &test.def);
                    if !matches!(
                        &verdict,
                        TestVerdict::Fail { reason, .. } if reason == "execution interrupted"
                    ) {
                        self.test_cache.insert(test.key, verdict.clone());
                    }
                    (false, verdict)
                }
            };
            if cached {
                report.cached += 1;
            } else {
                report.executed += 1;
            }
            let status = if verdict.is_pass() {
                report.passed += 1;
                TestStatus::Pass
            } else {
                report.failed += 1;
                TestStatus::Fail
            };
            report.tests.push(TestResult {
                name: test.name,
                module: test.module,
                status,
                cached,
                elapsed_us: if cached { 0 } else { verdict.elapsed_us() },
                reason: verdict.reason().map(str::to_owned),
                span: verdict.span(),
            });
        }
        report.elapsed_ms = started.elapsed().as_millis() as u64;
        Ok(report)
    }
    fn execute_test(&self, vm: &mut Vm, def: &CoreDef) -> TestVerdict {
        let started = std::time::Instant::now();
        let Some(global) = self.active_gen.table.definitions.get(&def.id).copied() else {
            return TestVerdict::Fail {
                reason: "test definition is unavailable".into(),
                span: Some(def.span),
                elapsed_us: started.elapsed().as_micros() as u64,
            };
        };
        match vm.call(Value::Global(global), Value::Unit) {
            Ok(Value::Bool(true)) => TestVerdict::Pass {
                elapsed_us: started.elapsed().as_micros() as u64,
            },
            Ok(Value::Bool(false)) => TestVerdict::Fail {
                reason: "test returned false".into(),
                span: Some(def.span),
                elapsed_us: started.elapsed().as_micros() as u64,
            },
            Ok(_) => TestVerdict::Fail {
                reason: "test did not return Bool".into(),
                span: Some(def.span),
                elapsed_us: started.elapsed().as_micros() as u64,
            },
            Err(trap) => TestVerdict::Fail {
                reason: trap.message,
                span: Some(trap.span),
                elapsed_us: started.elapsed().as_micros() as u64,
            },
        }
    }
    pub fn eval(
        &mut self,
        module: Option<&str>,
        expr_source: &str,
        bind_root: Option<&str>,
    ) -> Result<EvalOutput> {
        self.eval_checked(module, expr_source, bind_root, false)
    }
    fn eval_checked(
        &mut self,
        module: Option<&str>,
        expr_source: &str,
        bind_root: Option<&str>,
        check_only: bool,
    ) -> Result<EvalOutput> {
        let module = module
            .map(str::to_owned)
            .or_else(|| self.entry_module.clone())
            .ok_or_else(|| Diagnostic::new(Span::default(), "eval needs a module"))?;
        let scope =
            self.active_gen.modules.get(&module).ok_or_else(|| {
                Diagnostic::new(Span::default(), format!("unknown module {module}"))
            })?;
        let file_id = self.active_gen.modules.len() as u32;
        let forms = sexp_scan::read(file_id, expr_source)?;
        if forms.len() != 1 {
            return Err(Diagnostic::new(
                Span::new(file_id, 0, expr_source.len()),
                "eval requires one expression",
            ));
        }
        let span = forms[0].span;
        let eval_id = DefId(format!("$eval.{}", self.next_snapshot));
        let mut root_schemes = BTreeMap::new();
        let mut static_roots = BTreeMap::new();
        let mut globals: BTreeMap<_, _> = self
            .core
            .defs
            .iter()
            .map(|d| (d.id.clone(), d.scheme.clone()))
            .collect();
        let mut root_ids = BTreeMap::new();
        for root in self.roots.values() {
            if let Some(scheme) = &root.static_scheme {
                static_roots.insert(DefId(root.name.clone()), scheme.clone());
            }
            let id = DefId(format!("$root.{}", root.name));
            let mut vars = BTreeSet::new();
            crate::types::lower::free(&root.ty, &mut vars);
            let scheme = TypeScheme {
                vars: vars.into_iter().collect(),
                body: root.ty.clone(),
            };
            root_schemes.insert(DefId(root.name.clone()), scheme.clone());
            globals.insert(id.clone(), scheme);
            // Fresh local IDs are chosen after inference below.
            root_ids.insert(id, root.clone());
        }
        let compiled = self.frontend.compile_eval_with_static_roots(
            &EvalRequest {
                sources: &self.sources,
                module: &module,
                expr_source,
                file_id,
                module_scope: scope,
                type_decls: &self.core.types,
                globals: &globals,
                roots: &root_schemes,
            },
            &static_roots,
        )?;
        let mut inferred = compiled.core;
        let static_scheme = compiled.static_scheme;
        let static_type = compiled.static_type;
        if inferred.defs.len() != 1 {
            return Err(Diagnostic::new(
                span,
                "eval frontend must return one definition",
            ));
        }
        let mut def = inferred.defs.remove(0);
        def.id = eval_id;
        let result_ty = def.scheme.body.clone();
        root_ids.retain(|id, _| {
            def.deps
                .iter()
                .any(|dep| matches!(dep, DepRef::Def { id: target, .. } if target == id))
        });
        // Root references become lexical parameters. Returned closures capture
        // actual values, rather than temporary globals or source re-evaluation.
        let mut max_local = 0;
        walk_expr(&mut def.body, &mut |e| match e {
            CoreExpr::Local { id, .. }
            | CoreExpr::Lam { param: id, .. }
            | CoreExpr::Let { id, .. } => max_local = max_local.max(id.0 + 1),
            CoreExpr::LetRec { bindings, .. } => {
                for b in bindings {
                    max_local = max_local.max(b.id.0 + 1);
                }
            }
            CoreExpr::Case { arms, .. } => {
                for arm in arms {
                    if let CoreCaseArm::Ctor { binders, .. } = arm {
                        for (id, _) in binders {
                            max_local = max_local.max(id.0 + 1);
                        }
                    }
                }
            }
            _ => (),
        });
        let mut parameters = Vec::<(CoreType, Value)>::new();
        let mut instances = BTreeMap::new();
        walk_expr(&mut def.body, &mut |e| {
            if let CoreExpr::Global { id, ty_args, span } = e {
                if let Some(root) = root_ids.get(id) {
                    let key = (id.clone(), ty_args.clone());
                    let index = *instances.entry(key).or_insert_with(|| {
                        let scheme = &globals[id];
                        let substitutions = scheme
                            .vars
                            .iter()
                            .copied()
                            .zip(ty_args.iter().cloned())
                            .collect();
                        let ty = crate::types::lower::substitute(&scheme.body, &substitutions);
                        let index = parameters.len();
                        parameters.push((ty, root.value));
                        index
                    });
                    *e = CoreExpr::Local {
                        id: LocalId(max_local + index as u32),
                        ty_args: vec![],
                        span: *span,
                    };
                }
            }
        });
        for (index, (ty, _)) in parameters.iter().enumerate().rev() {
            def.body = CoreExpr::Lam {
                param: LocalId(max_local + index as u32),
                param_ty: ty.clone(),
                body: Box::new(def.body),
                span,
            };
            def.scheme.body = CoreType::fun(ty.clone(), def.scheme.body);
        }
        def.deps
            .retain(|dep| !matches!(dep, DepRef::Def { id, .. } if root_ids.contains_key(id)));
        verify::verify_def(&self.core, &def)?;
        if check_only {
            return Ok(EvalOutput {
                static_scheme,
                static_type,
                value: Value::Unit,
                ty: result_ty,
                stdout: String::new(),
                stderr: String::new(),
                gen: self.active_gen.id,
                revision: RevisionId(0),
            });
        }
        let revision = revision_id_for_def(&def, &self.active_gen.revisions);
        let mut vm = self.vm.clone();
        let (entry_code, code_ids) = compile::compile_live_verified(
            &self.core,
            &def,
            revision,
            None,
            &self.active_gen.table,
            &mut vm.code_store,
        )?;
        vm.stdout.clear();
        vm.stderr.clear();
        vm.set_live_roots(self.retained_values());
        let mut value = vm
            .eval_live(entry_code)
            .map_err(|e| Diagnostic::new(e.span, e.message))?;
        for (_, argument) in parameters {
            value = vm
                .call(value, argument)
                .map_err(|e| Diagnostic::new(e.span, e.message))?;
        }
        let snapshot = SnapshotId(self.next_snapshot);
        let mut files = BTreeMap::new();
        files.insert(
            file_id,
            resolve::SourceFile {
                path: "<eval>".into(),
                text: expr_source.into(),
            },
        );
        self.snapshots.insert(
            snapshot,
            SourceSnapshot {
                id: snapshot,
                files,
            },
        );
        self.revisions.insert(
            revision,
            Revision {
                id: revision,
                def_id: None,
                core_def: def.clone(),
                scheme: def.scheme.clone(),
                deps: def.deps.clone(),
                code_ids,
                entry_code,
                is_function: matches!(def.body, CoreExpr::Lam { .. }),
                snapshot,
                span,
                doc: None,
            },
        );
        if let Some(name) = bind_root {
            self.roots.insert(
                name.to_owned(),
                LiveRoot {
                    static_scheme: static_scheme.clone(),
                    static_type: static_type.clone(),
                    name: name.to_owned(),
                    value,
                    ty: result_ty.clone(),
                    created_gen: self.active_gen.id,
                    origin_revision: Some(revision),
                },
            );
        }
        let output = EvalOutput {
            static_scheme,
            static_type,
            value,
            ty: result_ty,
            stdout: vm.stdout.clone(),
            stderr: vm.stderr.clone(),
            gen: self.active_gen.id,
            revision,
        };
        vm.set_live_roots(self.retained_values());
        self.vm = vm;
        self.next_snapshot += 1;
        Ok(output)
    }
}
fn initialize_definition(
    id: &DefId,
    defs: &BTreeMap<&str, &CoreDef>,
    seen: &mut BTreeSet<DefId>,
    vm: &mut Vm,
) -> Result<()> {
    if !seen.insert(id.clone()) {
        return Ok(());
    }
    if let Some(def) = defs.get(id.0.as_str()) {
        for dep in &def.deps {
            if let DepRef::Def { id, .. } = dep {
                initialize_definition(id, defs, seen, vm)?;
            }
        }
    }
    vm.initialize_def(id)
        .map_err(|e| Diagnostic::new(e.span, e.message))?;
    Ok(())
}

/// Initialize only the requested definitions (dependency-first) under the pure
/// initializer host so deferred closures may still perform I/O when called.
fn initialize_definitions<'a>(
    vm: &mut Vm,
    core: &'a CoreProgram,
    ids: impl IntoIterator<Item = &'a DefId>,
) -> Result<()> {
    let defs: BTreeMap<&str, &CoreDef> = core
        .defs
        .iter()
        .map(|def| (def.id.0.as_str(), def))
        .collect();
    let mut seen = BTreeSet::new();
    let session_host = vm.host_io.clone();
    vm.set_host_io(Rc::new(pure_init::PureInitHostIo));
    let result = (|| {
        for id in ids {
            initialize_definition(id, &defs, &mut seen, vm)?;
        }
        Ok(())
    })();
    vm.set_host_io(session_host);
    result
}

fn dependency_maps(
    core: &CoreProgram,
) -> (
    BTreeMap<TypeId, BTreeSet<DefId>>,
    BTreeMap<DefId, BTreeSet<DefId>>,
) {
    let mut type_dependents: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
    let mut def_dependents: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
    for def in &core.defs {
        for dep in &def.deps {
            match dep {
                DepRef::Def { id, .. } => {
                    def_dependents
                        .entry(id.clone())
                        .or_default()
                        .insert(def.id.clone());
                }
                DepRef::Type { id } => {
                    type_dependents.entry(*id).or_default().insert(def.id.clone());
                }
            }
        }
    }
    (type_dependents, def_dependents)
}

fn snapshot_files(
    modules: &BTreeMap<String, LoadedModule>,
    sources: &BTreeMap<String, String>,
) -> BTreeMap<FileId, resolve::SourceFile> {
    modules
        .values()
        .filter_map(|module| {
            let path = module.path.as_ref()?;
            let text = sources.get(path)?;
            Some((
                module.file_id,
                resolve::SourceFile {
                    path: path.clone().into(),
                    text: text.clone(),
                },
            ))
        })
        .collect()
}

fn walk_expr(expr: &mut CoreExpr, visit: &mut impl FnMut(&mut CoreExpr)) {
    visit(expr);
    match expr {
        CoreExpr::Lam { body, .. } => walk_expr(body, visit),
        CoreExpr::App { func, arg, .. } => {
            walk_expr(func, visit);
            walk_expr(arg, visit);
        }
        CoreExpr::Let { rhs, body, .. } => {
            walk_expr(rhs, visit);
            walk_expr(body, visit);
        }
        CoreExpr::LetRec { bindings, body, .. } => {
            for b in bindings {
                walk_expr(&mut b.rhs, visit);
            }
            walk_expr(body, visit);
        }
        CoreExpr::If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            walk_expr(cond, visit);
            walk_expr(then_br, visit);
            walk_expr(else_br, visit);
        }
        CoreExpr::Case {
            scrutinee,
            arms,
            default,
            ..
        } => {
            walk_expr(scrutinee, visit);
            for arm in arms {
                match arm {
                    CoreCaseArm::Ctor { body, .. } | CoreCaseArm::Lit { body, .. } => {
                        walk_expr(body, visit)
                    }
                }
            }
            if let Some(body) = default {
                walk_expr(body, visit);
            }
        }
        CoreExpr::VecLit { elems, .. } => {
            for e in elems {
                walk_expr(e, visit);
            }
        }
        _ => (),
    }
}

/// Read only module/import headers; language compilation belongs to Frontend.
pub(crate) struct SourceHeader {
    pub name: String,
    pub imports: Vec<SourceImport>,
}
pub(crate) struct SourceImport {
    pub module: String,
}
pub(crate) fn source_header(file: u32, source: &str) -> Result<SourceHeader> {
    let forms = sexp_scan::read(file, source)?;
    let mut name = None;
    let mut imports = Vec::new();
    for form in forms {
        if let sexp_scan::SexpKind::List(_, parts) = &form.kind {
            match parts.first().and_then(|part| part.atom()) {
                Some("module") => {
                    name = parts.get(1).and_then(|part| part.atom()).map(str::to_owned)
                }
                Some("import") => {
                    if let Some(module) = parts.get(1).and_then(|part| part.atom()) {
                        imports.push(SourceImport {
                            module: module.to_owned(),
                        });
                    }
                }
                _ => {}
            }
        }
    }
    Ok(SourceHeader {
        name: name.ok_or_else(|| {
            Diagnostic::new(Span::new(file, 0, source.len()), "missing module header")
        })?,
        imports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publish_delta_rejects_defs_from_another_module() {
        // I5: an untrusted frontend must not be able to smuggle a cross-module
        // replacement through the single-SCC delta path. A delta whose defs do
        // not belong to the edited module forces a clean fallback (`None`).
        let sources = BTreeMap::from([
            (
                "app.gneiss".to_owned(),
                "(module app) (define f 1)".to_owned(),
            ),
            (
                "other.gneiss".to_owned(),
                "(module other) (define g 2)".to_owned(),
            ),
        ]);
        let mut session = LiveSession::from_sources(sources.clone()).unwrap();
        let g = session
            .core
            .defs
            .iter()
            .find(|def| def.id.0 == "other.g")
            .unwrap()
            .clone();
        let delta = SccDelta {
            defs: vec![g],
            modules: BTreeMap::new(),
            type_metadata: BTreeMap::new(),
        };
        assert!(
            session.publish_delta("app", &sources, delta).is_none(),
            "a delta carrying another module's definition must fall back"
        );
    }
}
