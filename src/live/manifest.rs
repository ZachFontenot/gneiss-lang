//! Atomic, verified persistence of committed sources (not transient heap state).
use super::{GenId, LiveSession};
use crate::{
    core::ir::{DefId, Literal},
    diag::Diagnostic,
    syntax::lexer::{self, Delimiter, Sexp, SexpKind},
    vm::bytecode::RevisionId,
};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
};

const MANIFEST: &str = "manifest.gneiss-gen";
const TEMP_PREFIX: &str = "manifest.gneiss-gen.tmp.";
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("manifest I/O at {path}: {message}")]
    Io { path: PathBuf, message: String },
    #[error("corrupt manifest at {path}: {message}")]
    CorruptManifest { path: PathBuf, message: String },
    #[error("manifest restore failed: {0}")]
    RestoreFailed(Diagnostic),
}

/// Successful rename commits the generation, even when syncing its directory fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveOutcome {
    pub committed: bool,
    pub dir_sync_warning: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ManifestStore {
    pub dir: PathBuf,
}
impl ManifestStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn save(&self, session: &LiveSession) -> Result<SaveOutcome, ManifestError> {
        self.save_with_directory_sync(session, |dir| File::open(dir)?.sync_all())
    }

    fn save_with_directory_sync(
        &self,
        session: &LiveSession,
        sync_directory: impl FnOnce(&Path) -> std::io::Result<()>,
    ) -> Result<SaveOutcome, ManifestError> {
        fs::create_dir_all(&self.dir).map_err(|error| io_error(&self.dir, error))?;
        let mut text = format!(
            "(gneiss-generation (version 1) (generation \"{}\")\n  (modules",
            session.active_gen.id.0
        );
        for (key, source) in &session.sources {
            text.push_str(&format!("\n    ({} {})", quoted(key), quoted(source)));
        }
        text.push_str(")\n  (revisions");
        for (def, revision) in &session.active_gen.revisions {
            text.push_str(&format!("\n    ({} \"{}\")", quoted(&def.0), revision.0));
        }
        text.push_str("))\n");
        let temp = self.dir.join(format!(
            "{TEMP_PREFIX}{}.{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let path = self.dir.join(MANIFEST);
        let result = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)
                .map_err(|error| io_error(&temp, error))?;
            file.write_all(text.as_bytes())
                .map_err(|error| io_error(&temp, error))?;
            file.sync_all().map_err(|error| io_error(&temp, error))?;
            fs::rename(&temp, &path).map_err(|error| io_error(&path, error))?;
            // Nothing after this point may report an uncommitted publication.
            let dir_sync_warning = sync_directory(&self.dir).err().map(|error| {
                format!(
                    "manifest committed, but directory sync at {} failed: {error}",
                    self.dir.display()
                )
            });
            Ok(SaveOutcome {
                committed: true,
                dir_sync_warning,
            })
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result
    }

    /// Discard interrupted writes without interpreting any of their contents.
    pub fn cleanup_temps(&self) -> Result<(), ManifestError> {
        let entries = match fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(io_error(&self.dir, error)),
        };
        for entry in entries {
            let entry = entry.map_err(|error| io_error(&self.dir, error))?;
            if entry.file_name().to_string_lossy().starts_with(TEMP_PREFIX) {
                let path = entry.path();
                fs::remove_file(&path).map_err(|error| io_error(&path, error))?;
            }
        }
        Ok(())
    }

    pub fn load(
        &self,
        frontend: Rc<dyn super::Frontend>,
    ) -> Result<Option<LiveSession>, ManifestError> {
        self.cleanup_temps()?;
        let path = self.dir.join(MANIFEST);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                return Err(corrupt(&path, error.to_string()));
            }
            Err(error) => return Err(io_error(&path, error)),
        };
        let parsed = lexer::read(0, &text).map_err(|error| corrupt(&path, error.message))?;
        let manifest = decode(&parsed).map_err(|message| corrupt(&path, message))?;
        let mut session = LiveSession::from_sources_with_frontend(manifest.sources, frontend)
            .map_err(ManifestError::RestoreFailed)?;
        if session.active_gen.revisions != manifest.revisions {
            return Err(corrupt(
                &path,
                "verified revision identities do not match manifest",
            ));
        }
        Rc::make_mut(&mut session.active_gen).id = manifest.generation;
        Ok(Some(session))
    }
}

fn io_error(path: &Path, error: std::io::Error) -> ManifestError {
    ManifestError::Io {
        path: path.to_owned(),
        message: error.to_string(),
    }
}
fn corrupt(path: &Path, message: impl Into<String>) -> ManifestError {
    ManifestError::CorruptManifest {
        path: path.to_owned(),
        message: message.into(),
    }
}
fn quoted(value: &str) -> String {
    let mut output = String::from("\"");
    for c in value.chars() {
        match c {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\0' => output.push_str("\\0"),
            c if c.is_control() => output.push_str(&format!("\\u{{{:x}}}", c as u32)),
            c => output.push(c),
        }
    }
    output.push('"');
    output
}
struct Manifest {
    generation: GenId,
    sources: BTreeMap<String, String>,
    revisions: BTreeMap<DefId, RevisionId>,
}
fn list(form: &Sexp) -> Result<&[Sexp], &'static str> {
    match &form.kind {
        SexpKind::List(Delimiter::Paren, values) => Ok(values),
        _ => Err("expected parenthesized manifest list"),
    }
}
fn string(form: &Sexp) -> Result<&str, &'static str> {
    match &form.kind {
        SexpKind::Lit(Literal::String(value)) => Ok(value),
        _ => Err("expected manifest string"),
    }
}
fn identifier(form: &Sexp) -> Result<u64, &'static str> {
    let value = string(form)?;
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err("expected unsigned decimal identity");
    }
    value.parse().map_err(|_| "identity exceeds u64 range")
}
fn section<'a>(form: &'a Sexp, name: &str) -> Result<&'a [Sexp], &'static str> {
    let values = list(form)?;
    if values.first().and_then(Sexp::atom) != Some(name) {
        return Err("unexpected manifest section");
    }
    Ok(&values[1..])
}
fn decode(forms: &[Sexp]) -> Result<Manifest, &'static str> {
    let [form] = forms else {
        return Err("expected one manifest form");
    };
    let [tag, version, generation, modules, revisions] = list(form)? else {
        return Err("expected manifest tag and four sections");
    };
    if tag.atom() != Some("gneiss-generation") {
        return Err("unknown manifest tag");
    }
    let [version] = section(version, "version")? else {
        return Err("expected one version");
    };
    if !matches!(version.kind, SexpKind::Lit(Literal::Int(1))) {
        return Err("unsupported manifest version");
    }
    let [generation] = section(generation, "generation")? else {
        return Err("expected one generation");
    };
    let generation = GenId(identifier(generation)?);
    if generation.0 == 0 {
        return Err("committed generation must be positive");
    }
    let mut sources = BTreeMap::new();
    for module in section(modules, "modules")? {
        let [key, source] = list(module)? else {
            return Err("expected module key and source");
        };
        if sources
            .insert(string(key)?.to_owned(), string(source)?.to_owned())
            .is_some()
        {
            return Err("duplicate module key");
        }
    }
    let mut expected = BTreeMap::new();
    for revision in section(revisions, "revisions")? {
        let [def, id] = list(revision)? else {
            return Err("expected definition and revision identity");
        };
        if expected
            .insert(DefId(string(def)?.to_owned()), RevisionId(identifier(id)?))
            .is_some()
        {
            return Err("duplicate definition identity");
        }
    }
    Ok(Manifest {
        generation,
        sources,
        revisions: expected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn directory_sync_failure_keeps_renamed_generation_recoverable() {
        let dir = TempDir(std::env::temp_dir().join(format!(
            "gneiss-manifest-commit-{}-{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        )));
        let store = ManifestStore::new(&dir.0);
        let mut session = LiveSession::from_sources(BTreeMap::from([(
            "app".into(),
            "(module app) (define (f x) (+ x 1))".into(),
        )]))
        .unwrap();
        assert!(store.save(&session).unwrap().committed);
        assert!(matches!(
            session.define_form("app", "(define (f x) (+ x 2))"),
            super::super::PublishOutcome::Published { .. }
        ));
        let outcome = store
            .save_with_directory_sync(&session, |_| {
                Err(std::io::Error::other("injected directory sync failure"))
            })
            .unwrap();
        assert!(outcome.committed);
        assert!(outcome
            .dir_sync_warning
            .unwrap()
            .contains("injected directory sync failure"));
        let mut restored = store
            .load(Rc::new(super::super::SeedFrontend))
            .unwrap()
            .unwrap();
        assert_eq!(restored.active_gen.id, session.active_gen.id);
        assert_eq!(
            restored.eval(Some("app"), "(f 40)", None).unwrap().value,
            crate::vm::heap::Value::Int(42)
        );
    }
}
