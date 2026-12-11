//! Best-effort, untrusted local artifacts. Cache hits always cross the Core verifier.
#![forbid(unsafe_code)]
use crate::{
    core::{ir::CoreProgram, sexp, verify},
    diag::render_diagnostic,
    resolve::{self, SourceFile},
    types::infer,
};
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub const CACHE_SCHEMA_VERSION: u64 = 1;
// Canonical core-program interchange currently uses (version 1).
pub const CORE_IR_VERSION: u64 = 1;
// Static module elaboration and applicative instance ownership semantics.
pub const MODULE_LANGUAGE_VERSION: u64 = 3;

pub fn cache_dir(disabled: bool) -> Option<PathBuf> {
    let nonempty = |name| env::var_os(name).filter(|value| !value.is_empty());
    if disabled || nonempty("GNEISS_NO_CACHE").is_some_and(|value| value != "0") {
        return None;
    }
    nonempty("GNEISS_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| nonempty("XDG_CACHE_HOME").map(|p| PathBuf::from(p).join("gneiss")))
        .or_else(|| {
            nonempty("HOME").map(|home| {
                PathBuf::from(home).join(if cfg!(target_os = "macos") {
                    "Library/Caches/gneiss"
                } else {
                    ".cache/gneiss"
                })
            })
        })
}

/// Two domain-separated FNV-1a streams, with lengths framing every field.
/// This identifies content; it does not authenticate it.
pub fn content_key(namespace: &str, sources: &[(String, String)]) -> String {
    fn feed(hash: &mut u64, bytes: &[u8]) {
        for byte in (bytes.len() as u64).to_le_bytes().iter().chain(bytes) {
            *hash = (*hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3);
        }
    }
    let mut sources = sources.iter().collect::<Vec<_>>();
    sources.sort();
    let mut hashes = [0xcbf29ce484222325; 2];
    for (domain, hash) in hashes.iter_mut().enumerate() {
        feed(hash, &[domain as u8]);
        feed(hash, &CACHE_SCHEMA_VERSION.to_le_bytes());
        feed(hash, &CORE_IR_VERSION.to_le_bytes());
        feed(hash, &MODULE_LANGUAGE_VERSION.to_le_bytes());
        feed(hash, namespace.as_bytes());
        for (path, content) in &sources {
            feed(hash, path.as_bytes());
            feed(hash, content.as_bytes());
        }
    }
    format!("{:016x}{:016x}", hashes[0], hashes[1])
}

pub fn load_verified(dir: &Path, key: &str) -> Option<CoreProgram> {
    let text = fs::read_to_string(dir.join(format!("{key}.core"))).ok()?;
    let core = sexp::parse_core(0, &text).ok()?;
    verify::verify(&core).ok()?;
    Some(core)
}

pub fn store_atomic(dir: &Path, key: &str, core: &CoreProgram) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let temp = dir.join(format!(
        ".{key}.{}-{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let write = || -> std::io::Result<()> {
        fs::create_dir_all(dir)?;
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        file.write_all(sexp::format_core(core).as_bytes())?;
        drop(file);
        fs::rename(&temp, dir.join(format!("{key}.core")))
    };
    if write().is_err() {
        let _ = fs::remove_file(temp);
    }
}

pub fn load_or_compile_seed(
    namespace: &str,
    entry: &Path,
    roots: &[PathBuf],
    dir: Option<&Path>,
) -> Result<(CoreProgram, Vec<SourceFile>), String> {
    load_or_compile(namespace, entry, roots, dir, infer::infer)
}

fn load_or_compile(
    namespace: &str,
    entry: &Path,
    roots: &[PathBuf],
    dir: Option<&Path>,
    infer: impl FnOnce(&resolve::Program) -> crate::diag::Result<CoreProgram>,
) -> Result<(CoreProgram, Vec<SourceFile>), String> {
    let mut sources = Vec::new();
    let resolved = resolve::load_with_sources(entry, roots, &mut sources)
        .map_err(|error| render_diagnostic(&error, &sources))?;
    let key = dir.map(|_| {
        let sources = resolved
            .sources
            .iter()
            .enumerate()
            .map(|(index, source)| {
                let relative = roots
                    .iter()
                    .enumerate()
                    .find_map(|(root, path)| {
                        source
                            .path
                            .strip_prefix(path)
                            .ok()
                            .map(|path| format!("root{root}/{}", path.display()))
                    })
                    .unwrap_or_else(|| source.path.to_string_lossy().into_owned());
                // FileIds depend on load order, so include that order in the identity.
                (format!("{index}/{relative}"), source.text.clone())
            })
            .collect::<Vec<_>>();
        content_key(namespace, &sources)
    });
    if let Some(core) = dir
        .zip(key.as_deref())
        .and_then(|(dir, key)| load_verified(dir, key))
    {
        return Ok((core, resolved.sources));
    }
    let render = |error| render_diagnostic(&error, &resolved.sources);
    let core = infer(&resolved).map_err(render)?;
    verify::verify(&core).map_err(render)?;
    if let Some((dir, key)) = dir.zip(key.as_deref()) {
        store_atomic(dir, key, &core);
    }
    Ok((core, resolved.sources))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ir::{CoreType, PrimType};
    struct TempDir(PathBuf);
    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = env::temp_dir().join(format!(
                "gneiss-cache-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn keys_are_order_independent_and_frame_fields() {
        let sources = vec![("a".into(), "bc".into()), ("d".into(), "ef".into())];
        let mut reversed = sources.clone();
        reversed.reverse();
        let key = content_key("tools", &sources);
        assert_eq!(key.len(), 32);
        assert_eq!(key, content_key("tools", &reversed));
        assert_ne!(key, content_key("compiler", &sources));
        assert_ne!(
            key,
            content_key(
                "tools",
                &[("ab".into(), "c".into()), ("d".into(), "ef".into())]
            )
        );
    }

    #[test]
    fn hits_skip_inference_but_verify_before_use() {
        let dir = TempDir::new();
        let entry = dir.0.join("test.gneiss");
        let cache = dir.0.join("cache");
        fs::write(&entry, "(module test) (define answer 42)").unwrap();
        let (core, _) = load_or_compile_seed("test", &entry, &[], Some(&cache)).unwrap();
        let (hit, _) = load_or_compile("test", &entry, &[], Some(&cache), |_| {
            panic!("cache hit must skip inference")
        })
        .unwrap();
        assert_eq!(core, hit);
        let artifact = fs::read_dir(&cache)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let mut hostile = core.clone();
        let answer = hostile
            .defs
            .iter_mut()
            .find(|def| def.id.0 == "test.answer")
            .unwrap();
        answer.scheme.body = CoreType::Prim(PrimType::Bool);
        let span = answer.span;
        let diagnostic = verify::verify(&hostile).unwrap_err();
        assert!(diagnostic.message.contains("Core type mismatch"));
        assert_eq!(diagnostic.span, span);
        fs::write(&artifact, sexp::format_core(&hostile)).unwrap();
        assert!(sexp::parse_core(0, &fs::read_to_string(&artifact).unwrap()).is_ok());
        let inferred = std::cell::Cell::new(false);
        let (recovered, _) = load_or_compile("test", &entry, &[], Some(&cache), |resolved| {
            inferred.set(true);
            infer::infer(resolved)
        })
        .unwrap();
        assert!(inferred.get(), "verification failure must recompile");
        assert_eq!(recovered, core);
        fs::write(&artifact, "not Core").unwrap();
        let (recovered, _) = load_or_compile_seed("test", &entry, &[], Some(&cache)).unwrap();
        assert_eq!(recovered, core);
        fs::write(&entry, "(module test) (define answer 43)").unwrap();
        let (changed, _) = load_or_compile_seed("test", &entry, &[], Some(&cache)).unwrap();
        assert_ne!(changed, core);
        assert_eq!(fs::read_dir(&cache).unwrap().count(), 2);
        let unwritable = dir.0.join("file");
        fs::write(&unwritable, "not a directory").unwrap();
        let (uncached, _) = load_or_compile_seed("test", &entry, &[], Some(&unwritable)).unwrap();
        assert_eq!(uncached, changed);
    }
}
