use std::{
    fs,
    path::{Path, PathBuf},
};

// Discover recursively so a new module directory cannot silently evade corpus
// checks. Sort at the boundary to keep source/test ordering deterministic.
pub fn sources(directory: &Path) -> Vec<PathBuf> {
    let mut pending = vec![directory.to_path_buf()];
    let mut paths = vec![];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(&directory).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                pending.push(path);
            } else if path
                .extension()
                .is_some_and(|extension| extension == "gneiss")
            {
                paths.push(path);
            }
        }
    }
    paths.sort();
    paths
}

/// Library sources restricted to the Stage 0 syntax subset that the frozen Rust
/// seed front end can parse and compile directly. Post-Stage-0 modules (such as
/// `stdlib/gneiss/macros.gneiss` and `stdlib/gneiss/parse.gneiss`) are excluded
/// explicitly and tested by the self-hosted macro/parser suites instead.
#[allow(dead_code)]
pub fn stage0_sources(directory: &Path) -> Vec<PathBuf> {
    sources(directory)
        .into_iter()
        .filter(|path| {
            !["stdlib/gneiss/macros.gneiss", "stdlib/gneiss/parse.gneiss"]
                .iter()
                .any(|module| path.ends_with(Path::new(module)))
        })
        .collect()
}
