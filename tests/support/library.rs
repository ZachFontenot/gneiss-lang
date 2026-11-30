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
