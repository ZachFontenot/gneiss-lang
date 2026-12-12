//! Build the matching runtime and publish only a successfully linked image.
use std::{
    env, fs, io,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn runtime() -> io::Result<(PathBuf, Vec<String>)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let target = env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target"));
    let target = env::current_dir()?.join(target);
    // Cargo caches both the archive and rustc's platform-specific link notes.
    let mut cargo = Command::new(env!("CARGO"));
    cargo
        .current_dir(root)
        .args([
            "rustc",
            "-p",
            "gneiss-rt",
            "--crate-type=staticlib",
            "--target-dir",
        ])
        .arg(&target);
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        cargo.arg("--release");
        "release"
    };
    let build = cargo
        .args(["--color", "never", "--", "--print=native-static-libs"])
        .output()?;
    let log = String::from_utf8_lossy(&build.stderr);
    if !build.status.success() {
        return Err(io::Error::other(log.into_owned()));
    }
    let libs = log
        .lines()
        .find_map(|line| line.strip_prefix("note: native-static-libs:"))
        .ok_or_else(|| io::Error::other(format!("missing runtime link flags: {log}")))?;
    Ok((
        target.join(profile).join("libgneiss_rt.a"),
        libs.split_whitespace().map(str::to_owned).collect(),
    ))
}

pub fn link(object: &[u8], output: &Path) -> io::Result<()> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let (archive, libs) = runtime()?;
    let parent = output
        .parent()
        .ok_or_else(|| io::Error::other("invalid output path"))?;
    let temp = loop {
        let path = parent.join(format!(
            ".gneiss-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::create_dir(&path) {
            Ok(()) => break Scratch(path),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let obj = temp.0.join("program.o");
    let exe = temp.0.join("program");
    fs::write(&obj, object)?;
    let result = Command::new("cc")
        .arg(obj)
        .arg(archive)
        .args(libs)
        .arg("-o")
        .arg(&exe)
        .output()?;
    if !result.status.success() {
        return Err(io::Error::other(format!(
            "native link failed: {}",
            String::from_utf8_lossy(&result.stderr)
        )));
    }
    fs::rename(exe, output)
}
