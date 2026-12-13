use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

pub struct Binary(PathBuf);

impl Drop for Binary {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Binary {
    pub fn compile_seed(filename: &str, src: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gneiss-native-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let binary = Self(dir);
        let file = binary.0.join(filename);
        fs::write(&file, src).unwrap();
        let build = Command::new(env!("CARGO_BIN_EXE_gneiss"))
            .args(["build", "--frontend", "seed", "--no-stdlib", "-o"])
            .arg(binary.0.join("program"))
            .arg(file)
            .output()
            .unwrap();
        assert!(
            build.status.success(),
            "{}\n{src}",
            String::from_utf8_lossy(&build.stderr)
        );
        binary
    }

    pub fn command(&self, workers: usize) -> Command {
        let mut command = Command::new(self.0.join("program"));
        command
            .env("GNEISS_WORKERS", workers.to_string())
            .env("GNEISS_RT_STATS", "1")
            .env_remove("GNEISS_FUEL");
        command
    }
}
