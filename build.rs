//! Ship a relocatable, self-hosted Core image so the first request can run with
//! a cold or disabled user cache. Custom sysroots use the same image builder.
#![forbid(unsafe_code)]
#![allow(dead_code)]
#[path = "src/cache.rs"]
mod cache;
#[path = "src/core/mod.rs"]
mod core;
#[path = "src/diag.rs"]
mod diag;
#[path = "src/harness_image.rs"]
mod harness_image;
#[path = "src/project.rs"]
mod project;
#[path = "src/resolve.rs"]
mod resolve;
#[path = "src/sexp_scan.rs"]
mod sexp_scan;
#[path = "src/span.rs"]
mod span;
#[path = "src/syntax/mod.rs"]
mod syntax;
#[path = "src/types/mod.rs"]
mod types;
#[path = "src/vm/mod.rs"]
mod vm;

fn main() {
    use std::{env, fs, path::Path};
    for dir in ["compiler", "stdlib", "tools", "harness"] {
        println!("cargo:rerun-if-changed={dir}");
    }
    let root = project::discover_sysroot(Some(Path::new(env!("CARGO_MANIFEST_DIR")))).unwrap();
    let inputs = harness_image::inputs(&root).expect("locating harness modules");
    let out = env::var_os("OUT_DIR").unwrap();
    let out = Path::new(&out);
    // Debug, release and integration tests share the self-hosted build, whose
    // inputs are independent of the native optimization level.
    let shared = out.ancestors().nth(4).unwrap_or(out).join("gneiss-images");
    fs::create_dir_all(&shared).unwrap();
    let lock = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(shared.join("build.lock"))
        .unwrap();
    lock.lock().unwrap();
    let artifact = shared.join(format!("{}.core", inputs.key));
    if cache::load_verified(&shared, &inputs.key).is_none() {
        let text = inputs
            .compile(Some(&shared))
            .expect("compiling installed harness");
        let staging = shared.join(format!("build-{}.tmp", std::process::id()));
        fs::write(&staging, text).unwrap();
        fs::rename(staging, &artifact).unwrap();
    }
    fs::copy(artifact, out.join("harness.core")).unwrap();
    fs::write(out.join("harness.key"), inputs.key).unwrap();
}
