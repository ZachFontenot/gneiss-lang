//! Build inputs for the installed harness and its bootstrap compiler.
use crate::{
    cache,
    core::{
        ir::{CoreProgram, DefId},
        sexp, verify,
    },
    project::Sysroot,
    resolve::SourceFile,
    sexp_scan::{self, SexpKind},
    vm::{
        compile,
        host_io::{HostError, HostIo, LiveHostIo, SandboxHostIo},
        vm::Vm,
    },
};
use std::{
    cell::RefCell,
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    rc::Rc,
};

pub struct Inputs {
    pub sources: Vec<SourceFile>,
    pub key: String,
    files: Vec<(String, String)>,
}

/// Follow imports in the file loader's first-visit order. The paths recorded in
/// the image are module-relative so installing a sysroot does not change FileIds.
pub fn inputs(sysroot: &Sysroot) -> Result<Inputs, String> {
    let roots = [
        sysroot
            .harness
            .clone()
            .ok_or("sysroot package harness is unavailable")?,
        sysroot
            .compiler
            .clone()
            .ok_or("sysroot package compiler is unavailable")?,
        sysroot
            .tools
            .clone()
            .ok_or("sysroot package tools is unavailable")?,
        sysroot.stdlib.clone(),
    ];
    let mut seen = BTreeSet::new();
    let mut sources = Vec::new();
    let builder = roots[0].join("build-image.gneiss");
    let builder_source =
        fs::read_to_string(&builder).map_err(|e| format!("{}: {e}", builder.display()))?;
    let builder_imports = imports(&builder_source)?;
    let mut content = vec![("build-image.gneiss".into(), builder_source)];
    for (is_harness, mut pending) in [
        (true, vec!["gneiss.harness.main".into()]),
        (false, builder_imports),
    ] {
        while let Some(name) = pending.pop() {
            if !seen.insert(name.clone()) {
                continue;
            }
            if name.starts_with('/')
                || name.contains('\\')
                || !name.split('.').all(crate::syntax::lexer::lower)
            {
                return Err(format!("invalid module path: {name}"));
            }
            let relative = format!("{}.gneiss", name.replace('.', "/"));
            let path = roots
                .iter()
                .map(|root| root.join(&relative))
                .find(|p| p.is_file())
                .ok_or_else(|| format!("module file not found: {relative}"))?;
            let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            pending.extend(imports(&text)?);
            if is_harness {
                sources.push(SourceFile {
                    path: relative.clone().into(),
                    text: text.clone(),
                });
            }
            content.push((relative, text));
        }
    }
    Ok(Inputs {
        key: cache::content_key("stage7-harness", &content),
        sources,
        files: content,
    })
}

// Reverse lexical order for the depth-first loader's stack.
fn imports(source: &str) -> Result<Vec<String>, String> {
    let forms = sexp_scan::read(0, source).map_err(|e| e.to_string())?;
    Ok(forms
        .iter()
        .rev()
        .filter_map(|form| {
            let SexpKind::List(_, items) = &form.kind else {
                return None;
            };
            if items.first()?.atom()? != "import" {
                return None;
            }
            items.get(1)?.atom().map(str::to_owned)
        })
        .collect())
}

#[derive(Default)]
struct ImageOutput(RefCell<CoreProgram>);

impl HostIo for ImageOutput {
    fn capture_in_vm_buffer(&self) -> bool {
        false
    }
    fn read_file(&self, path: &str) -> Result<String, HostError> {
        LiveHostIo.read_file(path)
    }
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>, HostError> {
        LiveHostIo.read_bytes(path)
    }
    fn write_bytes(&self, path: &str, data: &[u8]) -> Result<(), HostError> {
        SandboxHostIo.write_bytes(path, data)
    }
    fn is_file(&self, path: &str) -> Result<bool, HostError> {
        LiveHostIo.is_file(path)
    }
    fn write_file(&self, path: &str, text: &str) -> Result<(), HostError> {
        SandboxHostIo.write_file(path, text)
    }
    fn read_line(&self) -> Result<Option<String>, String> {
        SandboxHostIo.read_line()
    }
    fn write_stderr(&self, text: &str) -> Result<(), String> {
        Err(text.to_owned())
    }
    fn write_stdout(&self, text: &str) -> Result<(), String> {
        let part = sexp::parse_core(0, text).map_err(|e| e.to_string())?;
        let mut image = self.0.borrow_mut();
        image.types.extend(part.types);
        image.defs.extend(part.defs);
        Ok(())
    }
}

impl Inputs {
    pub fn compile(&self, cache_dir: Option<&Path>) -> Result<String, String> {
        // Compile exactly the bytes named by the cache key, including when a
        // source is edited while another profile is waiting for the build lock.
        let snapshot = SourceTree::new(&self.files)?;
        let (compiler, _) = cache::load_or_compile_seed(
            "stage7-image-builder",
            &snapshot.0.join("build-image.gneiss"),
            std::slice::from_ref(&snapshot.0),
            cache_dir,
        )?;
        let mut driver = Vm::new(compile::compile(&compiler).map_err(|e| e.to_string())?);
        let output = Rc::new(ImageOutput::default());
        driver.set_host_io(output.clone());
        let args = [
            snapshot
                .0
                .join("gneiss/harness/main.gneiss")
                .display()
                .to_string(),
            snapshot.0.display().to_string(),
        ];
        if driver
            .run(&DefId("build-image.main".into()), &args)
            .map_err(|e| e.to_string())?
            != 0
        {
            return Err(driver.stderr);
        }
        drop(driver);
        let core = output.0.take();
        verify::verify(&core).map_err(|e| e.to_string())?;
        Ok(sexp::format_core(&core))
    }
}

struct SourceTree(PathBuf);
impl SourceTree {
    fn new(files: &[(String, String)]) -> Result<Self, String> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tree = loop {
            let path = std::env::temp_dir().join(format!(
                "gneiss-harness-build-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => break Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.to_string()),
            }
        };
        for (name, source) in files {
            let path = tree.0.join(name);
            fs::create_dir_all(path.parent().unwrap())
                .and_then(|_| fs::write(path, source))
                .map_err(|e| e.to_string())?;
        }
        Ok(tree)
    }
}
impl Drop for SourceTree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
