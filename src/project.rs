//! Launcher project policy; the language resolvers remain environment independent.
use crate::{
    core::ir::Literal,
    diag::{self, Diagnostic},
    resolve::SourceFile,
    span::{FileId, Span},
    syntax::lexer::{self, Delimiter, Sexp, SexpKind},
};
use std::{
    collections::BTreeSet,
    env, fs,
    path::{Path, PathBuf},
};

const MANIFEST: &str = "gneiss-project.sexp";
#[derive(Clone, Debug)]
pub struct Sysroot {
    pub stdlib: PathBuf,
    pub tools: Option<PathBuf>,
    pub compiler: Option<PathBuf>,
    pub harness: Option<PathBuf>,
}
fn full_sysroot(dir: &Path) -> Result<Sysroot, String> {
    let stdlib = dir.join("stdlib");
    if !stdlib.join("gneiss").is_dir() {
        return Err(format!(
            "sysroot {} is missing stdlib/gneiss",
            dir.display()
        ));
    }
    Ok(Sysroot {
        stdlib,
        tools: dir
            .join("tools")
            .join("gneiss")
            .is_dir()
            .then(|| dir.join("tools")),
        compiler: dir
            .join("compiler")
            .join("gneiss/compiler")
            .is_dir()
            .then(|| dir.join("compiler")),
        harness: dir
            .join("harness/gneiss/harness")
            .is_dir()
            .then(|| dir.join("harness")),
    })
}
fn default_sysroot() -> Option<Sysroot> {
    env::current_exe()
        .ok()
        .and_then(|exe| {
            exe.parent()
                .and_then(|dir| full_sysroot(&dir.join("../share/gneiss")).ok())
        })
        .or_else(|| full_sysroot(Path::new(env!("CARGO_MANIFEST_DIR"))).ok())
}
pub fn discover_sysroot(explicit: Option<&Path>) -> Result<Sysroot, String> {
    if let Some(dir) = explicit {
        return full_sysroot(dir);
    }
    if let Some(dir) = env::var_os("GNEISS_HOME") {
        return full_sysroot(Path::new(&dir));
    }
    let fallback = default_sysroot();
    if let Some(dir) = env::var_os("GNEISS_LIB") {
        let stdlib = PathBuf::from(dir);
        if !stdlib.join("gneiss").is_dir() {
            return Err(format!("GNEISS_LIB {} is missing gneiss", stdlib.display()));
        }
        return Ok(Sysroot {
            stdlib,
            tools: fallback.as_ref().and_then(|s| s.tools.clone()),
            compiler: fallback.as_ref().and_then(|s| s.compiler.clone()),
            harness: fallback.and_then(|s| s.harness),
        });
    }
    fallback.ok_or_else(|| "cannot discover Gneiss sysroot; use --sysroot or GNEISS_HOME".into())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysrootPkg {
    Tools,
    Compiler,
    Harness,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectDep {
    Path(PathBuf),
    Sysroot(SysrootPkg),
}
#[derive(Clone, Debug)]
pub struct ProjectManifest {
    pub name: String,
    pub roots: Vec<PathBuf>,
    pub entry: Option<PathBuf>,
    pub deps: Vec<(String, ProjectDep)>,
}
pub fn find_manifest(start: &Path) -> Option<PathBuf> {
    let absolute = if start.is_absolute() {
        start.to_path_buf()
    } else {
        env::current_dir().ok()?.join(start)
    };
    let start = if absolute.is_file() {
        absolute.parent()?
    } else {
        &absolute
    };
    start
        .ancestors()
        .map(|dir| dir.join(MANIFEST))
        .find(|p| p.is_file())
}

fn error(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(span, message).with_title("PROJECT MANIFEST ERROR")
}
fn list(node: &Sexp, delimiter: Delimiter) -> diag::Result<&[Sexp]> {
    match &node.kind {
        SexpKind::List(d, items) if *d == delimiter => Ok(items),
        _ => Err(error(
            node.span,
            if delimiter == Delimiter::Paren {
                "expected parenthesized form"
            } else {
                "expected bracketed vector"
            },
        )),
    }
}
fn string(node: &Sexp) -> diag::Result<&str> {
    match &node.kind {
        SexpKind::Lit(Literal::String(s)) if !s.is_empty() => Ok(s),
        _ => Err(error(node.span, "expected non-empty string")),
    }
}
fn relative_path(node: &Sexp, dir: &Path) -> diag::Result<PathBuf> {
    let value = string(node)?;
    if Path::new(value).is_absolute() || value.contains('\0') {
        return Err(error(node.span, "expected relative path without NUL"));
    }
    Ok(dir.join(value))
}
pub fn parse_manifest(file_id: FileId, dir: &Path, source: &str) -> diag::Result<ProjectManifest> {
    let forms = lexer::read(file_id, source).map_err(|e| e.with_title("PROJECT MANIFEST ERROR"))?;
    if forms.len() != 1 {
        return Err(error(
            forms
                .get(1)
                .map_or(Span::new(file_id, 0, source.len()), |f| f.span),
            "expected a single (project ...) form",
        ));
    }
    let project = list(&forms[0], Delimiter::Paren)?;
    if project.first().and_then(Sexp::atom) != Some("project") {
        return Err(error(forms[0].span, "expected (project ...) form"));
    }
    let mut name = None;
    let mut roots = None;
    let mut entry = None;
    let mut deps = Vec::new();
    let mut clauses = BTreeSet::new();
    for clause in &project[1..] {
        let parts = list(clause, Delimiter::Paren)?;
        let key = parts
            .first()
            .and_then(Sexp::atom)
            .ok_or_else(|| error(clause.span, "expected project clause"))?;
        if !["name", "roots", "entry", "deps"].contains(&key) {
            return Err(error(
                parts[0].span,
                format!("unknown project clause {key:?}"),
            ));
        }
        if !clauses.insert(key) {
            return Err(error(
                parts[0].span,
                format!("duplicate project clause {key:?}"),
            ));
        }
        if key != "deps" && parts.len() != 2 {
            return Err(error(
                clause.span,
                format!("{key} requires exactly one value"),
            ));
        }
        match key {
            "name" => name = Some(string(&parts[1])?.to_owned()),
            "roots" => {
                roots = Some(
                    list(&parts[1], Delimiter::Bracket)?
                        .iter()
                        .map(|p| relative_path(p, dir))
                        .collect::<diag::Result<Vec<_>>>()?,
                )
            }
            "entry" => entry = Some(relative_path(&parts[1], dir)?),
            "deps" => {
                let mut names = BTreeSet::new();
                for dep in &parts[1..] {
                    let fields = list(dep, Delimiter::Bracket)?;
                    if fields.len() != 2 {
                        return Err(error(dep.span, "dependency requires a name and a spec"));
                    }
                    let dep_name = string(&fields[0])?;
                    if !names.insert(dep_name) {
                        return Err(error(
                            fields[0].span,
                            format!("duplicate dependency name {dep_name:?}"),
                        ));
                    }
                    let spec = list(&fields[1], Delimiter::Paren)?;
                    if spec.len() != 2 {
                        return Err(error(
                            fields[1].span,
                            "dependency spec requires exactly two fields",
                        ));
                    }
                    let value = match spec[0].atom() {
                        Some("path") => ProjectDep::Path(relative_path(&spec[1], dir)?),
                        Some("sysroot") => ProjectDep::Sysroot(match string(&spec[1])? {
                            "tools" => SysrootPkg::Tools,
                            "compiler" => SysrootPkg::Compiler,
                            "harness" => SysrootPkg::Harness,
                            other => return Err(error(spec[1].span, format!("unknown sysroot package {other:?}; expected \"tools\", \"compiler\" or \"harness\""))),
                        }),
                        _ => return Err(error(spec[0].span, "expected path or sysroot dependency spec")),
                    };
                    deps.push((dep_name.into(), value));
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(ProjectManifest {
        name: name.ok_or_else(|| error(forms[0].span, "missing required name clause"))?,
        roots: roots
            .unwrap_or_else(|| vec![dir.join(if dir.join("src").is_dir() { "src" } else { "." })]),
        entry,
        deps,
    })
}
#[derive(Clone, Debug)]
pub struct ResolvedProject {
    pub manifest_dir: Option<PathBuf>,
    pub entry: Option<PathBuf>,
    pub roots: Vec<PathBuf>,
}
fn load_manifest(dir: &Path) -> Result<ProjectManifest, String> {
    let path = dir.join(MANIFEST);
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_manifest(0, dir, &text)
        .map_err(|e| diag::render_diagnostic(&e, &[SourceFile { path, text }]))
}
struct Roots {
    paths: Vec<PathBuf>,
    seen: BTreeSet<PathBuf>,
    visited: BTreeSet<PathBuf>,
    stack: Vec<PathBuf>,
    packages: Vec<SysrootPkg>,
}
impl Roots {
    fn add(&mut self, path: PathBuf) {
        let identity = path.canonicalize().unwrap_or_else(|_| path.clone());
        if self.seen.insert(identity) {
            self.paths.push(path);
        }
    }
    fn visit(&mut self, dir: &Path) -> Result<(), String> {
        if !dir.is_dir() {
            return Err(format!(
                "path dependency directory does not exist: {}",
                dir.display()
            ));
        }
        let canonical = dir
            .canonicalize()
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        if let Some(index) = self.stack.iter().position(|p| p == &canonical) {
            let cycle = self.stack[index..]
                .iter()
                .chain(std::iter::once(&canonical))
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(" -> ");
            return Err(format!("cyclic path dependencies: {cycle}"));
        }
        if !self.visited.insert(canonical.clone()) {
            return Ok(());
        }
        self.stack.push(canonical);
        if dir.join(MANIFEST).is_file() {
            let manifest = load_manifest(dir)?;
            for root in manifest.roots {
                self.add(root);
            }
            self.deps(manifest.deps)?;
        } else {
            self.add(dir.to_path_buf());
        }
        self.stack.pop();
        Ok(())
    }
    fn deps(&mut self, deps: Vec<(String, ProjectDep)>) -> Result<(), String> {
        for (_, dep) in deps {
            match dep {
                ProjectDep::Path(path) => self.visit(&path)?,
                ProjectDep::Sysroot(pkg) => self.packages.push(pkg),
            }
        }
        Ok(())
    }
}
pub fn resolve_roots(
    target: Option<&Path>,
    cwd: &Path,
    cli_roots: &[PathBuf],
    sysroot: Option<&Sysroot>,
    include_stdlib: bool,
) -> Result<ResolvedProject, String> {
    let target = target.map(|p| {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            cwd.join(p)
        }
    });
    let manifest_dir = find_manifest(target.as_deref().and_then(Path::parent).unwrap_or(cwd))
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let mut roots = Roots {
        paths: Vec::new(),
        seen: BTreeSet::new(),
        visited: BTreeSet::new(),
        stack: Vec::new(),
        packages: Vec::new(),
    };
    for path in cli_roots {
        roots.add(if path.is_absolute() {
            path.clone()
        } else {
            cwd.join(path)
        });
    }
    let mut entry = target;
    if let Some(dir) = &manifest_dir {
        let manifest = load_manifest(dir)?;
        if entry.is_none() {
            entry = manifest.entry;
        }
        for root in manifest.roots {
            roots.add(root);
        }
        let canonical = dir
            .canonicalize()
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        roots.stack.push(canonical.clone());
        roots.visited.insert(canonical);
        roots.deps(manifest.deps)?;
        roots.stack.pop();
    }
    for pkg in std::mem::take(&mut roots.packages) {
        let sysroot = sysroot.ok_or("sysroot package requested but no sysroot is available")?;
        if pkg == SysrootPkg::Harness {
            roots.add(
                sysroot
                    .harness
                    .clone()
                    .ok_or("sysroot package \"harness\" is unavailable")?,
            );
        }
        if matches!(pkg, SysrootPkg::Compiler | SysrootPkg::Harness) {
            roots.add(
                sysroot
                    .compiler
                    .clone()
                    .ok_or("sysroot package \"compiler\" is unavailable")?,
            );
        }
        roots.add(
            sysroot
                .tools
                .clone()
                .ok_or("sysroot package \"tools\" is unavailable")?,
        );
    }
    if include_stdlib {
        if let Some(sysroot) = sysroot {
            roots.add(sysroot.stdlib.clone());
        }
    }
    Ok(ResolvedProject {
        manifest_dir,
        entry,
        roots: roots.paths,
    })
}
