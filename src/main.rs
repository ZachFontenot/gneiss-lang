mod repl;
mod sexp_scan;
use gneiss::{
    cache,
    core::{ir::DefId, sexp, verify},
    diag,
    diag::{render_diagnostic, Diagnostic},
    live::{
        frontend::{validate_compiled_project, Frontend, SeedFrontend, SelfHostedFrontend},
        LiveServer, LiveSession, ManifestStore,
    },
    project, resolve,
    resolve::SourceFile,
    span,
    span::Span,
    types::infer,
    vm::{
        compile,
        host_io::StdHostIo,
        vm::{Vm, WorkerConfig},
    },
};
use sexp_scan::{self as scanner, Delimiter, SexpKind};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    rc::Rc,
};
fn parse_workers(
    args: &mut impl Iterator<Item = String>,
    workers: &mut Option<WorkerConfig>,
) -> Result<(), String> {
    if workers.is_some() {
        return Err("duplicate --workers option".into());
    }
    let value = args
        .next()
        .filter(|s| !s.starts_with("--"))
        .ok_or("missing value for --workers")?;
    *workers = Some(if value == "auto" {
        WorkerConfig::Auto
    } else {
        WorkerConfig::Count(
            value
                .parse::<u32>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or("--workers requires a positive integer or auto")? as usize,
        )
    });
    Ok(())
}
fn execute() -> Result<i64, String> {
    let mut args = env::args().skip(1);
    let command = args.next().ok_or(
        "usage: source commands accept --sysroot <dir> and --no-stdlib; gneiss fmt [--sysroot <dir>] [<file> | --check <file>... | --write <file>...]; gneiss check [--root <dir> | -I <dir>]... <file> | gneiss run [--root <dir> | -I <dir>]... <file> [-- args...] | gneiss build [--target native|js] [-o <output>] [--root <dir> | -I <dir>]... [--no-cache] [--frontend seed|self-hosted] <file> | gneiss emit-core [--root <dir> | -I <dir>]... <file> | gneiss verify-core <core-file> | gneiss run-core [--entry <def-id>] <core-file> [--entry <def-id>] [-- args...] | gneiss repl [--connect <loopback-addr:port> | startup options] [<entry.gneiss>] | gneiss serve (--stdio | --listen <addr>) [--root <dir> | -I <dir>]... [--manifest <dir>] [<entry.gneiss>]",
    )?;
    if command == "fmt" {
        return execute_fmt(args);
    }
    if command == "serve" {
        return execute_live(args, false);
    }
    if command == "repl" {
        let args: Vec<_> = args.collect();
        if args.iter().any(|arg| arg == "--connect") {
            if args.len() != 2 || args[0] != "--connect" {
                return Err("--connect rejects all startup flags and entry files; use repl --connect <loopback-addr:port>".into());
            }
            return repl::run(
                Box::new(repl::TcpTransport::connect(&args[1])?),
                false,
                None,
            );
        }
        return execute_live(args.into_iter(), true);
    }
    if command == "verify-core" || command == "run-core" {
        return execute_core(&command, args);
    }
    if !matches!(command.as_str(), "check" | "run" | "emit-core" | "build") {
        return Err(format!(
            "unknown command {command:?}; expected check, run, emit-core, verify-core, run-core, serve, repl, or fmt (--sysroot <dir>)"
        ));
    }
    let mut roots = Vec::new();
    let mut sysroot_path = None;
    let mut include_stdlib = true;
    let mut frontend_choice = None;
    let mut no_cache = false;
    let mut file = None;
    let mut program_args = Vec::new();
    let mut target = None;
    let mut output = None;
    let mut workers = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--target" | "-o" if command == "build" => {
                let slot = if arg == "-o" {
                    &mut output
                } else {
                    &mut target
                };
                if slot.is_some() {
                    return Err(format!("duplicate {arg} option"));
                }
                *slot = Some(
                    args.next()
                        .filter(|v| !v.starts_with('-') && !v.is_empty())
                        .ok_or_else(|| format!("missing value for {arg}"))?,
                );
            }
            "--workers" if command == "run" => parse_workers(&mut args, &mut workers)?,
            "--root" | "-I" | "--sysroot" => {
                let value = args
                    .next()
                    .filter(|p| !p.starts_with('-'))
                    .ok_or_else(|| format!("missing path argument for {arg}"))?;
                if arg == "--sysroot" {
                    if sysroot_path.replace(PathBuf::from(value)).is_some() {
                        return Err("duplicate --sysroot option".into());
                    }
                } else {
                    roots.push(PathBuf::from(value));
                }
            }
            "--frontend" => parse_frontend_option(&mut args, &mut frontend_choice)?,
            "--no-stdlib" => include_stdlib = false,
            "--no-cache" => no_cache = true,
            "--" if command == "run" => {
                program_args.extend(args);
                break;
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag {flag:?}")),
            _ if file.is_none() => file = Some(PathBuf::from(arg)),
            _ => return Err("program arguments must follow -- with the run command".into()),
        }
    }
    match target.as_deref() {
        None | Some("native" | "js") => (),
        Some(value) => return Err(format!("unknown target {value:?}; expected native or js")),
    }
    let sysroot = project::discover_sysroot(sysroot_path.as_deref())?;
    let frontend = select_frontend(frontend_choice, &sysroot)?;
    let cwd = env::current_dir().map_err(|error| error.to_string())?;
    let project = project::resolve_roots(
        file.as_deref(),
        &cwd,
        &roots,
        Some(&sysroot),
        include_stdlib,
    )?;
    let file = file.or(project.entry).ok_or("missing entry file")?;
    let roots = project.roots;
    let (core, entry, sources) = if frontend {
        let (sources, entry) = collect_sources(&file, &roots)?;
        let source_files = source_files(&sources);
        let frontend =
            SelfHostedFrontend::new(&sysroot, no_cache).map_err(|error| error.to_string())?;
        let compiled = frontend
            .compile_entry(&sources, &entry)
            .map_err(|error| render_diagnostic(&error, &source_files))?;
        validate_compiled_project(&compiled)
            .map_err(|error| render_diagnostic(&error, &compiled.sources))?;
        (compiled.core, compiled.entry, compiled.sources)
    } else {
        let mut sources = Vec::new();
        let resolved = resolve::load_with_sources(&file, &roots, &mut sources)
            .map_err(|error| render_diagnostic(&error, &sources))?;
        let core = infer::infer(&resolved)
            .map_err(|error| render_diagnostic(&error, &resolved.sources))?;
        (core, resolved.entry, resolved.sources)
    };
    let render = |error: Diagnostic| render_diagnostic(&error, &sources);
    verify::verify(&core).map_err(render)?;
    if command == "build" {
        use gneiss::backend::{cranelift, js, link, lower, perceus};
        let javascript = target.as_deref() == Some("js");
        let output = match output {
            Some(path) => PathBuf::from(path),
            None => {
                let mut stem = file.file_stem().ok_or("missing entry file")?.to_owned();
                if javascript {
                    stem.push(".mjs");
                }
                PathBuf::from(stem)
            }
        };
        let lir = lower::lower_program(&core).map_err(render)?;
        let main = DefId(format!("{entry}.main"));
        if javascript {
            let module = js::emit(&lir, &main, &sources).map_err(render)?;
            write_module(&output, &module).map_err(|e| format!("{}: {e}", output.display()))?;
            return Ok(0);
        }
        let program = perceus::perceus_pass(&lir).map_err(render)?;
        let object = cranelift::emit(&program, &main, &sources).map_err(|e| e.to_string())?;
        link::link(&object, &output).map_err(|e| format!("{}: {e}", output.display()))?;
        return Ok(0);
    }
    if command == "emit-core" {
        print!("{}", sexp::format_core(&core));
        return Ok(0);
    }
    // Compilation independently verifies every Core definition before producing bytecode.
    let program = compile::compile(&core).map_err(render)?;
    if command == "check" {
        return Ok(0);
    }
    let mut vm = Vm::new(program);
    vm.set_worker_config(workers.unwrap_or(WorkerConfig::Auto));
    vm.set_host_io(Rc::new(StdHostIo::streaming()));
    vm.run(&DefId(format!("{entry}.main")), &program_args)
        .map_err(|trap| render(Diagnostic::new(trap.span, trap.message).with_title("RUNTIME TRAP")))
}
fn write_module(output: &Path, module: &str) -> io::Result<()> {
    struct Pending<'a>(Option<&'a Path>);
    impl Drop for Pending<'_> {
        fn drop(&mut self) {
            if let Some(path) = &self.0 {
                let _ = fs::remove_file(path);
            }
        }
    }
    let mut nonce = 0;
    loop {
        let path = output.with_file_name(format!(".gneiss-{}-{nonce}.tmp", std::process::id()));
        nonce += 1;
        if path == output {
            continue;
        }
        let mut file = match fs::File::create_new(&path) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            result => result?,
        };
        let mut pending = Pending(Some(&path));
        file.write_all(module.as_bytes())?;
        drop(file);
        fs::rename(&path, output)?;
        pending.0 = None;
        return Ok(());
    }
}

fn execute_live(mut args: impl Iterator<Item = String>, terminal: bool) -> Result<i64, String> {
    let mut workers = None;
    let mut stdio = false;
    let mut listen = None;
    let mut roots = Vec::new();
    let mut sysroot_path = None;
    let mut include_stdlib = true;
    let mut frontend_choice = None;
    let mut no_cache = false;
    let mut manifest = None;
    let mut entry = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--workers" => parse_workers(&mut args, &mut workers)?,
            "--stdio" => {
                if stdio {
                    return Err("duplicate --stdio option".into());
                }
                stdio = true;
            }
            "--frontend" => parse_frontend_option(&mut args, &mut frontend_choice)?,
            "--no-stdlib" => include_stdlib = false,
            "--no-cache" => no_cache = true,
            "--listen" | "--root" | "-I" | "--manifest" | "--sysroot" => {
                let value = args
                    .next()
                    .filter(|value| !value.starts_with('-'))
                    .ok_or_else(|| format!("missing argument for {arg}"))?;
                match arg.as_str() {
                    "--listen" => {
                        if listen.replace(value).is_some() {
                            return Err("duplicate --listen option".into());
                        }
                    }
                    "--sysroot" => {
                        if sysroot_path.replace(PathBuf::from(value)).is_some() {
                            return Err("duplicate --sysroot option".into());
                        }
                    }
                    "--manifest" => {
                        if manifest.replace(ManifestStore::new(value)).is_some() {
                            return Err("duplicate --manifest option".into());
                        }
                    }
                    _ => roots.push(PathBuf::from(value)),
                }
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag {flag:?}")),
            _ => {
                if entry.replace(arg).is_some() {
                    return Err("serve accepts at most one entry file".into());
                }
            }
        }
    }
    if terminal && (stdio || listen.is_some()) {
        return Err("repl does not accept --stdio or --listen".into());
    }
    if !terminal && stdio == listen.is_some() {
        return Err("serve requires exactly one of --stdio or --listen <addr>".into());
    }
    let sysroot = project::discover_sysroot(sysroot_path.as_deref())?;
    let frontend = select_frontend(frontend_choice, &sysroot)?;
    let cwd = env::current_dir().map_err(|error| error.to_string())?;
    let project = project::resolve_roots(
        entry.as_deref().map(Path::new),
        &cwd,
        &roots,
        Some(&sysroot),
        include_stdlib,
    )?;
    let roots = project.roots;
    let entry = entry.or_else(|| {
        project
            .entry
            .map(|path| path.to_string_lossy().into_owned())
    });
    let initial_module = if terminal {
        entry
            .as_ref()
            .and_then(|path| fs::read_to_string(path).ok())
            .and_then(|source| source_headers(&source).ok())
            .map(|(name, _)| name)
    } else {
        None
    };
    let frontend: Rc<dyn Frontend> = if frontend {
        Rc::new(SelfHostedFrontend::new(&sysroot, no_cache).map_err(|error| error.to_string())?)
    } else {
        Rc::new(SeedFrontend)
    };
    let restored = manifest
        .as_ref()
        .map(|store| store.load(frontend.clone()))
        .transpose()
        .map_err(|error| error.to_string())?
        .flatten();
    let mut session = match restored {
        Some(session) => session,
        None => {
            let default_sources = || BTreeMap::from([("user".into(), "(module user)\n".into())]);
            let session = match entry {
                Some(entry) => {
                    // Unreadable entry files are CLI errors; readable but broken
                    // programs belong in the live repair workflow.
                    let entry_text =
                        fs::read_to_string(&entry).map_err(|error| format!("{entry}: {error}"))?;
                    let sources = match collect_sources(Path::new(&entry), &roots) {
                        Ok((sources, _)) => sources,
                        Err(_) => BTreeMap::from([(entry, entry_text)]),
                    };
                    match LiveSession::from_sources_with_frontend(sources.clone(), frontend.clone())
                    {
                        Ok(session) => session,
                        Err(_) => {
                            let mut session = LiveSession::from_sources_with_frontend(
                                default_sources(),
                                frontend.clone(),
                            )
                            .map_err(|error| error.to_string())?;
                            session.set_search_roots(roots.clone());
                            session.load_project(sources);
                            session
                        }
                    }
                }
                None => {
                    LiveSession::from_sources_with_frontend(default_sources(), frontend.clone())
                        .map_err(|error| error.to_string())?
                }
            };
            if let Some(manifest) = &manifest {
                manifest.save(&session).map_err(|error| error.to_string())?;
            }
            session
        }
    };
    session
        .vm
        .set_worker_config(workers.unwrap_or(WorkerConfig::Single));
    if let Some(value) = env::var_os("GNEISS_EVAL_FUEL") {
        let text = value.to_str().ok_or_else(|| {
            "GNEISS_EVAL_FUEL requires an unsigned integer or \"unlimited\"".to_string()
        })?;
        session.vm.fuel =
            if text.eq_ignore_ascii_case("unlimited") || text.eq_ignore_ascii_case("none") {
                None
            } else {
                Some(text.parse().map_err(|_| {
                    "GNEISS_EVAL_FUEL requires an unsigned integer or \"unlimited\"".to_string()
                })?)
            };
    }
    session.set_search_roots(roots);
    session.set_sysroot(sysroot);
    session.set_cache_disabled(no_cache);
    let mut server = match manifest {
        Some(manifest) => LiveServer::with_manifest(session, manifest),
        None => LiveServer::new(session),
    };
    if terminal {
        return repl::run(Box::new(repl::LocalTransport(server)), true, initial_module);
    }
    if let Some(addr) = listen {
        server
            .serve_tcp(&addr, |address| {
                let mut stdout = io::stdout().lock();
                let _ = writeln!(stdout, "(server-ready (port {}))", address.port())
                    .and_then(|()| stdout.flush());
            })
            .map_err(|error| error.to_string())?;
    } else {
        server.serve_stdio().map_err(|error| error.to_string())?;
    }
    Ok(0)
}
fn parse_frontend_option(
    args: &mut impl Iterator<Item = String>,
    choice: &mut Option<String>,
) -> Result<(), String> {
    let value = args
        .next()
        .filter(|value| !value.starts_with('-'))
        .ok_or("missing value for --frontend (expected self-hosted or seed)")?;
    if choice.replace(value).is_some() {
        return Err("duplicate --frontend option".into());
    }
    Ok(())
}

// False retains the explicit Stage 0 file-loader path for bootstrap artifacts.
fn select_frontend(choice: Option<String>, sysroot: &project::Sysroot) -> Result<bool, String> {
    let choice = choice.or_else(|| env::var("GNEISS_FRONTEND").ok());
    let use_self_hosted = match choice.as_deref() {
        Some("seed") => false,
        Some("self-hosted") => true,
        Some(value) => {
            return Err(format!(
                "invalid frontend {value:?}; expected self-hosted or seed"
            ))
        }
        None => sysroot.compiler.is_some() && sysroot.tools.is_some(),
    };
    if use_self_hosted {
        if sysroot.compiler.is_none() || sysroot.tools.is_none() {
            return Err("self-hosted frontend requires sysroot packages compiler and tools".into());
        }
        Ok(true)
    } else {
        Ok(false)
    }
}

fn source_files(sources: &BTreeMap<String, String>) -> Vec<SourceFile> {
    sources
        .iter()
        .map(|(path, text)| SourceFile {
            path: path.into(),
            text: text.clone(),
        })
        .collect()
}

// File discovery reads headers only. All language semantics belong to Frontend.
fn source_headers(text: &str) -> Result<(String, Vec<(String, Span)>), Diagnostic> {
    let forms = scanner::read(0, text)?;
    let mut module = String::new();
    let mut imports = Vec::new();
    for form in forms {
        if let SexpKind::List(Delimiter::Paren, fields) = &form.kind {
            match fields.first().and_then(|field| field.atom()) {
                Some("module") => {
                    if let Some(name) = fields.get(1).and_then(|field| field.atom()) {
                        module = name.into();
                    }
                }
                Some("import") => {
                    if let Some(name) = fields.get(1).and_then(|field| field.atom()) {
                        imports.push((name.into(), form.span));
                    }
                }
                _ => {}
            }
        }
    }
    Ok((module, imports))
}

fn collect_sources(
    entry: &Path,
    extra_roots: &[PathBuf],
) -> Result<(BTreeMap<String, String>, String), String> {
    let text =
        fs::read_to_string(entry).map_err(|error| format!("{}: {error}", entry.display()))?;
    let render = |error: Diagnostic, path: &Path, text: &str| {
        render_diagnostic(
            &error,
            &[SourceFile {
                path: path.into(),
                text: text.into(),
            }],
        )
    };
    let (entry_name, _) = source_headers(&text).map_err(|error| render(error, entry, &text))?;
    let parent = entry.parent().unwrap_or(Path::new("."));
    let mut roots = vec![parent.to_path_buf()];
    let mut root = parent.to_path_buf();
    for _ in 1..entry_name.split('.').count() {
        if let Some(parent) = root.parent() {
            root = parent.to_path_buf();
        }
    }
    if !roots.contains(&root) {
        roots.push(root);
    }
    for root in extra_roots {
        if !roots.contains(root) {
            roots.push(root.clone());
        }
    }
    let mut sources = BTreeMap::new();
    let mut seen = BTreeSet::from([entry_name.clone()]);
    let mut pending = vec![(entry.to_path_buf(), text)];
    while let Some((path, text)) = pending.pop() {
        let (_, imports) = source_headers(&text).map_err(|error| render(error, &path, &text))?;
        for (name, span) in imports {
            if !seen.insert(name.clone()) {
                continue;
            }
            let relative = format!("{}.gneiss", name.replace('.', "/"));
            let imported = roots
                .iter()
                .map(|root| root.join(&relative))
                .find(|path| path.is_file())
                .ok_or_else(|| {
                    render(
                        Diagnostic::new(span, format!("module file not found: {relative}"))
                            .with_title("UNKNOWN MODULE"),
                        &path,
                        &text,
                    )
                })?;
            let imported_text = fs::read_to_string(&imported)
                .map_err(|error| render(Diagnostic::new(span, error.to_string()), &path, &text))?;
            pending.push((imported, imported_text));
        }
        sources.insert(path.to_string_lossy().into_owned(), text);
    }
    Ok((sources, entry_name))
}

fn execute_fmt(mut args: impl Iterator<Item = String>) -> Result<i64, String> {
    let mut sysroot_path = None;
    let mut no_cache = false;
    let mut formatter_args = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--no-cache" => no_cache = true,
            "--sysroot" => {
                let path = args
                    .next()
                    .filter(|arg| !arg.starts_with('-'))
                    .ok_or("missing path argument for --sysroot")?;
                if sysroot_path.replace(PathBuf::from(path)).is_some() {
                    return Err("duplicate --sysroot option".into());
                }
            }
            _ => formatter_args.push(arg),
        }
    }
    let sysroot = project::discover_sysroot(sysroot_path.as_deref())?;
    let tools = sysroot
        .tools
        .ok_or("sysroot package tools is unavailable")?;
    let entry = tools.join("gneiss/fmt-cli.gneiss");
    let (core, sources) = cache::load_or_compile_seed(
        "fmt-cli",
        &entry,
        &[tools, sysroot.stdlib],
        cache::cache_dir(no_cache).as_deref(),
    )?;
    let render = |error: Diagnostic| render_diagnostic(&error, &sources);
    let program = compile::compile(&core).map_err(render)?;
    let mut vm = Vm::new(program);
    vm.set_host_io(Rc::new(StdHostIo::default()));
    vm.run(&DefId("gneiss.fmt-cli.main".into()), &formatter_args)
        .map_err(|trap| render(Diagnostic::new(trap.span, trap.message).with_title("RUNTIME TRAP")))
}
fn execute_core(command: &str, mut args: impl Iterator<Item = String>) -> Result<i64, String> {
    let mut workers = None;
    let mut file = None;
    let mut entry = None;
    let mut program_args = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--workers" if command == "run-core" => parse_workers(&mut args, &mut workers)?,
            "--entry" if command == "run-core" => {
                let value = args
                    .next()
                    .filter(|value| !value.starts_with('-'))
                    .ok_or("missing value for --entry")?;
                if entry.replace(DefId(value)).is_some() {
                    return Err("duplicate --entry option".into());
                }
            }
            "--" if command == "run-core" => {
                program_args.extend(args);
                break;
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag {flag:?}")),
            _ if file.is_none() => file = Some(arg),
            _ => {
                return Err(
                    "unexpected argument; program arguments must follow -- with run-core".into(),
                )
            }
        }
    }
    let file = file.ok_or("missing Core file")?;
    let text = fs::read_to_string(&file).map_err(|error| format!("{file}: {error}"))?;
    let core = sexp::parse_core(0, &text).map_err(|error| error.to_string())?;
    verify::verify(&core).map_err(|error| error.to_string())?;
    if command == "verify-core" {
        return Ok(0);
    }
    let entry = match entry {
        Some(entry) => entry,
        None => {
            let mut mains = core.defs.iter().filter(|def| def.id.0.ends_with(".main"));
            let main = mains
                .next()
                .ok_or("no *.main definition; specify --entry <def-id>")?;
            if mains.next().is_some() {
                return Err("multiple *.main definitions; specify --entry <def-id>".into());
            }
            main.id.clone()
        }
    };
    let program = compile::compile(&core).map_err(|error| error.to_string())?;
    let mut vm = Vm::new(program);
    vm.set_worker_config(workers.unwrap_or(WorkerConfig::Auto));
    vm.set_host_io(Rc::new(StdHostIo::streaming()));
    vm.run(&entry, &program_args)
        .map_err(|error| error.to_string())
}
fn main() -> ExitCode {
    match execute() {
        Ok(0) => ExitCode::SUCCESS,
        Ok(code @ 1..=255) => ExitCode::from(code as u8),
        Ok(_) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
