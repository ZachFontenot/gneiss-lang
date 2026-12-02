use gneiss::{
    cache,
    core::{ir::DefId, sexp, verify},
    diag::{render_diagnostic, Diagnostic},
    live::{LiveServer, LiveSession, ManifestStore},
    project, resolve,
    types::infer,
    vm::{compile, host_io::StdHostIo, vm::Vm},
};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    rc::Rc,
};
fn execute() -> Result<i64, String> {
    let mut args = env::args().skip(1);
    let command = args.next().ok_or(
        "usage: source commands accept --sysroot <dir> and --no-stdlib; gneiss fmt [--sysroot <dir>] [<file> | --check <file>... | --write <file>...]; gneiss check [--root <dir> | -I <dir>]... <file> | gneiss run [--root <dir> | -I <dir>]... <file> [-- args...] | gneiss emit-core [--root <dir> | -I <dir>]... <file> | gneiss verify-core <core-file> | gneiss run-core [--entry <def-id>] <core-file> [--entry <def-id>] [-- args...] | gneiss serve (--stdio | --listen <addr>) [--root <dir> | -I <dir>]... [--manifest <dir>] [<entry.gneiss>]",
    )?;
    if command == "fmt" {
        return execute_fmt(args);
    }
    if command == "serve" {
        return execute_serve(args);
    }
    if command == "verify-core" || command == "run-core" {
        return execute_core(&command, args);
    }
    if command != "check" && command != "run" && command != "emit-core" {
        return Err(format!(
            "unknown command {command:?}; expected check, run, emit-core, verify-core, run-core, serve, or fmt (--sysroot <dir>)"
        ));
    }
    let mut roots = Vec::new();
    let mut sysroot_path = None;
    let mut include_stdlib = true;
    let mut file = None;
    let mut program_args = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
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
            "--no-stdlib" => include_stdlib = false,
            "--no-cache" => {}
            "--" if command == "run" => {
                program_args.extend(args);
                break;
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag {flag:?}")),
            _ if file.is_none() => file = Some(PathBuf::from(arg)),
            _ => return Err("program arguments must follow -- with the run command".into()),
        }
    }
    let sysroot = project::discover_sysroot(sysroot_path.as_deref())?;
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
    let mut sources = Vec::new();
    let resolved = resolve::load_with_sources(Path::new(&file), &roots, &mut sources)
        .map_err(|e| render_diagnostic(&e, &sources))?;
    let render = |e: Diagnostic| render_diagnostic(&e, &resolved.sources);
    let core = infer::infer(&resolved).map_err(render)?;
    verify::verify(&core).map_err(render)?;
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
    vm.set_host_io(Rc::new(StdHostIo));
    vm.run(&DefId(format!("{}.main", resolved.entry)), &program_args)
        .map_err(|trap| render(Diagnostic::new(trap.span, trap.message).with_title("RUNTIME TRAP")))
}
fn execute_serve(mut args: impl Iterator<Item = String>) -> Result<i64, String> {
    let mut stdio = false;
    let mut listen = None;
    let mut roots = Vec::new();
    let mut sysroot_path = None;
    let mut include_stdlib = true;
    let mut no_cache = false;
    let mut manifest = None;
    let mut entry = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--stdio" => {
                if stdio {
                    return Err("duplicate --stdio option".into());
                }
                stdio = true;
            }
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
    if stdio == listen.is_some() {
        return Err("serve requires exactly one of --stdio or --listen <addr>".into());
    }
    let sysroot = project::discover_sysroot(sysroot_path.as_deref())?;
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
    let restored = manifest
        .as_ref()
        .map(ManifestStore::load)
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
                    let sources = match resolve::load_with_roots(Path::new(&entry), &roots) {
                        Ok(program) => program
                            .sources
                            .into_iter()
                            .map(|source| (source.path.to_string_lossy().into_owned(), source.text))
                            .collect(),
                        Err(_) => BTreeMap::from([(entry, entry_text)]),
                    };
                    match LiveSession::from_sources(sources.clone()) {
                        Ok(session) => session,
                        Err(_) => {
                            let mut session = LiveSession::from_sources(default_sources())
                                .map_err(|error| error.to_string())?;
                            session.set_search_roots(roots.clone());
                            session.load_project(sources);
                            session
                        }
                    }
                }
                None => LiveSession::from_sources(default_sources())
                    .map_err(|error| error.to_string())?,
            };
            if let Some(manifest) = &manifest {
                manifest.save(&session).map_err(|error| error.to_string())?;
            }
            session
        }
    };
    session.set_search_roots(roots);
    session.set_sysroot(sysroot);
    session.set_cache_disabled(no_cache);
    let mut server = match manifest {
        Some(manifest) => LiveServer::with_manifest(session, manifest),
        None => LiveServer::new(session),
    };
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
    vm.set_host_io(Rc::new(StdHostIo));
    vm.run(&DefId("gneiss.fmt-cli.main".into()), &formatter_args)
        .map_err(|trap| render(Diagnostic::new(trap.span, trap.message).with_title("RUNTIME TRAP")))
}
fn execute_core(command: &str, mut args: impl Iterator<Item = String>) -> Result<i64, String> {
    let mut file = None;
    let mut entry = None;
    let mut program_args = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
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
    vm.set_host_io(Rc::new(StdHostIo));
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
