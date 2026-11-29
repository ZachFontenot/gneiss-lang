#![forbid(unsafe_code)]
use gneiss::{
    core::{ir::DefId, sexp, verify},
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::ExitCode,
};
fn execute() -> Result<i64, String> {
    let mut args = env::args().skip(1);
    let command = args.next().ok_or(
        "usage: gneiss check [--root <dir> | -I <dir>]... <file> | gneiss run [--root <dir> | -I <dir>]... <file> [-- args...] | gneiss emit-core [--root <dir> | -I <dir>]... <file> | gneiss verify-core <core-file> | gneiss run-core [--entry <def-id>] <core-file> [--entry <def-id>] [-- args...]",
    )?;
    if command == "verify-core" || command == "run-core" {
        return execute_core(&command, args);
    }
    if command != "check" && command != "run" && command != "emit-core" {
        return Err(format!(
            "unknown command {command:?}; expected check, run, emit-core, verify-core, or run-core"
        ));
    }
    let mut roots = Vec::new();
    let file = loop {
        let arg = args.next().ok_or("missing entry file")?;
        match arg.as_str() {
            "--root" | "-I" => {
                let root = args
                    .next()
                    .filter(|p| !p.starts_with('-'))
                    .ok_or_else(|| format!("missing path argument for {arg}"))?;
                roots.push(PathBuf::from(root));
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag {flag:?}")),
            _ => break arg,
        }
    };
    let mut program_args: Vec<String> = args.collect();
    if !program_args.is_empty() {
        if command != "run" || program_args[0] != "--" {
            return Err("program arguments must follow -- with the run command".into());
        }
        program_args.remove(0);
    }
    let resolved = resolve::load_with_roots(Path::new(&file), &roots).map_err(|e| e.to_string())?;
    let core = infer::infer(&resolved).map_err(|e| e.to_string())?;
    verify::verify(&core).map_err(|e| e.to_string())?;
    if command == "emit-core" {
        print!("{}", sexp::format_core(&core));
        return Ok(0);
    }
    // Compilation independently verifies every Core definition before producing bytecode.
    let program = compile::compile(&core).map_err(|e| e.to_string())?;
    if command == "check" {
        return Ok(0);
    }
    let mut vm = Vm::new(program);
    vm.live_io = true;
    vm.run(&DefId(format!("{}.main", resolved.entry)), &program_args)
        .map_err(|e| e.to_string())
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
    vm.live_io = true;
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
