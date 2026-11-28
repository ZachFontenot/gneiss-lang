#![forbid(unsafe_code)]
use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::{env, path::Path, process::ExitCode};
fn execute() -> Result<i64, String> {
    let mut args = env::args().skip(1);
    let command = args
        .next()
        .ok_or("usage: gneiss check <file> | gneiss run <file> [-- args...]")?;
    if command != "check" && command != "run" {
        return Err(format!(
            "unknown command {command:?}; expected check or run"
        ));
    }
    let file = args.next().ok_or("missing entry file")?;
    let mut program_args: Vec<String> = args.collect();
    if !program_args.is_empty() {
        if command != "run" || program_args[0] != "--" {
            return Err("program arguments must follow -- with the run command".into());
        }
        program_args.remove(0);
    }
    let resolved = resolve::load(Path::new(&file)).map_err(|e| e.to_string())?;
    let core = infer::infer(&resolved).map_err(|e| e.to_string())?;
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
