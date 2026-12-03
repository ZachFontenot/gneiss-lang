//! The direct LiveSession API uses the same source-preserving edits as the
//! live harness. Keep only their transitive definitions in this small VM.
use super::*;
use crate::vm::{bytecode::Program, heap::Object, host_io::SandboxHostIo};
use std::sync::OnceLock;

fn program() -> Result<&'static Program> {
    static PROGRAM: OnceLock<Result<Program>> = OnceLock::new();
    PROGRAM
        .get_or_init(|| {
            let mut core = crate::core::sexp::parse_core(
                0,
                include_str!(concat!(env!("OUT_DIR"), "/harness.core")),
            )?;
            let definitions: BTreeMap<_, _> = core.defs.iter().map(|d| (&d.id, d)).collect();
            let mut keep = BTreeSet::new();
            let mut pending = vec![
                DefId("gneiss.harness.splice.splice-forms".into()),
                DefId("gneiss.harness.splice.undefine-form".into()),
            ];
            while let Some(id) = pending.pop() {
                if keep.insert(id.clone()) {
                    let def = definitions.get(&id).ok_or_else(|| {
                        Diagnostic::new(
                            Span::default(),
                            format!("missing harness definition {id:?}"),
                        )
                    })?;
                    pending.extend(def.deps.iter().filter_map(|dep| match dep {
                        DepRef::Def { id, .. } => Some(id.clone()),
                        _ => None,
                    }));
                }
            }
            core.defs.retain(|d| keep.contains(&d.id));
            compile::compile(&core)
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn invalid() -> Diagnostic {
    Diagnostic::new(Span::default(), "harness splice returned an invalid result")
}

fn object(vm: &Vm, value: Value) -> Result<&Object> {
    match value {
        Value::Heap(id) => vm.heap.get_opt(id).ok_or_else(invalid),
        _ => Err(invalid()),
    }
}

pub(super) fn edit(operation: &str, file: u32, source: &str, change: &str) -> Result<String> {
    let mut vm = Vm::new(program()?.clone());
    vm.set_host_io(Rc::new(SandboxHostIo));
    let trap = |e: crate::vm::vm::Trap| Diagnostic::new(e.span, e.message);
    vm.initialize().map_err(trap)?;
    let function = vm
        .global(&DefId(format!("gneiss.harness.splice.{operation}")))
        .ok_or_else(invalid)?;
    let text = vm.string(source);
    let function = vm.call(function, text).map_err(trap)?;
    let input = vm.string(change);
    let output = vm.call(function, input).map_err(trap)?;
    let Object::Adt(tag, fields) = object(&vm, output)? else {
        return Err(invalid());
    };
    let [value] = fields.as_slice() else {
        return Err(invalid());
    };
    match (tag.ty, tag.tag, object(&vm, *value)?) {
        (crate::vm::prims::RESULT, 1, Object::String(text)) => Ok(text.clone()),
        (crate::vm::prims::RESULT, 0, Object::Adt(_, fields)) => {
            let [span, message] = fields.as_slice() else {
                return Err(invalid());
            };
            let Object::String(message) = object(&vm, *message)? else {
                return Err(invalid());
            };
            let Object::Adt(_, fields) = object(&vm, *span)? else {
                return Err(invalid());
            };
            let [_, Value::Int(start), Value::Int(end)] = fields.as_slice() else {
                return Err(invalid());
            };
            let at = Span {
                file_id: file,
                start: (*start).try_into().map_err(|_| invalid())?,
                end: (*end).try_into().map_err(|_| invalid())?,
            };
            Err(Diagnostic::new(at, message.clone()))
        }
        _ => Err(invalid()),
    }
}
