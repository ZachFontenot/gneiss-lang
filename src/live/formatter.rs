//! A shared, sandboxed formatter VM, independent of the live program heap.
use super::*;
use crate::{cache, project, vm::heap::Object, vm::host_io::SandboxHostIo};

pub(super) struct WarmFormatter {
    vm: Vm,
    entry: DefId,
}

impl WarmFormatter {
    fn new(sysroot: &project::Sysroot, disabled: bool) -> Result<Self> {
        let tools = sysroot.tools.as_ref().ok_or_else(|| {
            Diagnostic::new(Span::default(), "sysroot package tools is unavailable")
        })?;
        let roots = vec![tools.clone(), sysroot.stdlib.clone()];
        let directory = cache::cache_dir(disabled);
        let (core, _) = cache::load_or_compile_seed(
            "live-formatter",
            &tools.join("gneiss/fmt.gneiss"),
            &roots,
            directory.as_deref(),
        )
        .map_err(|message| Diagnostic::new(Span::default(), message))?;
        verify::verify(&core)?;
        let mut vm = Vm::new(compile::compile(&core)?);
        vm.set_host_io(Rc::new(SandboxHostIo));
        vm.fuel = Some(50_000_000);
        vm.initialize()
            .map_err(|trap| Diagnostic::new(trap.span, trap.message))?;
        Ok(Self {
            vm,
            entry: DefId("gneiss.fmt.format-source".into()),
        })
    }

    fn format(&mut self, source: &str) -> Result<String> {
        self.vm.fuel = Some(50_000_000);
        let result = (|| {
            let function = self.vm.global(&self.entry).ok_or_else(invalid_result)?;
            let function = self
                .vm
                .call(function, Value::Int(0))
                .map_err(|trap| Diagnostic::new(trap.span, trap.message))?;
            let source = self.vm.string(source);
            let value = self
                .vm
                .call(function, source)
                .map_err(|trap| Diagnostic::new(trap.span, trap.message))?;
            self.decode(value)
        })();
        self.vm.collect(&[]);
        result
    }

    fn object(&self, value: Value) -> Result<&Object> {
        match value {
            Value::Heap(id) => self.vm.heap.get_opt(id).ok_or_else(invalid_result),
            _ => Err(invalid_result()),
        }
    }
    fn decode(&self, value: Value) -> Result<String> {
        let Object::Adt(ctor, fields) = self.object(value)? else {
            return Err(invalid_result());
        };
        let [value] = fields.as_slice() else {
            return Err(invalid_result());
        };
        if *ctor
            == (CtorId {
                ty: crate::vm::prims::RESULT,
                tag: 1,
            })
        {
            let Object::String(text) = self.object(*value)? else {
                return Err(invalid_result());
            };
            return Ok(text.clone());
        }
        if *ctor
            != (CtorId {
                ty: crate::vm::prims::RESULT,
                tag: 0,
            })
        {
            return Err(invalid_result());
        }
        let Object::Adt(_, fields) = self.object(*value)? else {
            return Err(invalid_result());
        };
        let [span, message] = fields.as_slice() else {
            return Err(invalid_result());
        };
        let Object::String(message) = self.object(*message)? else {
            return Err(invalid_result());
        };
        let Object::Adt(_, fields) = self.object(*span)? else {
            return Err(invalid_result());
        };
        let [Value::Int(file), Value::Int(start), Value::Int(end)] = fields.as_slice() else {
            return Err(invalid_result());
        };
        let span = Span {
            file_id: u32::try_from(*file).map_err(|_| invalid_result())?,
            start: u32::try_from(*start).map_err(|_| invalid_result())?,
            end: u32::try_from(*end).map_err(|_| invalid_result())?,
        };
        Err(Diagnostic::new(span, message.clone()))
    }
}
fn invalid_result() -> Diagnostic {
    Diagnostic::new(Span::default(), "formatter returned an invalid result")
}

impl LiveSession {
    pub fn set_sysroot(&mut self, sysroot: project::Sysroot) {
        self.sysroot = Some(sysroot);
        // Changing configuration must not change a clone's formatter.
        self.formatter = Rc::new(std::cell::RefCell::new(None));
    }
    pub fn set_cache_disabled(&mut self, disabled: bool) {
        self.cache_disabled = disabled;
    }
    pub fn format_source(&self, source: &str) -> Result<String> {
        let mut formatter = self.formatter.borrow_mut();
        if formatter.is_none() {
            let sysroot = self
                .sysroot
                .clone()
                .map(Ok)
                .unwrap_or_else(|| project::discover_sysroot(None))
                .map_err(|_| {
                    Diagnostic::new(Span::default(), "sysroot package tools is unavailable")
                })?;
            *formatter = Some(WarmFormatter::new(&sysroot, self.cache_disabled)?);
        }
        formatter
            .as_mut()
            .expect("formatter initialized")
            .format(source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatter_is_shared_and_collects_request_garbage() {
        let mut session = LiveSession::from_sources(BTreeMap::new()).unwrap();
        session.set_cache_disabled(true);
        session.set_sysroot(project::Sysroot {
            stdlib: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stdlib"),
            tools: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools")),
            compiler: None,
            harness: None,
        });
        let clone = session.clone();
        assert!(Rc::ptr_eq(&session.formatter, &clone.formatter));
        assert_eq!(
            session.format_source("(define x 1)").unwrap(),
            "(define x 1)\n"
        );
        let initial = session.formatter.borrow().as_ref().unwrap().vm.heap.live();
        for _ in 0..3 {
            assert_eq!(
                clone.format_source("(define y 2)").unwrap(),
                "(define y 2)\n"
            );
        }
        assert_eq!(
            session.formatter.borrow().as_ref().unwrap().vm.heap.live(),
            initial
        );
        session.set_sysroot(project::Sysroot {
            stdlib: PathBuf::new(),
            tools: None,
            compiler: None,
            harness: None,
        });
        let diagnostic = session.format_source("").unwrap_err();
        assert_eq!(diagnostic.message, "sysroot package tools is unavailable");
        assert_eq!(diagnostic.span, Span::default());
        assert!(!Rc::ptr_eq(&session.formatter, &clone.formatter));
        assert_eq!(clone.format_source("").unwrap(), "");
    }
}
