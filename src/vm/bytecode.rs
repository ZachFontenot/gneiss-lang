use crate::{
    core::ir::*,
    span::Span,
    vm::{heap::GlobalId, prims::PrimId},
};
use std::collections::BTreeMap;
#[derive(Clone, Debug)]
pub enum Instruction {
    Literal(Literal),
    Local(usize),
    Global(GlobalId, Span),
    Ctor(CtorId, usize),
    Prim(PrimId),
    Closure {
        code: usize,
        multi: Option<(u16, usize)>,
        captures: Vec<usize>,
    },
    Rec(Vec<RecBinding>),
    Bind(usize),
    Unbind(Vec<usize>),
    Apply {
        tail: bool,
        span: Span,
    },
    ApplyN {
        arity: u16,
        tail: bool,
        span: Span,
    },
    CallPrim {
        op: PrimId,
        span: Span,
        tail: bool,
    },
    MakeAdt(CtorId, u16),
    Vector(usize),
    Branch {
        yes: usize,
        no: usize,
    },
    Jump(usize),
    Case {
        arms: Vec<(Test, usize)>,
        default: Option<usize>,
    },
    Return,
}
#[derive(Clone, Debug)]
pub struct RecBinding {
    pub slot: usize,
    pub code: usize,
    pub multi: Option<(u16, usize)>,
    pub captures: Vec<usize>,
}
#[derive(Clone, Debug)]
pub enum Test {
    Ctor(CtorId, Vec<usize>),
    Lit(Literal),
}
#[derive(Clone, Debug, Default)]
pub struct Code {
    pub arity: usize,
    pub locals: usize,
    pub instructions: Vec<Instruction>,
}
/// Immutable definition-to-code dispatch table for one evaluation generation.
/// Compatible generations preserve the name registry and its GlobalIds; only
/// code targets change. New definitions must append IDs, never renumber them.
/// Closures hold code indices directly and therefore pin their code revision.
#[derive(Clone, Debug, Default)]
pub struct GenTable {
    pub definitions: BTreeMap<DefId, GlobalId>,
    pub code: Vec<usize>,
    pub names: Vec<DefId>,
}
#[derive(Clone, Debug)]
pub struct Program {
    pub code: Vec<Code>,
    pub generation: GenTable,
    pub initializers: Vec<DefId>,
    pub functions: std::collections::BTreeSet<DefId>,
}

/// Stable slab handle; a slot is reusable only after its last live owner is gone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CodeId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RevisionId(pub u64);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureMeta {
    pub name: String,
    pub ty: CoreType,
}
#[derive(Clone, Debug)]
pub struct CodeMeta {
    pub revision: RevisionId,
    pub def_id: Option<DefId>,
    pub span: Span,
    pub captures: Vec<CaptureMeta>,
}
#[derive(Clone, Debug)]
pub struct CodeChunk {
    pub code: std::rc::Rc<Code>,
    pub meta: CodeMeta,
}
#[derive(Clone, Debug, Default)]
pub struct CodeStore {
    slots: Vec<Option<CodeChunk>>,
    free: Vec<u32>,
}
impl CodeStore {
    pub fn alloc(&mut self, chunk: CodeChunk) -> CodeId {
        if let Some(id) = self.free.pop() {
            self.slots[id as usize] = Some(chunk);
            CodeId(id)
        } else {
            let id = u32::try_from(self.slots.len()).expect("code handle space exhausted");
            self.slots.push(Some(chunk));
            CodeId(id)
        }
    }
    pub fn get_opt(&self, id: CodeId) -> Option<&CodeChunk> {
        self.slots.get(id.0 as usize)?.as_ref()
    }
    pub fn live_ids(&self) -> Vec<CodeId> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| slot.as_ref().map(|_| CodeId(i as u32)))
            .collect()
    }
    pub fn get(&self, id: CodeId) -> &CodeChunk {
        self.slots[id.0 as usize]
            .as_ref()
            .expect("live code handle")
    }
    pub fn free(&mut self, id: CodeId) -> Option<CodeChunk> {
        let chunk = self.slots.get_mut(id.0 as usize)?.take()?;
        self.free.push(id.0);
        Some(chunk)
    }
    pub(crate) fn replace_code(&mut self, id: CodeId, code: Code) {
        self.slots[id.0 as usize]
            .as_mut()
            .expect("live code handle")
            .code = std::rc::Rc::new(code);
    }
    pub fn live(&self) -> usize {
        self.slots.len() - self.free.len()
    }
    pub fn contains(&self, id: CodeId) -> bool {
        self.slots.get(id.0 as usize).is_some_and(Option::is_some)
    }
}

#[cfg(test)]
mod live_store_tests {
    use super::*;
    #[test]
    fn reclaiming_a_chunk_reuses_only_its_slot() {
        let mut store = CodeStore::default();
        let chunk = || CodeChunk {
            code: std::rc::Rc::new(Code::default()),
            meta: CodeMeta {
                revision: RevisionId(7),
                def_id: None,
                span: Span::default(),
                captures: vec![],
            },
        };
        let first = store.alloc(chunk());
        let retained = store.alloc(chunk());
        assert_eq!(store.live(), 2);
        assert!(store.free(first).is_some());
        assert!(!store.contains(first));
        assert_eq!(store.get(retained).meta.revision, RevisionId(7));
        assert_eq!(store.alloc(chunk()), first);
        assert_eq!(store.live(), 2);
    }
}
