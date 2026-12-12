use crate::{
    core::ir::*,
    span::Span,
    vm::{heap::GlobalId, prims::PrimId},
};
use std::{collections::BTreeMap, sync::Arc};
/// A saturated primitive keeps the source location and tail-return behavior of CallPrim.
#[derive(Clone, Copy, Debug)]
pub struct InlineSite {
    pub span: Span,
    pub tail: bool,
}

#[derive(Clone, Copy, Debug)]
pub enum IntConstOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
}
#[derive(Clone, Debug)]
pub enum Instruction {
    Literal(Literal),
    Local(usize),
    // The following Literal and scalar opcode also serve as the slow path for
    // a fuel or cancellation boundary inside this three-instruction sequence.
    LocalIntConst {
        slot: usize,
        rhs: i64,
        op: IntConstOp,
        span: Span,
    },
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
    AddInt(InlineSite),
    SubInt(InlineSite),
    MulInt(InlineSite),
    DivInt(InlineSite),
    ModInt(InlineSite),
    EqInt(InlineSite),
    LtInt(InlineSite),
    LeInt(InlineSite),
    GtInt(InlineSite),
    GeInt(InlineSite),
    NotBool(InlineSite),
    VecGet(InlineSite),
    VecLen(InlineSite),
    StrByteAt(InlineSite),
    StrByteLen(InlineSite),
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
    // These stages preserve curried dispatch for host inspection and for
    // retained code whose named recursive call targets a different revision.
    SelfGlobal(GlobalId, Span),
    SelfApply(Span),
    JumpLoop(Box<LoopJump>),
    Case {
        arms: Vec<(Test, usize)>,
        default: Option<usize>,
    },
    Return,
}
/// Keep the back-edge operands out of line so they do not increase the
/// footprint of every instruction in every chunk.
#[derive(Clone, Debug)]
pub struct LoopJump {
    pub params: LoopParams,
    pub target: usize,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub enum LoopParams {
    Contiguous {
        first_slot: usize,
        arity: usize,
    },
    // A curried entry captures only earlier parameters it uses, in LocalId
    // order. External Core may number the parameters in any order.
    Mapped {
        slots: Vec<Option<usize>>,
        temporaries: usize,
    },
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
    pub loop_entry: Option<Box<LoopEntry>>,
}
impl Code {
    /// Returns `(entry_code, multi_entry)` when this initializer chunk
    /// unconditionally builds a zero-capture closure with no heap reads or
    /// effects, allowing workers to materialize it directly from shared code.
    pub fn zero_capture_closure(&self) -> Option<(usize, Option<(u16, usize)>)> {
        match self.instructions.as_slice() {
            [Instruction::Closure {
                code,
                multi,
                captures,
            }, Instruction::Return]
                if captures.is_empty() =>
            {
                Some((*code, *multi))
            }
            _ => None,
        }
    }
}
/// A named loop can jump in place while this initializer supplies its global.
#[derive(Clone, Debug)]
pub struct LoopEntry {
    pub global: GlobalId,
    pub initializer: usize,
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
    pub code: Arc<Code>,
    pub meta: CodeMeta,
}
#[derive(Clone, Debug, Default)]
pub struct CodeStore {
    slots: Vec<Option<Arc<CodeChunk>>>,
    free: Vec<u32>,
    version: u64,
}
impl CodeStore {
    pub fn alloc(&mut self, chunk: CodeChunk) -> CodeId {
        self.version = self.version.wrapping_add(1);
        let chunk = Arc::new(chunk);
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
        self.slots.get(id.0 as usize)?.as_deref()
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
            .as_deref()
            .expect("live code handle")
    }
    pub fn free(&mut self, id: CodeId) -> Option<CodeChunk> {
        let chunk = self.slots.get_mut(id.0 as usize)?.take()?;
        self.free.push(id.0);
        self.version = self.version.wrapping_add(1);
        Some(Arc::unwrap_or_clone(chunk))
    }
    pub(crate) fn replace_code(&mut self, id: CodeId, code: Code) {
        let slot = self.slots[id.0 as usize]
            .as_mut()
            .expect("live code handle");
        Arc::make_mut(slot).code = Arc::new(code);
        self.version = self.version.wrapping_add(1);
    }
    pub fn live(&self) -> usize {
        self.slots.len() - self.free.len()
    }
    pub fn contains(&self, id: CodeId) -> bool {
        self.slots.get(id.0 as usize).is_some_and(Option::is_some)
    }
    pub fn version(&self) -> u64 {
        self.version
    }
    /// Immutable snapshot shareable across worker threads without copying bytecode.
    pub fn snapshot(&self) -> Arc<CodeStore> {
        Arc::new(self.clone())
    }
}

/// Shareable, immutable code image free of worker-local heap handles.
#[derive(Clone, Debug)]
pub enum CodeImage {
    Batch(Arc<Program>),
    Live(Arc<CodeStore>),
}
impl CodeImage {
    pub fn code(&self, index: usize) -> Option<&Code> {
        match self {
            Self::Batch(program) => program.code.get(index),
            Self::Live(store) => store.get_opt(CodeId(index as u32)).map(|c| &*c.code),
        }
    }
    pub fn arc_code(&self, index: usize) -> Option<Arc<Code>> {
        match self {
            Self::Batch(program) => program.code.get(index).cloned().map(Arc::new),
            Self::Live(store) => store
                .get_opt(CodeId(index as u32))
                .map(|c| Arc::clone(&c.code)),
        }
    }
    pub fn revision(&self, index: usize) -> Option<RevisionId> {
        match self {
            Self::Batch(_) => None,
            Self::Live(store) => store.get_opt(CodeId(index as u32)).map(|c| c.meta.revision),
        }
    }
    pub fn is_live(&self) -> bool {
        matches!(self, Self::Live(_))
    }
}

/// Immutable, thread-safe execution metadata shared across M:N workers for one
/// evaluation generation. Contains zero worker-local `GcId` handles.
#[derive(Clone, Debug)]
pub struct WorkerMetadata {
    pub code: CodeImage,
    pub generation: Arc<GenTable>,
    pub functions: Arc<[bool]>,
}
impl WorkerMetadata {
    pub fn is_live(&self) -> bool {
        self.code.is_live()
    }
    pub fn global_code(&self, global: GlobalId) -> Option<usize> {
        self.generation.code.get(global.0 as usize).copied()
    }
    pub fn global_name(&self, global: GlobalId) -> Option<&DefId> {
        self.generation.names.get(global.0 as usize)
    }
    /// Returns `(entry_code, multi_entry)` if `global` is a top-level function
    /// whose pinned initializer unconditionally creates a zero-capture closure.
    pub fn zero_capture_function(&self, global: GlobalId) -> Option<(usize, Option<(u16, usize)>)> {
        if self.functions.get(global.0 as usize) != Some(&true) {
            return None;
        }
        let init = self.global_code(global)?;
        self.code.code(init)?.zero_capture_closure()
    }
}

#[cfg(test)]
mod live_store_tests {
    use super::*;
    #[test]
    fn reclaiming_a_chunk_reuses_only_its_slot() {
        let mut store = CodeStore::default();
        let chunk = || CodeChunk {
            code: Arc::new(Code::default()),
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
