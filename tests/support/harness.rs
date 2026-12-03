//! In-process wire client for the live harness acceptance tests.
use gneiss::{
    core::ir::Literal,
    live::{
        kernel::{HarnessKernel, KernelConfig},
        LiveSession,
    },
    project::discover_sysroot,
    span::Span,
    syntax::lexer::{read, Sexp, SexpKind},
};
use std::path::Path;

pub fn boot(sources: &[(&str, &str)]) -> HarnessKernel {
    let user =
        LiveSession::from_sources(sources.iter().map(|&(k, v)| (k.into(), v.into())).collect())
            .unwrap();
    let sysroot = discover_sysroot(Some(Path::new(env!("CARGO_MANIFEST_DIR")))).unwrap();
    HarnessKernel::boot(user, &sysroot, KernelConfig::default()).unwrap()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Node {
    Atom(String),
    Text(String),
    Int(i64),
    List(Vec<Node>),
}

impl Node {
    fn parse(s: &Sexp) -> Self {
        match &s.kind {
            SexpKind::Atom(s) => Node::Atom(s.clone()),
            SexpKind::Lit(Literal::String(s)) => Node::Text(s.clone()),
            SexpKind::Lit(Literal::Int(n)) => Node::Int(*n),
            SexpKind::Lit(Literal::Bool(b)) => Node::Atom(b.to_string()),
            SexpKind::Lit(lit) => panic!("unexpected response literal {lit:?}"),
            SexpKind::List(_, items) => Node::List(items.iter().map(Self::parse).collect()),
        }
    }
    pub fn list(&self) -> &[Node] {
        let Self::List(nodes) = self else {
            panic!("expected list, got {self:?}")
        };
        nodes
    }
    pub fn field(&self, key: &str) -> &Node {
        self.list()
            .iter()
            .find_map(|n| match n {
                Node::List(v) if matches!(v.first(), Some(Node::Atom(k)) if k == key) => v.get(1),
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing {key} in {self:?}"))
    }
    pub fn text(&self) -> &str {
        match self {
            Self::Atom(s) | Self::Text(s) => s,
            _ => panic!("expected text, got {self:?}"),
        }
    }
    pub fn number(&self) -> u64 {
        match self {
            Self::Int(n) => (*n).try_into().unwrap(),
            Self::Text(s) => s.parse().unwrap(),
            _ => panic!("expected number, got {self:?}"),
        }
    }
    pub fn span(&self) -> Span {
        Span::new(
            self.field("file-id").number() as u32,
            self.field("start").number() as usize,
            self.field("end").number() as usize,
        )
    }
}

pub fn parse(text: &str) -> Node {
    let [tree]: [Sexp; 1] = read(0, text).unwrap().try_into().unwrap();
    Node::parse(&tree)
}

pub fn request(k: &mut HarnessKernel, body: &str) -> Vec<Node> {
    let [reply]: [String; 1] = k
        .handle_wire_request(&format!("(req 1 {body})"))
        .try_into()
        .unwrap();
    let frame = parse(&reply);
    let [tag, id, response] = frame.list() else {
        panic!("unexpected reply {reply}")
    };
    assert_eq!(tag.text(), "res");
    assert_eq!(id.number(), 1);
    response.list().to_vec()
}

pub fn ok(k: &mut HarnessKernel, body: &str) -> Node {
    let reply = request(k, body);
    let [tag, payload] = reply.as_slice() else {
        panic!("{body}: {reply:?}")
    };
    assert_eq!(tag.text(), "ok", "{body}: {reply:?}");
    payload.clone()
}

#[allow(dead_code)]
pub fn error(k: &mut HarnessKernel, body: &str, code: &str) -> Vec<Node> {
    let reply = request(k, body);
    assert_eq!(reply[0].text(), "err", "{body}: {reply:?}");
    assert_eq!(reply[1].text(), code, "{body}: {reply:?}");
    reply
}
