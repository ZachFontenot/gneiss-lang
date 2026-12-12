//! Module loading, nominal identities, record sugar, and dependency SCCs.
use crate::{
    core::ir::*,
    diag::{Diagnostic, Result},
    span::Span,
    syntax::{ast::*, parser},
    vm::prims,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueRef {
    Global(DefId),
    Ctor(CtorId),
    Prim(prims::PrimOp),
}
#[derive(Clone, Debug)]
pub struct SourceFile {
    pub path: PathBuf,
    pub text: String,
}
#[derive(Clone, Debug)]
pub struct ResolvedModule {
    pub name: String,
    pub defs: Vec<Definition>,
    pub values: BTreeMap<String, ValueRef>,
    pub types: BTreeMap<String, (TypeId, usize)>,
}
#[derive(Clone, Debug)]
pub struct Program {
    pub modules: Vec<ResolvedModule>,
    pub types: Vec<CoreTypeDecl>,
    pub entry: String,
    pub sources: Vec<SourceFile>,
}
#[derive(Clone, Default)]
struct Exports {
    values: BTreeMap<String, ValueRef>,
    types: BTreeMap<String, (TypeId, usize)>,
    bundles: BTreeMap<String, Vec<String>>,
}
pub fn resolve_source(source: &str) -> Result<Program> {
    let module = parser::parse(0, source)?;
    if !module.imports.is_empty() {
        return Err(Diagnostic::new(
            module.imports[0].span,
            "use file loader for imports",
        ));
    }
    let entry = module.name.clone();
    resolve(
        vec![module],
        entry,
        &mut vec![SourceFile {
            path: "<source>".into(),
            text: source.into(),
        }],
    )
}
pub fn load(path: &Path) -> Result<Program> {
    load_with_roots(path, &[])
}
/// Load modules using entry-derived roots first, then distinct extra roots in order.
pub fn load_with_roots(path: &Path, extra_roots: &[PathBuf]) -> Result<Program> {
    load_with_sources(path, extra_roots, &mut Vec::new())
}

fn parse_source(sources: &mut Vec<SourceFile>, source: SourceFile) -> Result<Module> {
    let id = sources.len() as u32;
    sources.push(source);
    parser::parse(id, &sources[id as usize].text).map_err(|mut diagnostic| {
        // An empty list of forms has no token from which to recover its file id.
        diagnostic.span.file_id = id;
        diagnostic
    })
}

/// On success the program owns its sources. On failure the caller retains
/// every file read so far, including the file whose parsing failed.
pub fn load_with_sources(
    path: &Path,
    extra_roots: &[PathBuf],
    sources: &mut Vec<SourceFile>,
) -> Result<Program> {
    sources.clear();
    let text = std::fs::read_to_string(path)
        .map_err(|e| Diagnostic::new(Span::default(), format!("{}: {e}", path.display())))?;
    let entry = parse_source(
        sources,
        SourceFile {
            path: path.into(),
            text,
        },
    )?;
    let mut roots = vec![path.parent().unwrap_or(Path::new(".")).to_path_buf()];
    let mut root = roots[0].clone();
    for _ in 1..entry.name.split('.').count() {
        if let Some(p) = root.parent() {
            root = p.to_path_buf()
        }
    }
    if !roots.contains(&root) {
        roots.push(root)
    }
    for root in extra_roots {
        if !roots.contains(root) {
            roots.push(root.clone());
        }
    }
    let mut modules = vec![];
    let mut active = BTreeSet::new();
    let mut done = BTreeSet::new();
    fn visit(
        m: Module,
        roots: &[PathBuf],
        sources: &mut Vec<SourceFile>,
        modules: &mut Vec<Module>,
        active: &mut BTreeSet<String>,
        done: &mut BTreeSet<String>,
    ) -> Result<()> {
        if done.contains(&m.name) {
            return Ok(());
        }
        if !active.insert(m.name.clone()) {
            return Err(Diagnostic::new(m.span, "module import cycle"));
        }
        for i in &m.imports {
            if active.contains(&i.module) {
                return Err(Diagnostic::new(
                    i.span,
                    format!("module import cycle through {}", i.module),
                ));
            }
            if done.contains(&i.module) {
                continue;
            }
            let relative = format!("{}.gneiss", i.module.replace('.', "/"));
            let file = roots
                .iter()
                .map(|r| r.join(&relative))
                .find(|p| p.is_file())
                .ok_or_else(|| missing_module(i, roots, &relative))?;
            let text = std::fs::read_to_string(&file)
                .map_err(|e| Diagnostic::new(i.span, e.to_string()))?;
            let sub = parse_source(sources, SourceFile { path: file, text })?;
            if sub.name != i.module {
                return Err(Diagnostic::new(
                    sub.span,
                    format!("expected module {}, found {}", i.module, sub.name),
                ));
            }
            visit(sub, roots, sources, modules, active, done)?;
        }
        active.remove(&m.name);
        done.insert(m.name.clone());
        modules.push(m);
        Ok(())
    }
    let name = entry.name.clone();
    visit(entry, &roots, sources, &mut modules, &mut active, &mut done)?;
    resolve(modules, name, sources)
}
/// Resolve an in-memory project in deterministic dependency order.
pub fn resolve_sources(sources: &BTreeMap<String, String>) -> Result<Program> {
    let mut files = Vec::new();
    let mut modules = BTreeMap::new();
    for (path, text) in sources {
        let module = parse_source(
            &mut files,
            SourceFile {
                path: path.into(),
                text: text.clone(),
            },
        )?;
        if modules.contains_key(&module.name) {
            return Err(Diagnostic::new(module.span, "duplicate module"));
        }
        modules.insert(module.name.clone(), module);
    }
    fn visit(
        name: &str,
        modules: &BTreeMap<String, Module>,
        active: &mut BTreeSet<String>,
        done: &mut BTreeSet<String>,
        ordered: &mut Vec<Module>,
    ) -> Result<()> {
        if done.contains(name) {
            return Ok(());
        }
        let module = &modules[name];
        if !active.insert(name.to_owned()) {
            return Err(Diagnostic::new(module.span, "module import cycle"));
        }
        for import in &module.imports {
            if !modules.contains_key(&import.module) {
                return Err(unknown_name(
                    import.span,
                    "UNKNOWN MODULE",
                    format!("module not found: {}", import.module),
                    &import.module,
                    modules.keys().map(String::as_str),
                ));
            }
            visit(&import.module, modules, active, done, ordered)?;
        }
        active.remove(name);
        done.insert(name.to_owned());
        ordered.push(module.clone());
        Ok(())
    }
    let mut ordered = Vec::new();
    let mut active = BTreeSet::new();
    let mut done = BTreeSet::new();
    for name in modules.keys() {
        visit(name, &modules, &mut active, &mut done, &mut ordered)?;
    }
    // Live projects have no CLI entry-point restriction.
    resolve(ordered, String::new(), &mut files)
}

fn resolve(modules: Vec<Module>, entry: String, sources: &mut Vec<SourceFile>) -> Result<Program> {
    let mut program = Program {
        modules: vec![],
        types: prims::prelude_types(),
        entry,
        sources: vec![],
    };
    let mut exports: BTreeMap<String, Exports> = BTreeMap::new();
    for mut m in modules {
        let mut values = BTreeMap::new();
        let mut types = BTreeMap::new();
        for n in prims::NAMES {
            values.insert((*n).into(), ValueRef::Prim(prims::PrimOp((*n).into())));
        }
        for t in prims::prelude_types() {
            types.insert(t.name.clone(), (t.id, t.params.len()));
            for c in t.ctors {
                values.insert(c.name, ValueRef::Ctor(c.id));
            }
        }
        let mut imported_values = BTreeSet::new();
        let mut imported_types = BTreeSet::new();
        for i in &m.imports {
            let e = &exports[&i.module];
            match &i.mode {
                ImportMode::Qualified(alias) => {
                    let prefix = alias.as_ref().unwrap_or(&i.module);
                    for (n, v) in &e.values {
                        let n = format!("{prefix}.{n}");
                        if !imported_values.insert(n.clone()) {
                            return Err(Diagnostic::new(i.span, "import name collision"));
                        }
                        values.insert(n, v.clone());
                    }
                    for (n, v) in &e.types {
                        let n = format!("{prefix}.{n}");
                        if !imported_types.insert(n.clone()) {
                            return Err(Diagnostic::new(i.span, "import type collision"));
                        }
                        types.insert(n, *v);
                    }
                }
                ImportMode::Selective(names) => {
                    for name in names {
                        let mut found = false;
                        if let Some(t) = e.types.get(name) {
                            found = true;
                            if !imported_types.insert(name.clone()) {
                                return Err(Diagnostic::new(i.span, "selective import collision"));
                            }
                            types.insert(name.clone(), *t);
                        }
                        let bundle = e
                            .bundles
                            .get(name)
                            .cloned()
                            .unwrap_or_else(|| vec![name.clone()]);
                        for n in bundle {
                            if let Some(v) = e.values.get(&n) {
                                found = true;
                                if !imported_values.insert(n.clone()) {
                                    return Err(Diagnostic::new(
                                        i.span,
                                        format!("selective import collision: {n}"),
                                    ));
                                }
                                values.insert(n, v.clone());
                            }
                        }
                        if !found {
                            return Err(unknown_name(
                                i.span,
                                "UNKNOWN EXPORT",
                                format!("item {name} is not exported"),
                                name,
                                e.values.keys().chain(e.types.keys()).map(String::as_str),
                            ));
                        }
                    }
                }
            }
        }
        let mut own = Exports::default();
        let mut type_names = BTreeSet::new();
        let mut ctor_names = BTreeSet::new();
        for t in &m.types {
            if BUILTIN_TYPE_NAMES.contains(&t.name.as_str()) {
                return Err(Diagnostic::new(
                    type_name_span(t, sources),
                    format!("cannot redefine built-in type '{}'", t.name),
                ));
            }
            if !type_names.insert(t.name.clone()) || imported_types.contains(&t.name) {
                return Err(Diagnostic::new(t.span, "duplicate type name"));
            }
            for c in &t.ctors {
                if !ctor_names.insert(c.name.clone()) || imported_values.contains(&c.name) {
                    return Err(Diagnostic::new(c.span, "duplicate constructor name"));
                }
            }
        }
        // Hash each recursive component together, referring to external dependencies by identity.
        let index: BTreeMap<_, _> = m
            .types
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        let graph: Vec<Vec<usize>> = m
            .types
            .iter()
            .map(|t| {
                let mut names = BTreeSet::new();
                for c in &t.ctors {
                    for f in &c.fields {
                        type_names_in(f, &mut names)
                    }
                }
                names.iter().filter_map(|n| index.get(n).copied()).collect()
            })
            .collect();
        for mut group in scc(&graph) {
            group.sort_by_key(|&i| m.types[i].name.clone());
            let members: BTreeSet<_> = group.iter().map(|&i| m.types[i].name.clone()).collect();
            let mut canonical = String::new();
            for &i in &group {
                let t = &m.types[i];
                canonical.push_str(&format!(
                    "{}.{}<{}>{:?}",
                    m.name,
                    t.name,
                    t.params.len(),
                    t.record_fields
                ));
                for c in &t.ctors {
                    canonical.push_str(&format!("|{}", c.name));
                    for f in &c.fields {
                        canonical.push_str(&format!(
                            "[{}]",
                            canonical_type(f, &t.params, &members, &types)
                        ));
                    }
                }
            }
            for &i in &group {
                let t = &m.types[i];
                let id = TypeId(hash(&format!("{canonical}#{}", t.name)));
                types.insert(t.name.clone(), (id, t.params.len()));
                own.types.insert(t.name.clone(), (id, t.params.len()));
            }
        }
        for t in &m.types {
            let id = types[&t.name].0;
            let vars: BTreeMap<_, _> = t
                .params
                .iter()
                .enumerate()
                .map(|(i, n)| (n.clone(), TyVarId(i as u32)))
                .collect();
            let mut ctors = vec![];
            let mut bundle = vec![];
            if t.ctors.len() > u16::MAX as usize {
                return Err(Diagnostic::new(t.span, "too many constructors"));
            }
            for (tag, c) in t.ctors.iter().enumerate() {
                let cid = CtorId {
                    ty: id,
                    tag: tag as u16,
                };
                ctors.push(CoreCtorDecl {
                    id: cid,
                    name: c.name.clone(),
                    fields: c
                        .fields
                        .iter()
                        .map(|f| resolve_type(f, &types, &vars))
                        .collect::<Result<_>>()?,
                });
                values.insert(c.name.clone(), ValueRef::Ctor(cid));
                own.values.insert(c.name.clone(), ValueRef::Ctor(cid));
                bundle.push(c.name.clone());
            }
            if let Some(fields) = &t.record_fields {
                for d in record_defs(t, fields) {
                    bundle.push(d.name.clone());
                    m.defs.push(d)
                }
            }
            own.bundles.insert(t.name.clone(), bundle);
            program.types.push(CoreTypeDecl {
                id,
                name: format!("{}.{}", m.name, t.name),
                params: (0..t.params.len()).map(|i| TyVarId(i as u32)).collect(),
                ctors,
                span: t.span,
            });
        }
        let mut names = BTreeSet::new();
        for d in &m.defs {
            if !names.insert(d.name.clone()) || imported_values.contains(&d.name) {
                return Err(Diagnostic::new(
                    d.span,
                    format!("duplicate definition {}", d.name),
                ));
            }
            let v = ValueRef::Global(DefId(format!("{}.{}", m.name, d.name)));
            values.insert(d.name.clone(), v.clone());
            own.values.insert(d.name.clone(), v);
        }
        groups(&m.defs)?;
        if let Some(selected) = &m.exports {
            let mut restricted = Exports::default();
            for n in selected {
                let mut found = false;
                if let Some(t) = own.types.get(n) {
                    found = true;
                    restricted.types.insert(n.clone(), *t);
                    let bundle = own.bundles[n].clone();
                    for b in &bundle {
                        restricted.values.insert(b.clone(), own.values[b].clone());
                    }
                    restricted.bundles.insert(n.clone(), bundle);
                }
                if let Some(v) = own.values.get(n) {
                    found = true;
                    restricted.values.insert(n.clone(), v.clone());
                }
                if !found {
                    return Err(unknown_name(
                        m.span,
                        "UNKNOWN EXPORT",
                        format!("unknown export {n}"),
                        n,
                        own.values
                            .keys()
                            .chain(own.types.keys())
                            .map(String::as_str),
                    ));
                }
            }
            own = restricted;
        }
        exports.insert(m.name.clone(), own);
        program.modules.push(ResolvedModule {
            name: m.name,
            defs: m.defs,
            values,
            types,
        });
    }
    program.sources = std::mem::take(sources);
    Ok(program)
}
fn type_names_in(t: &Type, n: &mut BTreeSet<String>) {
    match &t.kind {
        TypeKind::Name(s) => {
            n.insert(s.clone());
        }
        TypeKind::App(a, b) | TypeKind::Fun(a, b) => {
            type_names_in(a, n);
            type_names_in(b, n)
        }
    }
}
fn canonical_type(
    t: &Type,
    params: &[String],
    members: &BTreeSet<String>,
    types: &BTreeMap<String, (TypeId, usize)>,
) -> String {
    match &t.kind {
        TypeKind::Name(n) => {
            if let Some(i) = params.iter().position(|p| p == n) {
                format!("v{i}")
            } else if members.contains(n) {
                format!("rec:{n}")
            } else if let Some((id, _)) = types.get(n) {
                format!("id:{}", id.0)
            } else {
                n.clone()
            }
        }
        TypeKind::App(a, b) => format!(
            "({} {})",
            canonical_type(a, params, members, types),
            canonical_type(b, params, members, types)
        ),
        TypeKind::Fun(a, b) => format!(
            "({}->{})",
            canonical_type(a, params, members, types),
            canonical_type(b, params, members, types)
        ),
    }
}
fn hash(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3)
    }
    h | 1 << 63
}
// The frozen seed AST keeps the whole declaration span. Recover the name only
// on this diagnostic path, including comments and parameterized type heads.
fn type_name_span(decl: &TypeDecl, sources: &[SourceFile]) -> Span {
    use crate::syntax::lexer::{read, SexpKind};
    let span = decl.span;
    let text = &sources[span.file_id as usize].text[span.start as usize..span.end as usize];
    let forms = read(span.file_id, text).expect("parsed type declaration");
    let SexpKind::List(_, fields) = &forms[0].kind else {
        unreachable!("parsed type declaration")
    };
    let name = match &fields[1].kind {
        SexpKind::List(_, head) => &head[0],
        _ => &fields[1],
    };
    Span {
        file_id: span.file_id,
        start: span.start + name.span.start,
        end: span.start + name.span.end,
    }
}

pub(crate) const BUILTIN_TYPE_NAMES: [&str; 17] = [
    "Int", "Bool", "Unit", "Char", "String", "Bytes", "Vec", "IntMap", "Switch", "Source", "Sink",
    "Clock", "Fs", "Net", "Fiber", "Chan", "StrMap",
];

pub(crate) fn unknown_name<'a>(
    span: Span,
    title: &str,
    message: String,
    name: &str,
    candidates: impl IntoIterator<Item = &'a str>,
) -> Diagnostic {
    let best = candidates
        .into_iter()
        .filter_map(|candidate| {
            let short = if !name.contains('.') {
                candidate.rsplit('.').next().unwrap_or(candidate)
            } else {
                candidate
            };
            edit_distance(name.as_bytes(), short.as_bytes())
                .map(|distance| (distance, candidate != short, candidate))
        })
        .min();
    let diag = Diagnostic::new(span, message).with_title(title);
    match best {
        Some((_, _, candidate)) => diag.with_hint(format!("Did you mean `{candidate}`?")),
        None => diag,
    }
}

// Identifiers are ASCII. Only the five diagonals within two edits of
// the main diagonal can contribute to an accepted distance. Short names use a
// tighter cutoff so punctuation and unrelated one-letter names are not hints.
fn edit_distance(a: &[u8], b: &[u8]) -> Option<usize> {
    let max_len = a.len().max(b.len());
    let limit = if max_len <= 1 {
        0
    } else if max_len <= 3 {
        1
    } else {
        2
    };
    if a.len().abs_diff(b.len()) > limit {
        return None;
    }
    let mut prev = [3, 3, 0, 1, 2];
    for (row, &ch) in a.iter().enumerate() {
        let i = row + 1;
        let mut next = [3; 5];
        for (k, &diagonal) in prev.iter().enumerate() {
            let j = (i + k).checked_sub(2);
            let Some(j) = j.filter(|&j| j <= b.len()) else {
                continue;
            };
            next[k] = if j == 0 {
                i
            } else {
                (diagonal + usize::from(ch != b[j - 1]))
                    .min(prev.get(k + 1).unwrap_or(&3) + 1)
                    .min(if k > 0 { next[k - 1] + 1 } else { 3 })
            };
        }
        if next.iter().all(|&v| v > limit) {
            return None;
        }
        prev = next;
    }
    let result = prev[b.len() + 2 - a.len()];
    (result <= limit).then_some(result)
}

fn missing_module(import: &Import, roots: &[PathBuf], relative: &str) -> Diagnostic {
    let (prefix, _) = import.module.rsplit_once('.').unwrap_or(("", ""));
    let mut names = Vec::new();
    for root in roots {
        let Ok(entries) = std::fs::read_dir(root.join(prefix.replace('.', "/"))) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "gneiss") {
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    names.push(if prefix.is_empty() {
                        stem.into()
                    } else {
                        format!("{prefix}.{stem}")
                    });
                }
            }
        }
    }
    unknown_name(
        import.span,
        "UNKNOWN MODULE",
        format!("module file not found: {relative}"),
        &import.module,
        names.iter().map(String::as_str),
    )
}

pub fn resolve_type(
    t: &Type,
    types: &BTreeMap<String, (TypeId, usize)>,
    vars: &BTreeMap<String, TyVarId>,
) -> Result<CoreType> {
    if let TypeKind::Fun(a, b) = &t.kind {
        return Ok(CoreType::fun(
            resolve_type(a, types, vars)?,
            resolve_type(b, types, vars)?,
        ));
    }
    let mut args = vec![];
    let mut head = t;
    while let TypeKind::App(a, b) = &head.kind {
        args.push(b.as_ref());
        head = a;
    }
    args.reverse();
    let TypeKind::Name(n) = &head.kind else {
        return Err(Diagnostic::new(
            t.span,
            "type application head must be a constructor",
        ));
    };
    let args = args
        .into_iter()
        .map(|a| resolve_type(a, types, vars))
        .collect::<Result<Vec<_>>>()?;
    if let Some(v) = vars.get(n) {
        if !args.is_empty() {
            return Err(Diagnostic::new(t.span, "type variable cannot be applied"));
        }
        return Ok(CoreType::Var(*v));
    }
    if let Some(&(id, arity)) = types.get(n) {
        if args.len() != arity {
            return Err(Diagnostic::new(
                t.span,
                format!("type {n} expects {arity} arguments"),
            ));
        }
        return Ok(CoreType::Adt(id, args));
    }
    if ["Vec", "IntMap", "Fiber", "Chan", "StrMap"].contains(&n.as_str()) {
        if args.len() != 1 {
            return Err(Diagnostic::new(
                t.span,
                "collection type expects one argument",
            ));
        }
        let a = Box::new(args[0].clone());
        return Ok(match n.as_str() {
            "Vec" => CoreType::Vec(a),
            "Fiber" => CoreType::Fiber(a),
            "Chan" => CoreType::Chan(a),
            "IntMap" => CoreType::IntMap(a),
            _ => CoreType::StrMap(a),
        });
    }
    let p = PrimType::from_name(n).ok_or_else(|| {
        unknown_name(
            head.span,
            "UNKNOWN TYPE",
            format!("unknown type or unbound type variable {n}"),
            n,
            types
                .keys()
                .chain(vars.keys())
                .map(String::as_str)
                .chain(BUILTIN_TYPE_NAMES),
        )
    })?;
    if !args.is_empty() {
        return Err(Diagnostic::new(t.span, "primitive type takes no arguments"));
    }
    Ok(CoreType::Prim(p))
}
fn record_defs(t: &TypeDecl, fields: &[String]) -> Vec<Definition> {
    let s = t.span;
    let var = |n: String| Expr {
        kind: ExprKind::Var(n),
        span: s,
    };
    let bind = |n: String| Pattern {
        kind: PatternKind::Bind(n, None),
        span: s,
    };
    let body = |e| Body {
        defs: vec![],
        exprs: vec![e],
        span: s,
    };
    let param = |n: String| Param {
        name: n,
        annotation: None,
        span: s,
    };
    let prefix = t
        .name
        .chars()
        .enumerate()
        .flat_map(|(i, c)| {
            let mut s = String::new();
            if i > 0 && c.is_ascii_uppercase() {
                s.push('-')
            }
            s.push(c.to_ascii_lowercase());
            s.chars().collect::<Vec<_>>()
        })
        .collect::<String>();
    let mut record_ty = Type {
        kind: TypeKind::Name(t.name.clone()),
        span: s,
    };
    for p in &t.params {
        record_ty = Type {
            kind: TypeKind::App(
                Box::new(record_ty),
                Box::new(Type {
                    kind: TypeKind::Name(p.clone()),
                    span: s,
                }),
            ),
            span: s,
        };
    }
    let arrow = |a: Type, b: Type| Type {
        kind: TypeKind::Fun(Box::new(a), Box::new(b)),
        span: s,
    };
    let mut defs = vec![];
    for (i, f) in fields.iter().enumerate() {
        let pattern = |getter: bool| Pattern {
            kind: PatternKind::Ctor(
                t.name.clone(),
                (0..fields.len())
                    .map(|j| {
                        if (j == i) == getter {
                            bind(format!("$field{j}"))
                        } else {
                            Pattern {
                                kind: PatternKind::Wild,
                                span: s,
                            }
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            span: s,
        };
        let get = Expr {
            kind: ExprKind::Match(
                Box::new(var("$record".into())),
                vec![Clause {
                    pattern: pattern(true),
                    body: body(var(format!("$field{i}"))),
                    span: s,
                }],
            ),
            span: s,
        };
        defs.push(Definition {
            decl_span: None,
            name: format!("{prefix}-{f}"),
            annotation: Some(arrow(record_ty.clone(), t.ctors[0].fields[i].clone())),
            value: Expr {
                kind: ExprKind::Fn(vec![param("$record".into())], body(get)),
                span: s,
            },
            span: s,
        });
        let mut ctor = var(t.name.clone());
        for j in 0..fields.len() {
            ctor = Expr {
                kind: ExprKind::App(
                    Box::new(ctor),
                    Box::new(var(if i == j {
                        "$new".into()
                    } else {
                        format!("$field{j}")
                    })),
                ),
                span: s,
            }
        }
        let set = Expr {
            kind: ExprKind::Match(
                Box::new(var("$record".into())),
                vec![Clause {
                    pattern: pattern(false),
                    body: body(ctor),
                    span: s,
                }],
            ),
            span: s,
        };
        defs.push(Definition {
            decl_span: None,
            name: format!("{prefix}-with-{f}"),
            annotation: Some(arrow(
                t.ctors[0].fields[i].clone(),
                arrow(record_ty.clone(), record_ty.clone()),
            )),
            value: Expr {
                kind: ExprKind::Fn(
                    vec![param("$new".into()), param("$record".into())],
                    body(set),
                ),
                span: s,
            },
            span: s,
        });
    }
    defs
}
/// Dependency-first SCCs. Edges point from a definition to its dependencies.
pub fn scc(graph: &[Vec<usize>]) -> Vec<Vec<usize>> {
    fn visit(v: usize, g: &[Vec<usize>], seen: &mut BTreeSet<usize>, order: &mut Vec<usize>) {
        if !seen.insert(v) {
            return;
        }
        for &w in &g[v] {
            visit(w, g, seen, order)
        }
        order.push(v)
    }
    let mut order = vec![];
    let mut seen = BTreeSet::new();
    for v in 0..graph.len() {
        visit(v, graph, &mut seen, &mut order)
    }
    let mut rev = vec![vec![]; graph.len()];
    for (v, es) in graph.iter().enumerate() {
        for &w in es {
            rev[w].push(v)
        }
    }
    seen.clear();
    let mut out = vec![];
    for &v in order.iter().rev() {
        if !seen.contains(&v) {
            let mut group = vec![];
            visit(v, &rev, &mut seen, &mut group);
            out.push(group)
        }
    }
    out.reverse();
    out
}
pub fn groups(defs: &[Definition]) -> Result<Vec<Vec<usize>>> {
    let indices: BTreeMap<_, _> = defs
        .iter()
        .enumerate()
        .map(|(i, d)| (d.name.clone(), i))
        .collect();
    if indices.len() != defs.len() {
        return Err(Diagnostic::new(defs[0].span, "duplicate definition"));
    }
    let graph: Vec<Vec<usize>> = defs
        .iter()
        .map(|d| {
            let mut names = BTreeSet::new();
            free_expr(&d.value, &BTreeSet::new(), &mut names);
            names
                .iter()
                .filter_map(|n| indices.get(n).copied())
                .collect()
        })
        .collect();
    let groups = scc(&graph);
    for group in &groups {
        if group.len() > 1 || graph[group[0]].contains(&group[0]) {
            for &i in group {
                if !matches!(defs[i].value.kind, ExprKind::Fn(..) | ExprKind::MatchFn(..)) {
                    return Err(Diagnostic::new(
                        defs[i].span,
                        format!(
                            "recursive cycle contains non-function definition {}",
                            defs[i].name
                        ),
                    ));
                }
            }
        }
    }
    Ok(groups)
}
fn pat_binders(p: &Pattern, b: &mut BTreeSet<String>) {
    match &p.kind {
        PatternKind::Bind(n, _) => {
            b.insert(n.clone());
        }
        PatternKind::Ctor(_, ps) => {
            for p in ps {
                pat_binders(p, b)
            }
        }
        _ => {}
    }
}
fn free_body(body: &Body, bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    let mut b = bound.clone();
    for d in &body.defs {
        b.insert(d.name.clone());
    }
    for d in &body.defs {
        free_expr(&d.value, &b, out)
    }
    for e in &body.exprs {
        free_expr(e, &b, out)
    }
}
fn free_expr(e: &Expr, b: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    match &e.kind {
        ExprKind::Var(n) => {
            if !b.contains(n) {
                out.insert(n.clone());
            }
        }
        ExprKind::Lit(_) => {}
        ExprKind::Vec(es) | ExprKind::Pipeline(es) => {
            for e in es {
                free_expr(e, b, out)
            }
        }
        ExprKind::App(a, c) => {
            free_expr(a, b, out);
            free_expr(c, b, out)
        }
        ExprKind::Ascribe(e, _) => free_expr(e, b, out),
        ExprKind::If(a, c, d) => {
            free_expr(a, b, out);
            free_expr(c, b, out);
            free_expr(d, b, out)
        }
        ExprKind::Fn(ps, body) => {
            let mut b = b.clone();
            for p in ps {
                b.insert(p.name.clone());
            }
            free_body(body, &b, out)
        }
        ExprKind::Let(bs, body) => {
            let mut b = b.clone();
            for (p, e) in bs {
                free_expr(e, &b, out);
                pat_binders(p, &mut b);
            }
            free_body(body, &b, out)
        }
        ExprKind::Match(e, cs) => {
            free_expr(e, b, out);
            for c in cs {
                let mut b = b.clone();
                pat_binders(&c.pattern, &mut b);
                free_body(&c.body, &b, out)
            }
        }
        ExprKind::MatchFn(cs) => {
            for c in cs {
                let mut b = b.clone();
                for p in &c.patterns {
                    pat_binders(p, &mut b)
                }
                free_body(&c.body, &b, out)
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn records_and_recursive_types() {
        let p = resolve_source(
            "(module shapes) (define-record A [b : B]) (define-type B Done (More A))",
        )
        .unwrap();
        let m = &p.modules[0];
        assert!(m.values.contains_key("a-with-b"));
        assert_eq!(p.types.len(), prims::prelude_types().len() + 2);
        let a = m.types["A"].0;
        let b = m.types["B"].0;
        let a_decl = p.types.iter().find(|t| t.id == a).unwrap();
        assert_eq!(a_decl.ctors[0].fields, vec![CoreType::Adt(b, vec![])]);
        let b_decl = p.types.iter().find(|t| t.id == b).unwrap();
        assert_eq!(b_decl.ctors[1].fields, vec![CoreType::Adt(a, vec![])]);
    }
    #[test]
    fn revision_hashes_cover_recursive_group() {
        let make = |field| {
            resolve_source(&format!(
                "(module t) (define-type A (A B)) (define-record B [{field} : A])"
            ))
            .unwrap()
        };
        let p = make("x");
        let q = make("y");
        assert_ne!(p.modules[0].types["A"].0, q.modules[0].types["A"].0);
        assert_ne!(p.modules[0].types["B"].0, q.modules[0].types["B"].0);
        let r =
            resolve_source("; comment\n(module t) (define-type A (A B)) (define-record B [x : A])")
                .unwrap();
        assert_eq!(p.modules[0].types, r.modules[0].types);
    }
    #[test]
    fn dependency_order_and_value_cycles() {
        let p = resolve_source("(module test) (define a (+ b 1)) (define b 2)").unwrap();
        assert_eq!(groups(&p.modules[0].defs).unwrap(), vec![vec![1], vec![0]]);
        let source = "(module test) (define a b) (define b a)";
        let error = resolve_source(source).unwrap_err();
        assert!(error
            .message
            .starts_with("recursive cycle contains non-function definition "));
        let name = error.message.rsplit(' ').next().unwrap();
        let fragment = if name == "a" {
            "(define a b)"
        } else {
            "(define b a)"
        };
        let start = source.find(fragment).unwrap();
        assert_eq!(error.span, Span::new(0, start, start + fragment.len()));
        assert!(resolve_source("(module test) (define (a x) (b x)) (define (b x) (a x))").is_ok());
    }
    #[test]
    fn records_reject_collisions() {
        for (source, message, fragment) in [
            (
                "(define-record A [x : Int] [x : Int])",
                "duplicate record field",
                "(define-record A [x : Int] [x : Int])",
            ),
            (
                "(define-record A [x : Int]) (define a-x 1)",
                "duplicate definition a-x",
                "(define-record A [x : Int])",
            ),
            (
                "(define-type (Box a) (Box b))",
                "unknown type or unbound type variable b",
                "b",
            ),
        ] {
            let source = format!("(module test) {source}");
            let error = resolve_source(&source).unwrap_err();
            assert_eq!(error.message, message, "{source}");
            let start = source.rfind(fragment).unwrap();
            assert_eq!(
                error.span,
                Span::new(0, start, start + fragment.len()),
                "{source}"
            );
        }
    }
    struct TestDir(PathBuf);
    impl TestDir {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "gneiss-resolve-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn write(&self, path: &str, source: &str) -> PathBuf {
            let path = self.0.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, source).unwrap();
            path
        }
    }
    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn selective_record_import_exports_bundle_only() {
        let dir = TestDir::new();
        dir.write(
            "a/b.gneiss",
            "(module a.b) (export Span) (define-record Span [start : Int]) (define hidden 0)",
        );
        let entry = dir.write(
            "entry.gneiss",
            "(module entry) (import a.b [Span]) (define (main args) (span-start (Span 1)))",
        );
        let p = load(&entry).unwrap();
        assert_eq!(
            p.modules
                .iter()
                .map(|m| m.name.as_str())
                .collect::<Vec<_>>(),
            ["a.b", "entry"]
        );
        let m = p.modules.iter().find(|m| m.name == "entry").unwrap();
        for name in ["Span", "span-start", "span-with-start"] {
            assert!(m.values.contains_key(name), "missing {name}");
        }
        assert!(m.types.contains_key("Span"));
        assert!(!m.values.contains_key("hidden"));
    }
    #[test]
    fn external_type_layout_changes_dependent_identity() {
        let dir = TestDir::new();
        dir.write(
            "a/b.gneiss",
            "(module a.b) (define-record Span [start : Int])",
        );
        let entry = dir.write(
            "entry.gneiss",
            "(module entry) (import a.b [Span]) (define-record Wrap [span : Span])",
        );
        let before = load(&entry)
            .unwrap()
            .modules
            .iter()
            .find(|m| m.name == "entry")
            .unwrap()
            .types["Wrap"]
            .0;
        dir.write(
            "a/b.gneiss",
            "(module a.b) (define-record Span [start : String])",
        );
        let after = load(&entry)
            .unwrap()
            .modules
            .iter()
            .find(|m| m.name == "entry")
            .unwrap()
            .types["Wrap"]
            .0;
        assert_ne!(before, after);
    }
    #[test]
    fn qualified_import_preserves_full_module_path() {
        let dir = TestDir::new();
        dir.write(
            "a/b.gneiss",
            "(module a.b) (define-record Span [start : Int])",
        );
        let entry = dir.write(
            "entry.gneiss",
            "(module entry) (import a.b) (define x (a.b.Span 1))",
        );
        let p = load(&entry).unwrap();
        let m = p.modules.iter().find(|m| m.name == "entry").unwrap();
        assert!(m.values.contains_key("a.b.Span"));
        assert!(m.types.contains_key("a.b.Span"));
        assert!(!m.values.contains_key("Span"));
    }
    #[test]
    fn aliased_import_uses_alias_only() {
        let dir = TestDir::new();
        dir.write(
            "a/b.gneiss",
            "(module a.b) (define-record Span [start : Int])",
        );
        let entry = dir.write(
            "entry.gneiss",
            "(module entry) (import a.b as b) (define x (b.span-start (b.Span 1)))",
        );
        let p = load(&entry).unwrap();
        let m = p.modules.iter().find(|m| m.name == "entry").unwrap();
        assert!(m.values.contains_key("b.Span"));
        assert!(m.values.contains_key("b.span-start"));
        assert!(m.types.contains_key("b.Span"));
        assert!(!m.values.contains_key("a.b.Span"));
    }
    #[test]
    fn module_import_cycle_reports_import_span() {
        let dir = TestDir::new();
        let sub = "(module a.b) (import entry) (define x 0)";
        dir.write("a/b.gneiss", sub);
        let entry = dir.write("entry.gneiss", "(module entry) (import a.b) (define x 0)");
        let error = load(&entry).unwrap_err();
        assert_eq!(error.message, "module import cycle through entry");
        let start = sub.find("(import entry)").unwrap();
        assert_eq!(
            error.span,
            Span::new(1, start, start + "(import entry)".len())
        );
    }
}
