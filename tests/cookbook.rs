//! Cookbook execution and shipped documentation share one self-hosted compilation.
use gneiss::{
    core::ir::{CoreProgram, DefId, DepRef, TypeScheme},
    diag::Result,
    live::{
        CompiledProject, EvalRequest, Frontend, LiveSession, PartialAnalysis, SelfHostedFrontend,
    },
    project::Sysroot,
    resolve::ValueRef,
    vm::{compile, vm::Vm},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
    rc::Rc,
    time::Instant,
};

const MODULES: &[&str] = &[
    "bytes", "char", "clock", "flow", "fs", "heap", "http", "int-map", "int-set", "int", "list",
    "macros", "map", "net", "option", "ord", "pair", "parse", "queue", "result", "set", "str-map",
    "str-set", "str", "vec",
];

const DOC_SYMBOLS: &[(&str, &str)] = &[
    ("str", "len"),
    ("str", "char-len"),
    ("str", "StrBuilder"),
    ("vec", "fold-indexed"),
    ("bytes", "u32-be"),
    ("flow", "read-text"),
    ("fs", "read-text"),
    ("net", "connect"),
    ("http", "write-get"),
    ("char", "to-lower"),
    ("clock", "measure"),
    ("heap", "pop"),
    ("map", "insert-with"),
    ("int", "band"),
    ("int-map", "get"),
    ("int-set", "contains?"),
    ("list", "foldl"),
    ("option", "and-then"),
    ("ord", "Ordering"),
    ("pair", "both"),
    ("parse", "parse-string"),
    ("queue", "pop"),
    ("result", "map"),
    ("set", "union"),
    ("str-map", "get"),
    ("str-set", "contains?"),
];

// An immutable frontend fixture reuses real self-hosted Core and source metadata.
// Publish just the queried exports and their transitive dependencies: publishing
// the entire parser currently rejects peek-char's panic-reachable initializer.
// This subset still crosses the normal verifier and live purity checks.
struct DocumentationProject(CompiledProject);
impl Frontend for DocumentationProject {
    fn compile_project(&self, _: &BTreeMap<String, String>) -> Result<CompiledProject> {
        Ok(self.0.clone())
    }
    fn compile_eval(&self, _: &EvalRequest<'_>) -> Result<CoreProgram> {
        unreachable!("documentation fixture is read-only")
    }
    fn recover_project(
        &self,
        _: &BTreeMap<String, String>,
        _: &BTreeMap<DefId, TypeScheme>,
    ) -> PartialAnalysis {
        unreachable!("verified documentation subset must publish")
    }
}

fn documentation_project(mut project: CompiledProject) -> CompiledProject {
    let defs: BTreeMap<_, _> = project.core.defs.iter().map(|def| (&def.id, def)).collect();
    let mut pending: Vec<_> = DOC_SYMBOLS
        .iter()
        .map(|(module, name)| DefId(format!("gneiss.{module}.{name}")))
        .filter(|id| defs.contains_key(id))
        .collect();
    let mut retained = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if retained.insert(id.clone()) {
            pending.extend(defs[&id].deps.iter().filter_map(|dep| match dep {
                DepRef::Def { id, .. } => Some(id.clone()),
                DepRef::Type { .. } => None,
            }));
        }
    }
    project.core.defs.retain(|def| retained.contains(&def.id));
    for module in project.modules.values_mut() {
        module.values.retain(|_, value| match value {
            ValueRef::Global(id) => retained.contains(id),
            _ => true,
        });
    }
    project
}

// Cold debug measurements: about 1.9 s frontend bootstrap + 5.7 s shared
// self-hosted compilation; each recipe executes in under 1 ms. This exceeds
// the review budget despite compiling once. Compiler startup/metadata work is
// outside this documentation slice; keep the cost visible rather than skipping
// self-hosted compilation or weakening recipe/output coverage.
#[test]
fn cookbook_runs_and_stdlib_docs_reach_live_queries() {
    let started = Instant::now();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let frontend = SelfHostedFrontend::new(
        &Sysroot {
            stdlib: root.join("stdlib"),
            tools: Some(root.join("tools")),
            compiler: Some(root.join("compiler")),
        },
        true,
    )
    .unwrap();
    eprintln!("cookbook frontend setup: {:?}", started.elapsed());
    let mut sources = BTreeMap::new();
    for module in MODULES {
        let path = root.join(format!("stdlib/gneiss/{module}.gneiss"));
        let source = fs::read_to_string(&path).unwrap();
        let docs = gneiss::live::splice::docs(0, &source).unwrap();
        // These modules use flat export lists; this also covers macro exports
        // whose syntax is intentionally beyond the frozen Stage 0 reader.
        let exports = source
            .split_once("(export")
            .unwrap()
            .1
            .split_once(')')
            .unwrap()
            .0;
        for name in exports.split_whitespace() {
            let doc = docs
                .get(name)
                .unwrap_or_else(|| panic!("missing {module}.{name} docs"));
            assert!(doc.contains("Example: ("), "{module}.{name}: {doc}");
        }
        sources.insert(path.to_str().unwrap().to_owned(), source);
    }
    let expected = BTreeMap::from([
        ("flows", "hello λ\n"),
        ("prelude_pipelines", "40\n3\n30\noutside\nall odd\nhas even\n2\n9\n13\n"),
        ("text_and_bytes", "8\n3\nλ\na:É:b\na / b / c\nhello λ\n7\n2\n0007000000024869\nSGk=\nHi\n"),
        ("containers", "2\n42\nplan,read,write\nplan:2\nblue,red\nfirst:1\n"),
        ("parsing", "2\n6\nabd\nline 1, col 3: expected \"c\"\nline 2, col 1: expected at least one matching character (in count)\n"),
    ]);
    let mut recipes = Vec::new();
    for entry in fs::read_dir(root.join("examples/cookbook")).unwrap() {
        let path = entry.unwrap().path();
        if path
            .extension()
            .is_some_and(|extension| extension == "gneiss")
        {
            let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
            assert!(
                expected.contains_key(name.as_str()),
                "missing expected output for {name}"
            );
            sources.insert(
                path.to_str().unwrap().to_owned(),
                fs::read_to_string(&path).unwrap(),
            );
            recipes.push(name);
        }
    }
    recipes.sort();
    assert_eq!(recipes.len(), expected.len(), "cookbook inventory changed");
    let compilation = Instant::now();
    let project = frontend.compile_project(&sources).unwrap();
    let mut vm = Vm::new(compile::compile(&project.core).unwrap());
    eprintln!("cookbook shared compilation: {:?}", compilation.elapsed());
    for recipe in recipes {
        let execution = Instant::now();
        vm.stdout.clear();
        vm.stderr.clear();
        assert_eq!(
            vm.run(&DefId(format!("cookbook.{recipe}.main")), &[])
                .unwrap(),
            0,
            "{recipe}"
        );
        assert_eq!(vm.stdout, expected[recipe.as_str()], "{recipe}");
        assert!(vm.stderr.is_empty(), "{recipe}: {}", vm.stderr);
        eprintln!("cookbook {recipe} execution: {:?}", execution.elapsed());
    }
    let live = LiveSession::from_sources_with_frontend(
        sources,
        Rc::new(DocumentationProject(documentation_project(project))),
    )
    .unwrap();
    for &(module, name) in DOC_SYMBOLS {
        let info = live
            .describe_symbol(&format!("gneiss.{module}"), name)
            .unwrap();
        let doc = info
            .doc
            .unwrap_or_else(|| panic!("missing docs: {module}.{name}"));
        assert!(doc.lines().count() >= 2, "{module}.{name}: {doc}");
        assert!(doc.contains("Example: ("), "{module}.{name}: {doc}");
    }
    // Qualified lookup follows the same import path used by editor documentation queries.
    for (module, name) in [
        ("cookbook.text_and_bytes", "str.len"),
        ("cookbook.text_and_bytes", "bytes.u32-be"),
        ("cookbook.flows", "flow.read-text"),
        ("cookbook.parsing", "p.parse-string"),
        ("cookbook.containers", "heap.pop"),
    ] {
        assert!(live
            .describe_symbol(module, name)
            .unwrap()
            .doc
            .unwrap()
            .contains("Example:"));
    }
    eprintln!("cookbook total: {:?}", started.elapsed());
}
