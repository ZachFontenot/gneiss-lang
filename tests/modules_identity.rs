//! Internal allocation tests: serialization, SCC ordering and injected collisions.
//! Surface module semantics belong to modules_slice2 and modules_slice3.
use gneiss::{
    core::{ir::DefId, verify},
    resolve,
    types::infer,
    vm::{bytecode::Program, compile, heap::Object, vm::Vm},
};
use std::{
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::Instant,
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-module-identity-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn program() -> &'static Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let start = Instant::now();
        let temp = Temp::new();
        let path = temp.0.join("test.gneiss");
        fs::write(
            &path,
            r#"(module test)
(import gneiss.compiler.module_identity as m)
(import gneiss.compiler.module_sig as signatures)
(import gneiss.compiler.modules as modules)
(import gneiss.compiler.ast as ast)
(import gneiss.compiler.core as c)
(import gneiss.compiler.diag as d)
(import gneiss.span as span)
(import gneiss.str as str)
(import gneiss.vec as vec)
(define location (span.Span 0 0 0))
(define int-type (ast.Type (ast.TypeName "Int") location))
(define (component-name index) (str-concat "T" (int->str index)))
(define (head index) (ast.TypeHead (component-name index) [] location))
(define (cost kind count)
  (let [names (vec-from-fn count component-name)
        items (vec-from-fn count (fn [index]
          (ast.SigType (ast.TypeComponent (head index) None location))))]
    (match kind
      ["aliases"
        (let [aliases (vec.fold-indexed (fn [aliases index name]
                (str-map-insert name (ast.TypeComponent (head index)
                  (Some (if (int= (+ index 1) count) int-type
                    (ast.Type (ast.TypeName (component-name (+ index 1))) location))) location) aliases))
                str-map-empty names)]
          (match (signatures.normalize-aliases aliases names)
            [(Err error) (panic (span.diagnostic-message error))]
            [(Ok aliases) (str-map-len aliases)]))]
      ["refinements"
        (match (signatures.normalize str-map-empty
          (ast.SigExpr (ast.SigWhere (ast.SigExpr (ast.SigBody items) location)
            (vec-from-fn count (fn [index] (ast.Refinement (head index) int-type)))) location))
          [(Err error) (panic (span.diagnostic-message error))]
          [(Ok items) (vec-len items)])]
      ["empty-structures"
        (define (nested index child)
          (if (int= index count) child
            (let [location (span.Span 0 (* index 10) (+ (* index 10) 9))
                  items (match child [None []] [(Some child) [(ast.StructNested child)]])]
              (nested (+ index 1) (Some (ast.StructDef (str-concat "N" (int->str index)) None (ast.StructBody items) location))))))
        (match (nested 0 None)
          [None 0]
          [(Some outer)
            (let [source (ast.Module "test" [] None [] [] location [(ast.TopStruct outer)])]
              (match (modules.elaborate source modules.empty-environment "" str-map-empty str-map-empty)
                [(Err error) (panic (span.diagnostic-message error))]
                [(Ok output)
                  (if (and (int= (vec-len (ast.module-defs (modules.output-source output))) 0)
                        (int= (vec-len (ast.module-types (modules.output-source output))) 0))
                    count (panic "empty structures emitted declarations"))]))])]
      ["dependencies"
        (define (nested index child)
          (if (int= index count) child
            (let [location (span.Span 0 (* index 10) (+ (* index 10) 9))
                  equation (ast.Type (ast.TypeName "Base.T") location)
                  alias (ast.StructAlias (ast.TypeComponent
                          (ast.TypeHead "T" [] location) (Some equation) location))
                  items (match child [None [alias]] [(Some child) [alias (ast.StructNested child)]])]
              (nested (+ index 1) (Some (ast.StructDef (str-concat "N" (int->str index)) None (ast.StructBody items) location))))))
        (match (nested 0 None)
          [None 0]
          [(Some outer)
            (let [base (ast.StructDef "Base" None (ast.StructBody []) (span.Span 0 (+ (* count 10) 10) (+ (* count 10) 11)))
                  source (ast.Module "test" [] None [] [] location [(ast.TopStruct base) (ast.TopStruct outer)])
                  cache (modules.reference-cache source)]
              (match (int-map-get (span.span-start (ast.struct-def-span outer)) cache)
                [None 0] [(Some references) (vec-len references)]))])]
      [_
        (define (nested index items)
          (if (int= index count) items
            (nested (+ index 1) [(ast.SigStruct "Inner" (ast.SigExpr (ast.SigBody items) location) location)])))
        (let [items (nested 0 [(ast.SigType (ast.TypeComponent (head 0) None location))])]
          (match (signatures.match-signature items items location)
            [(Err error) (panic (span.diagnostic-message error))]
            [(Ok _) count]))])))
(define owner (m.Root "app.ordered" "IntMap"))
(define a-key (m.qualified-type owner "A"))
(define b-key (m.qualified-type owner "B"))
(define functor (m.Root "app.ordered" "MakeMap"))
(define int-ord (m.Root "app.ordered" "IntOrd"))
(define rev-ord (m.Root "app.ordered" "RevIntOrd"))
(define instance (m.Apply functor [int-ord rev-ord]))
(define swapped (m.Apply functor [rev-ord int-ord]))
(define first (span.Span 37 11 12))
(define second (span.Span 37 29 30))
(define a (m.NominalDecl owner "A" 1 None
  [(Pair "Empty" []) (Pair "Node" [(c.TyVar 0) (c.TyAdt b-key [(c.TyVar 0)])])] first))
(define b (m.NominalDecl owner "B" 1 (Some ["value"])
  [(Pair "B" [(c.TyAdt a-key [(c.TyVar 0)])])] second))
(define (allocation-text declarations)
  (match (m.allocate m.empty-registry str-map-empty declarations)
    [(Err error) (d.rich-diagnostic-message error)]
    [(Ok result) (str.join "\n" (vec-map (fn [entry]
      (let [(Pair id origin) entry] (str-concat id (str-concat " " (m.origin-key origin)))))
      (str-map-entries (m.registry-entries (m.allocation-registry result)))))]))
(define (location-text location)
  (str.join ":" [(int->str (span.span-file-id location))
    (int->str (span.span-start location)) (int->str (span.span-end location))]))
(define (test name)
  (match name
    ["root" (m.encode-path owner)]
    ["member" (m.encode-path (m.Member owner "Inner"))]
    ["utf8" (m.encode-path (m.Root "é" "λ"))]
    ["apply" (m.encode-path (m.Apply (m.Root "app.ordered" "MakeMap")
      [owner (m.Member owner "Inner")]))]
    ["instance-prefix" (m.instance-prefix instance)]
    ["instance-value" (m.instance-def-id instance "singleton")]
    ["nested-instance-value" (m.instance-def-id (m.Member instance "Inner") "value")]
    ["utf8-instance-value" (m.instance-def-id
      (m.Apply (m.Root "é" "F") [(m.Root "λ" "A")]) "value")]
    ["instance-display" (m.display-path (m.Member instance "Inner"))]
    ["instance-owner"
      (if (and (m.instance-owner? instance)
            (and (m.instance-owner? (m.Member instance "Inner"))
              (not (m.instance-owner? (m.Member owner "Inner"))))) "ok" "wrong owner")]
    ["instance-allocation"
      (allocation-text [(m.NominalDecl instance "Map" 0 None [] first)])]
    ["swapped-allocation"
      (allocation-text [(m.NominalDecl swapped "Map" 0 None [] first)])]
    ["apply-collision"
      (match (m.allocate-with (fn [_] "8000000000000000") m.empty-registry str-map-empty
          [(m.NominalDecl instance "Map" 0 None [] first)
           (m.NominalDecl swapped "Map" 0 None [] second)])
        [(Ok _) "unexpected publication"]
        [(Err error) (str.join "\n" [(d.rich-diagnostic-message error)
          (location-text (d.rich-diagnostic-span error))
          (str.join "," (vec-map (fn [note] (location-text (d.secondary-span-span note)))
            (d.rich-diagnostic-notes error)))])])]
    ["field" (m.encode-field (str-map-insert a-key 2 str-map-empty) str-map-empty
      (c.TyFun (c.TyIntMap (c.TyVar 0))
        (c.TyAdt a-key [(c.TyAdt "0123456789abcdef" [(c.TyVec (c.TyPrim c.PrimInt))])])))]
    ["scc" (allocation-text [a b])]
    ["reversed" (allocation-text [b a])]
    ["record-change" (allocation-text [a (m.nominal-decl-with-record-fields (Some ["renamed"]) b)])]
    ["constructor-change" (allocation-text [(m.nominal-decl-with-constructors
      (vec.rev (m.nominal-decl-constructors a)) a) b])]
    ["dependency" (allocation-text [a (m.nominal-decl-with-constructors
      [(Pair "B" [(c.TyPrim c.PrimInt)])] b)])]
    ["collision"
      (match (m.allocate-with (fn [_] "8000000000000000") m.empty-registry str-map-empty [a b])
        [(Ok _) "unexpected publication"]
        [(Err error) (str.join "\n" [(d.rich-diagnostic-message error)
          (location-text (d.rich-diagnostic-span error))
          (str.join "," (vec-map (fn [note] (location-text (d.secondary-span-span note)))
            (d.rich-diagnostic-notes error)))])])]
    ["legacy-collision"
      (match (m.register-key "8000000000000000" "legacy-key" first m.empty-registry)
        [(Err _) "unexpected first collision"]
        [(Ok registry)
          (match (m.register-key "8000000000000000" "new-key" second registry)
            [(Ok _) "unexpected publication"]
            [(Err error) (str.join "\n" [(d.rich-diagnostic-message error)
              (location-text (d.rich-diagnostic-span error))])])])]
    ["same-key"
      (match (m.register-key "8000000000000000" "legacy-key" first m.empty-registry)
        [(Err _) "unexpected first collision"]
        [(Ok registry)
          (match (m.register-key "8000000000000000" "legacy-key" second registry)
            [(Ok _) "same key accepted"]
            [(Err _) "unexpected repeated collision"])])]
    [_ "unknown"]))
"#,
        )
        .unwrap();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let resolved = resolve::load_with_roots(
            &path,
            &[
                root.join("compiler"),
                root.join("tools"),
                root.join("stdlib"),
            ],
        )
        .unwrap();
        let core = infer::infer(&resolved).unwrap();
        verify::verify(&core).unwrap();
        let program = compile::compile(&core).unwrap();
        eprintln!("module identity seed compilation: {:?}", start.elapsed());
        program
    })
}
fn run(name: &str) -> String {
    let mut vm = Vm::new(program().clone());
    vm.initialize().unwrap();
    let function = vm.global(&DefId("test.test".into())).unwrap();
    let input = vm.string(name);
    let start = Instant::now();
    let result = vm.call(function, input).unwrap();
    eprintln!("module identity {name}: {:?}", start.elapsed());
    let gneiss::vm::heap::Value::Heap(id) = result else {
        panic!("{result:?}")
    };
    let Object::String(text) = vm.heap.get(id) else {
        panic!("expected string")
    };
    text.clone()
}
fn s(value: &str) -> String {
    format!("{}:{value}", value.len())
}
fn hash(value: &str) -> String {
    let mut result = 14_695_981_039_346_656_037u64;
    for byte in value.bytes() {
        result = (result ^ u64::from(byte)).wrapping_mul(1_099_511_628_211);
    }
    format!("{:016x}", result | (1 << 63))
}
#[test]
fn canonical_paths_and_normalized_fields_use_exact_contract_bytes() {
    let root = "R11:app.ordered6:IntMap";
    assert_eq!(run("root"), root);
    assert_eq!(run("member"), format!("M{root}5:Inner"));
    assert_eq!(run("utf8"), "R2:é2:λ");
    assert_eq!(
        run("apply"),
        format!("AR11:app.ordered7:MakeMap2[{root}M{root}5:Inner]")
    );
    assert_eq!(
        run("field"),
        "fb6:IntMap1[v0;]r2;1[d0123456789abcdef1[b3:Vec1[b3:Int0[]]]]"
    );
}
#[test]
fn applicative_def_ids_encode_full_canonical_owners_losslessly() {
    fn prefix(encoded: &str) -> String {
        let hex: String = encoded.bytes().map(|byte| format!("{byte:02x}")).collect();
        format!("@static-module/{hex}")
    }
    let encoded = "AR11:app.ordered7:MakeMap2[R11:app.ordered6:IntOrdR11:app.ordered9:RevIntOrd]";
    assert_eq!(run("instance-prefix"), prefix(encoded));
    assert_eq!(
        run("instance-value"),
        format!("{}.singleton", prefix(encoded))
    );
    assert_eq!(
        run("nested-instance-value"),
        format!("{}.value", prefix(&format!("M{encoded}5:Inner")))
    );
    assert_eq!(
        run("utf8-instance-value"),
        format!("{}.value", prefix("AR2:é1:F1[R2:λ1:A]"))
    );
    assert_eq!(
        run("instance-display"),
        "app.ordered.MakeMap(app.ordered.IntOrd,app.ordered.RevIntOrd).Inner"
    );
    assert_eq!(run("instance-owner"), "ok");
    let original = run("instance-allocation");
    let swapped = run("swapped-allocation");
    assert_ne!(
        original.split_once(' ').unwrap().0,
        swapped.split_once(' ').unwrap().0
    );
}
#[test]
fn scc_allocation_is_sorted_versioned_and_layout_sensitive() {
    let owner = "R11:app.ordered6:IntMap";
    let a = format!("{}{}", s(owner), s("A"));
    let b = format!("{}{}", s(owner), s("B"));
    let layout =
        format!("2[{a}1;n2[5:Empty0[]4:Node2[v0;r1;1[v0;]]]{b}1;y1[5:value]1[1:B1[r0;1[v0;]]]]");
    let mut expected: Vec<_> = [&a, &b]
        .iter()
        .map(|name| {
            let key = format!("gneiss.static-modules.type.v1:{layout}{name}");
            format!("{} {key}", hash(&key))
        })
        .collect();
    expected.sort();
    assert_eq!(run("scc"), expected.join("\n"));
    assert_eq!(run("reversed"), expected.join("\n"));
    let original_ids: Vec<_> = expected.iter().map(|line| &line[..16]).collect();
    for case in ["record-change", "constructor-change"] {
        let changed = run(case);
        for line in changed.lines() {
            assert!(!original_ids.contains(&&line[..16]), "{case}: {line}");
        }
    }
    let b_key = format!("gneiss.static-modules.type.v1:1[{b}1;y1[5:value]1[1:B1[b3:Int0[]]]]{b}");
    let b_id = hash(&b_key);
    let a_key =
        format!("gneiss.static-modules.type.v1:1[{a}1;n2[5:Empty0[]4:Node2[v0;d{b_id}1[v0;]]]]{a}");
    let mut dependency = [
        format!("{} {a_key}", hash(&a_key)),
        format!("{b_id} {b_key}"),
    ];
    dependency.sort();
    assert_eq!(run("dependency"), dependency.join("\n"));
}
#[test]
fn m_n22_injected_collision_rejects_later_allocation_with_exact_span() {
    assert_eq!(
        run("collision"),
        "nominal TypeId collision\n37:29:30\n37:29:30,37:11:12"
    );
    assert_eq!(
        run("legacy-collision"),
        "nominal TypeId collision\n37:29:30"
    );
    assert_eq!(run("same-key"), "same key accepted");
    assert_eq!(
        run("apply-collision"),
        "nominal TypeId collision\n37:29:30\n37:29:30,37:11:12"
    );
}

#[test]
fn signature_work_scales_with_components_instead_of_repeated_subtrees() {
    fn measured(kind: &str, count: i64) -> u64 {
        let mut vm = Vm::new(program().clone());
        vm.initialize().unwrap();
        let function = vm.global(&DefId("test.cost".into())).unwrap();
        let argument = vm.string(kind);
        let function = vm.call(function, argument).unwrap();
        let budget = 100_000_000;
        vm.fuel = Some(budget);
        let start = Instant::now();
        let result = vm
            .call(function, gneiss::vm::heap::Value::Int(count))
            .unwrap();
        assert_eq!(result, gneiss::vm::heap::Value::Int(count));
        let consumed = budget - vm.fuel.unwrap();
        eprintln!(
            "signature {kind} n={count}: {consumed} instructions, {:?}",
            start.elapsed()
        );
        consumed
    }
    for kind in [
        "aliases",
        "refinements",
        "nested",
        "dependencies",
        "empty-structures",
    ] {
        let small = measured(kind, 32);
        let large = measured(kind, 128);
        assert!(
            large <= small * 6,
            "{kind} repeated work: {small} -> {large}"
        );
    }
}
