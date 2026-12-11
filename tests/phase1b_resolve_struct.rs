//! Phase 1b Wave 1B: compiler-known ambient instances and lexical resolve-struct.
//! Surface derivation belongs to Wave 2; these tests exercise the exported APIs
//! through the bytecode VM like `modules_identity`.
use gneiss::{
    core::{ir::DefId, verify},
    resolve,
    types::infer,
    vm::{bytecode::Program, compile, heap::Value, vm::Vm},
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
            "gneiss-phase1b-resolve-struct-{}-{}",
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
(import gneiss.compiler.builtin_instances as builtin)
(import gneiss.compiler.resolve_struct as resolve)
(import gneiss.compiler.core as c)
(import gneiss.compiler.diag as diag)
(import gneiss.span as span)
(import gneiss.str as str)
(import gneiss.vec as vec)
(import gneiss.list as list)
(define location (span.Span 0 10 20))
(define int-ty (c.TyPrim c.PrimInt))
(define bool-ty (c.TyPrim c.PrimBool))
(define char-ty (c.TyPrim c.PrimChar))
(define string-ty (c.TyPrim c.PrimString))
(define unit-ty (c.TyPrim c.PrimUnit))
(define ambient resolve.ambient-candidates)
(define (with-candidates extra)
  (vec.from-list (list.append (vec.to-list ambient) (vec.to-list extra))))
(define (outcome-string outcome)
  (match outcome
    [(resolve.ResolveOk resolved) (resolve.resolved-struct->string resolved)]
    [_ (diag.rich-diagnostic-message (resolve.resolve-outcome->diagnostic outcome))]))
(define (outcome-path outcome)
  (match outcome
    [(resolve.ResolveOk resolved)
      (resolve.resolved-struct-canonical-path resolved)]
    [_ "error"]))
(define (location-text location)
  (str.join ":" [(int->str (span.span-file-id location))
    (int->str (span.span-start location))
    (int->str (span.span-end location))]))
(define (outcome-spans outcome)
  (let [diagnostic (resolve.resolve-outcome->diagnostic outcome)]
    (str.join ";" (vec.from-list
      (list.Cons
        (location-text (diag.rich-diagnostic-span diagnostic))
        (vec.to-list (vec-map
          (fn [note] (location-text (diag.secondary-span-span note)))
          (diag.rich-diagnostic-notes diagnostic))))))))
(define (outcome-notes outcome)
  (let [diagnostic (resolve.resolve-outcome->diagnostic outcome)]
    (str.join "|" (vec-map
      (fn [note]
        (str.join " " [(diag.secondary-span-label note)
          (location-text (diag.secondary-span-span note))]))
      (diag.rich-diagnostic-notes diagnostic)))))
(define (resolve-with sig target extra)
  (resolve.resolve-struct 16 (with-candidates extra) sig target location))
(define tree-ord
  (resolve.functor-candidate "TreeOrd" "app.TreeOrd" "Ord" 1 location "Tree"
    ["Ord"] (c.TyAdt "Tree" [(c.TyVar 0)]) false))
(define a-struct
  (resolve.struct-candidate "A" "app.A" "Ord" 1 location (c.TyVar 0) false))
(define rev-int-ord
  (resolve.struct-candidate "RevIntOrd" "app.RevIntOrd" "Ord" 1
    (span.Span 0 31 41) int-ty false))
(define user-int-ord
  (resolve.struct-candidate "IntOrd" "app.IntOrd" "Ord" 1
    (span.Span 0 51 61) int-ty false))
(define loop-ord
  (resolve.functor-candidate "LoopOrd" "app.LoopOrd" "Ord" 1 location "Loop"
    ["Ord"] (c.TyAdt "Loop" [(c.TyVar 0)]) false))
(define opaque-widget
  (resolve.struct-candidate "OpaqueWidget" "app.OpaqueWidget" "Eq" 1
    location widget true))
(define (nest count ty)
  (if (int= count 0)
    ty
    (nest (- count 1) (c.TyAdt "Loop" [ty]))))
(define option-int (c.TyAdt "Option" [int-ty]))
(define result-string-int (c.TyAdt "Result" [string-ty int-ty]))
(define pair-int-bool (c.TyAdt "Pair" [int-ty bool-ty]))
(define vec-int (c.TyVec int-ty))
(define nested
  (c.TyVec (c.TyAdt "Option"
    [(c.TyAdt "Result" [string-ty (c.TyAdt "Pair" [int-ty bool-ty])])])))
(define tree-pair (c.TyAdt "Tree" [(c.TyAdt "Pair" [int-ty string-ty])]))
(define tree-rigid (c.TyAdt "Tree" [(c.TyVar 0)]))
(define widget (c.TyAdt "Widget" []))
(define primitive-instances
  (str.join "," [(outcome-string (resolve-with "Eq" int-ty []))
    (outcome-string (resolve-with "Ord" int-ty []))
    (outcome-string (resolve-with "Show" int-ty []))
    (outcome-string (resolve-with "Eq" bool-ty []))
    (outcome-string (resolve-with "Ord" bool-ty []))
    (outcome-string (resolve-with "Show" bool-ty []))
    (outcome-string (resolve-with "Eq" char-ty []))
    (outcome-string (resolve-with "Ord" char-ty []))
    (outcome-string (resolve-with "Show" char-ty []))
    (outcome-string (resolve-with "Eq" string-ty []))
    (outcome-string (resolve-with "Ord" string-ty []))
    (outcome-string (resolve-with "Show" string-ty []))
    (outcome-string (resolve-with "Eq" unit-ty []))
    (outcome-string (resolve-with "Ord" unit-ty []))
    (outcome-string (resolve-with "Show" unit-ty []))]))
(define container-instances
  (str.join "," [(outcome-string (resolve-with "Eq" option-int []))
    (outcome-string (resolve-with "Ord" option-int []))
    (outcome-string (resolve-with "Show" option-int []))
    (outcome-string (resolve-with "Eq" result-string-int []))
    (outcome-string (resolve-with "Ord" result-string-int []))
    (outcome-string (resolve-with "Show" result-string-int []))
    (outcome-string (resolve-with "Eq" pair-int-bool []))
    (outcome-string (resolve-with "Ord" pair-int-bool []))
    (outcome-string (resolve-with "Show" pair-int-bool []))
    (outcome-string (resolve-with "Eq" vec-int []))
    (outcome-string (resolve-with "Ord" vec-int []))
    (outcome-string (resolve-with "Show" vec-int []))]))
(define (unrelated count)
  (vec-from-fn count
    (fn [index]
      (let [name (str-concat "Unrelated" (int->str index))]
        (resolve.struct-candidate name (str-concat "app." name) "Ord" 1
          location (c.TyAdt name []) false)))))
(define (cost count)
  (match (resolve.resolve-struct
           16
           (vec.from-list
             (list.append (vec.to-list ambient) (vec.to-list (unrelated count))))
           "Ord"
           int-ty
           location)
    [(resolve.ResolveOk _) count]
    [_ (- 0 1)]))
(define (test name)
  (match name
    ["el-p4" (outcome-string (resolve-with "Ord" tree-pair [tree-ord]))]
    ["primitives" primitive-instances]
    ["containers" container-instances]
    ["nested" (outcome-string (resolve-with "Show" nested []))]
    ["rigid" (outcome-string (resolve-with "Ord" tree-rigid [tree-ord a-struct]))]
    ["not-found"
      (let [outcome (resolve-with "Eq" widget [])]
        (str.join "\n" [(outcome-string outcome) (outcome-spans outcome)]))]
    ["ambiguous"
      (let [outcome (resolve-with "Ord" int-ty [rev-int-ord])]
        (str.join "\n" [(outcome-string outcome)
          (outcome-spans outcome)
          (outcome-notes outcome)]))]
    ["shadow" (outcome-path (resolve-with "Ord" int-ty [user-int-ord]))]
    ["unresolved"
      (let [outcome (resolve-with "Show" (resolve.unsolved-meta 0) [])]
        (str.join "\n" [(outcome-string outcome) (outcome-spans outcome)]))]
    ["nested-unresolved"
      (let [outcome (resolve-with "Show"
                     (c.TyAdt "Option" [(resolve.unsolved-meta 0)]) [])]
        (str.join "\n" [(outcome-string outcome) (outcome-spans outcome)]))]
    ["depth"
      (let [outcome (resolve-with "Ord" (nest 20 int-ty) [loop-ord])]
        (str.join "\n" [(outcome-string outcome) (outcome-spans outcome)]))]
    ["opaque"
      (let [outcome (resolve-with "Eq" widget [opaque-widget])]
        (str.join "\n" [(outcome-string outcome) (outcome-spans outcome)]))]
    ["inner-not-found"
      (let [outcome (resolve-with "Ord" (c.TyAdt "Tree" [widget]) [tree-ord])]
        (str.join "\n" [(outcome-string outcome) (outcome-spans outcome)]))]
    ["ambient-count" (int->str builtin.ambient-candidate-count)]
    ["signatures"
      (str.join "|" (vec-map
        (fn [signature]
          (str.join "," [(builtin.ambient-signature-name signature)
            (builtin.ambient-signature-type-head signature)
            (str.join " " (builtin.ambient-signature-type-params signature))
            (str.join " " (builtin.ambient-signature-member-names signature))
            (if (builtin.ambient-signature-deriver? signature)
              "derive"
              "instance")]))
        builtin.ambient-signatures))]
    ["derivers"
      (str.join "," [(if (builtin.is-ambient-deriver? "Eq") "yes" "no")
        (if (builtin.is-ambient-deriver? "Ord") "yes" "no")
        (if (builtin.is-ambient-deriver? "Show") "yes" "no")
        (if (builtin.is-ambient-deriver? "Bind") "yes" "no")
        (match (builtin.ambient-signature-by-name "Show")
          [None "missing"]
          [(Some _) "found"])])]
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
        eprintln!(
            "phase1b resolve-struct seed compilation: {:?}",
            start.elapsed()
        );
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
    eprintln!("phase1b {name}: {:?}", start.elapsed());
    let Value::Heap(id) = result else {
        panic!("{result:?}")
    };
    let gneiss::vm::heap::Object::String(text) = vm.heap.get(id) else {
        panic!("expected string")
    };
    text.clone()
}

#[test]
fn el_p4_resolves_nested_functor_application_canonically() {
    assert_eq!(run("el-p4"), "TreeOrd(PairOrd(IntOrd, StrOrd))");
}

#[test]
fn ambient_primitive_container_and_nested_instances_resolve() {
    assert_eq!(
        run("primitives"),
        "IntEq,IntOrd,IntShow,BoolEq,BoolOrd,BoolShow,CharEq,CharOrd,CharShow,StrEq,StrOrd,StrShow,UnitEq,UnitOrd,UnitShow"
    );
    assert_eq!(
        run("containers"),
        "OptionEq(IntEq),OptionOrd(IntOrd),OptionShow(IntShow),ResultEq(StrEq, IntEq),ResultOrd(StrOrd, IntOrd),ResultShow(StrShow, IntShow),PairEq(IntEq, BoolEq),PairOrd(IntOrd, BoolOrd),PairShow(IntShow, BoolShow),VecEq(IntEq),VecOrd(IntOrd),VecShow(IntShow)"
    );
    assert_eq!(
        run("nested"),
        "VecShow(OptionShow(ResultShow(StrShow, PairShow(IntShow, BoolShow))))"
    );
    assert_eq!(run("ambient-count"), "27");
}

#[test]
fn ambient_signatures_are_compiler_known_and_shadowable() {
    assert_eq!(
        run("signatures"),
        "Eq,T,,eq?,derive|Ord,T,,compare,derive|Show,T,,show,derive|Bind,M,a,pure and-then,instance"
    );
    assert_eq!(run("derivers"), "yes,yes,yes,no,found");
}

#[test]
fn rigid_functor_parameter_resolves_without_unresolved_meta() {
    assert_eq!(run("rigid"), "TreeOrd(A)");
}

#[test]
fn el_n5_not_found_reports_exact_message_and_span() {
    assert_eq!(
        run("not-found"),
        "no in-scope structure matching Eq for Widget\n0:10:20"
    );
}

#[test]
fn opaque_and_inner_missing_obligations_are_not_guessed() {
    assert_eq!(
        run("opaque"),
        "no in-scope structure matching Eq for Widget\n0:10:20"
    );
    assert_eq!(
        run("inner-not-found"),
        "no in-scope structure matching Ord for Widget\n0:10:20"
    );
}

#[test]
fn el_n6_ambiguous_reports_primary_and_all_candidate_spans() {
    assert_eq!(
        run("ambiguous"),
        "ambiguous structure matching Ord for Int\n0:10:20;0:0:0;0:31:41\ncandidate `IntOrd` 0:0:0|candidate `RevIntOrd` 0:31:41"
    );
}

#[test]
fn user_int_ord_shadows_the_ambient_entry_by_name() {
    assert_eq!(run("shadow"), "app.IntOrd");
}

#[test]
fn el_n7_unresolved_meta_reports_exact_message_and_span() {
    assert_eq!(
        run("unresolved"),
        "cannot resolve Show: type is not yet known\n0:10:20"
    );
    assert_eq!(
        run("nested-unresolved"),
        "cannot resolve Show: type is not yet known\n0:10:20"
    );
}

#[test]
fn el_n12_depth_exceeded_is_reported_without_vm_stack_growth() {
    assert_eq!(run("depth"), "structure resolution depth exceeded\n0:10:20");
}

#[test]
fn resolution_scales_with_unrelated_candidates() {
    fn measured(count: i64) -> u64 {
        let mut vm = Vm::new(program().clone());
        vm.initialize().unwrap();
        let function = vm.global(&DefId("test.cost".into())).unwrap();
        let budget = 100_000_000;
        vm.fuel = Some(budget);
        let start = Instant::now();
        let result = vm.call(function, Value::Int(count)).unwrap();
        assert_eq!(result, Value::Int(count));
        let consumed = budget - vm.fuel.unwrap();
        eprintln!(
            "resolve-struct n={count}: {consumed} instructions, {:?}",
            start.elapsed()
        );
        consumed
    }
    let small = measured(32);
    let large = measured(128);
    assert!(
        large <= small * 6,
        "resolve-struct repeated candidate work: {small} -> {large}"
    );
}
