//! Stage 6 repair transactions through the same Gneiss handler as the server.
#[path = "support/harness.rs"]
mod wire;
use gneiss::{
    core::ir::DefId,
    live::{kernel::HarnessKernel, Generation},
    span::Span,
    vm::heap::{Object, Value},
};
use std::{collections::BTreeMap, rc::Rc};
use wire::{boot, error, ok, parse, Node};

fn session(body: &str) -> HarnessKernel {
    boot(&[("app", &format!("(module app)\n{body}\n"))])
}
fn generation(k: &HarnessKernel) -> u64 {
    k.with_user(|s| s.active_gen.id.0)
}
fn root(k: &HarnessKernel, name: &str) -> Value {
    k.with_user(|s| s.roots[name].value)
}
fn bind(k: &mut HarnessKernel, root: &str, expr: &str) -> Node {
    ok(
        k,
        &format!("eval (module \"app\") (expr {expr:?}) (bind-root {root:?})"),
    )
}
fn value(k: &mut HarnessKernel, expr: &str) -> String {
    ok(k, &format!("eval (module \"app\") (expr {expr:?})"))
        .field("value")
        .text()
        .into()
}
fn define(k: &mut HarnessKernel, source: &str) -> Node {
    ok(
        k,
        &format!("define-form (module \"app\") (source {source:?})"),
    )
}
fn needs(reply: Node) -> (u64, Vec<Node>) {
    assert_eq!(reply.list()[0].text(), "needs-repair");
    assert_eq!(reply.field("base-gen").number(), 1);
    let conditions = reply.field("conditions").list();
    assert!(!conditions.is_empty());
    (reply.field("candidate").number(), conditions.to_vec())
}
fn tagged<'a>(nodes: &'a [Node], tag: &str) -> &'a Node {
    nodes
        .iter()
        .find(|node| node.list()[0].text() == tag)
        .unwrap_or_else(|| panic!("missing {tag}: {nodes:?}"))
}
fn repair(k: &mut HarnessKernel, id: u64, operation: &str, args: &str) -> Node {
    let expected = generation(k);
    ok(
        k,
        &format!("repair-{operation} (candidate {id}) (expected-gen {expected}) {args}"),
    )
}
fn status(k: &mut HarnessKernel, id: u64) -> Node {
    ok(k, &format!("candidate-status (candidate {id})"))
}
fn retry_conditions(k: &mut HarnessKernel, id: u64) -> Vec<Node> {
    let expected = generation(k);
    let reply = Node::List(error(
        k,
        &format!("repair-retry (candidate {id}) (expected-gen {expected})"),
        "conditions-remain",
    ));
    assert_eq!(reply.field("candidate").number(), id);
    reply.field("conditions").list().to_vec()
}
fn edit(k: &mut HarnessKernel, id: u64, source: &str) {
    let reply = repair(
        k,
        id,
        "define-form",
        &format!("(module \"app\") (source {source:?})"),
    );
    assert_eq!(reply.list()[0].text(), "updated");
    assert_eq!(reply.field("candidate").number(), id);
}
fn commit(k: &mut HarnessKernel, id: u64, next: u64) {
    let reply = repair(k, id, "retry", "");
    assert_eq!(reply.list()[0].text(), "committed");
    assert_eq!(reply.field("gen").number(), next);
    let c = status(k, id);
    assert_eq!(c.field("status").text(), "committed");
    assert!(c.field("conditions").list().is_empty());
}
// Pointer identity distinguishes an unmodified VM from a rollback that
// accidentally installed a fresh generation under the old number.
struct Before {
    generation: Rc<Generation>,
    codes: usize,
    revisions: usize,
    snapshots: usize,
    roots: BTreeMap<String, Value>,
}
impl Before {
    fn take(k: &HarnessKernel) -> Self {
        k.with_user(|s| Self {
            generation: s.active_gen.clone(),
            codes: s.vm.code_store.live(),
            revisions: s.revisions.len(),
            snapshots: s.snapshots.len(),
            roots: s.roots.iter().map(|(n, r)| (n.clone(), r.value)).collect(),
        })
    }
    fn unchanged(&self, k: &HarnessKernel) {
        let now = Self::take(k);
        assert!(Rc::ptr_eq(&self.generation, &now.generation));
        assert_eq!(now.codes, self.codes);
        assert_eq!(now.revisions, self.revisions);
        assert_eq!(now.snapshots, self.snapshots);
        assert_eq!(now.roots, self.roots);
    }
}
fn exact_span(file: u32, source: &str, offending: &str) -> Span {
    let start = source.rfind(offending).unwrap();
    Span::new(file, start, start + offending.len())
}
fn caller(conditions: &[Node], target: &str, replacement: &str, source: &str, offending: &str) {
    let c = tagged(conditions, "incompatible-caller");
    assert_eq!(c.field("def").text(), "app.g");
    assert_eq!(c.field("changed-target").text(), target);
    assert_eq!(
        *c.field("expected-scheme"),
        parse("((vars ()) (body (fun Int Int)))")
    );
    assert_eq!(*c.field("actual-scheme"), parse(replacement));
    assert_eq!(c.field("span").span(), exact_span(0, source, offending));
}
const STRING_FN: &str = "((vars ()) (body (fun Int String)))";

#[test]
fn l4_signature_and_caller_repair_publish_atomically() {
    let mut k = session("(define (f x) (+ x 1))\n(define (g x) (+ (f x) 1))");
    let before = Before::take(&k);
    let changed = "(define (f x) (if (int= x 0) \"zero\" \"other\"))";
    let (id, c) = needs(define(&mut k, changed));
    caller(
        &c,
        "app.f",
        STRING_FN,
        &format!("(module app)\n{changed}\n(define (g x) (+ (f x) 1))\n"),
        "(f x)",
    );
    before.unchanged(&k);
    assert_eq!(value(&mut k, "(g 1)"), "3");
    edit(&mut k, id, "(define (g x) (str-byte-len (f x)))");
    assert_eq!(generation(&k), 1);
    commit(&mut k, id, 2);
    assert_eq!(value(&mut k, "(g 1)"), "5");
}

#[test]
fn l3b_static_caller_and_captured_closure_are_reported_together() {
    let dependent = "(define (g x) (+ (helper x) 1))";
    let mut k = session(&format!("(define (helper x) (+ x 1))\n{dependent}"));
    let eval = bind(&mut k, "c", "(let [k 10] (fn [y] (helper (+ k y))))");
    let closure = root(&k, "c");
    let Value::Heap(gc) = closure else {
        panic!("expected closure")
    };
    let changed = "(define (helper x) (if (int= x 0) \"zero\" \"other\"))";
    let (id, c) = needs(define(&mut k, changed));
    caller(
        &c,
        "app.helper",
        STRING_FN,
        &format!("(module app)\n{changed}\n{dependent}\n"),
        "(helper x)",
    );
    let obstacle = tagged(&c, "live-closure-obstacle");
    assert_eq!(obstacle.field("root").text(), "c");
    assert_eq!(*obstacle.field("path"), parse(r#"((root "c"))"#));
    assert_eq!(obstacle.field("gc-id").number(), u64::from(gc.0));
    assert_eq!(
        obstacle.field("revision").number(),
        eval.field("revision").number()
    );
    assert_eq!(obstacle.field("def").text(), "nil");
    assert_eq!(
        *obstacle.field("changed-target"),
        parse(r#"(def "app.helper")"#)
    );
    assert!(!obstacle.field("reason").text().is_empty());
    assert_eq!(value(&mut k, "(c 1)"), "12");
    let before = Before::take(&k);
    let c = retry_conditions(&mut k, id);
    tagged(&c, "live-closure-obstacle");
    tagged(&c, "incompatible-caller");
    before.unchanged(&k);
    repair(&mut k, id, "release-root", r#"(root "c")"#);
    assert_eq!(root(&k, "c"), closure);
    edit(&mut k, id, "(define (g x) (str-byte-len (helper x)))");
    commit(&mut k, id, 2);
    assert!(k.with_user(|s| !s.roots.contains_key("c")));
    assert_eq!(value(&mut k, "(g 1)"), "5");
}

#[test]
fn l5_nominal_edit_reports_nested_value_and_stages_replacement_and_release() {
    let read = "(define (read b) (match b [(Box n) n]))";
    let mut k = session(&format!("(define-type Box (Box Int))\n{read}"));
    let ty = k.with_user(|s| s.active_gen.modules["app"].types["Box"].0);
    bind(&mut k, "b", "(Box 42)");
    bind(&mut k, "nested", "[(Box 7)]");
    let inner = k.with_user(|s| {
        let Value::Heap(id) = s.roots["nested"].value else {
            panic!("expected vector")
        };
        let Object::Vector(items) = s.vm.heap.get(id) else {
            panic!("expected vector")
        };
        let Value::Heap(inner) = items[0] else {
            panic!("expected Box")
        };
        inner
    });
    let changed = "(define-type Box (Box Int String))";
    let before = Before::take(&k);
    let (id, c) = needs(define(&mut k, changed));
    let diag = tagged(&c, "compile-error");
    assert!(diag
        .field("message")
        .text()
        .contains("constructor pattern arity mismatch"));
    assert_eq!(
        diag.field("span").span(),
        exact_span(0, &format!("(module app)\n{changed}\n{read}\n"), "(Box n)")
    );
    tagged(&retry_conditions(&mut k, id), "live-value-obstacle");
    before.unchanged(&k);
    let nested = c
        .iter()
        .find(|c| c.list()[0].text() == "live-value-obstacle" && c.field("root").text() == "nested")
        .unwrap();
    assert_eq!(
        *nested.field("path"),
        parse(r#"((root "nested") (vec-index 0))"#)
    );
    assert_eq!(nested.field("gc-id").number(), u64::from(inner.0));
    assert_eq!(nested.field("old-type-id").number(), ty.0);
    assert!(nested.field("type-name").text().ends_with("Box"));
    repair(
        &mut k,
        id,
        "replace-root",
        r#"(root "b") (module "app") (expr "(Box 42 \"ok\")")"#,
    );
    repair(&mut k, id, "release-root", r#"(root "nested")"#);
    assert!(!retry_conditions(&mut k, id).is_empty());
    before.unchanged(&k);
    edit(&mut k, id, "(define (read b) (match b [(Box n text) n]))");
    commit(&mut k, id, 2);
    k.with_user(|s| {
        assert_ne!(s.active_gen.modules["app"].types["Box"].0, ty);
        assert!(!s.roots.contains_key("nested"));
    });
    assert_eq!(value(&mut k, "(read b)"), "42");
}

#[test]
fn l6_all_mutations_check_generation_first_and_rebase_preserves_sibling_edit() {
    let mut k = session("(define (f x) (+ x 1))\n(define (sibling x) (+ x 2))");
    bind(&mut k, "cb", "f");
    let (id, _) = needs(define(&mut k, "(define (f x) (not x))"));
    repair(&mut k, id, "release-root", r#"(root "cb")"#);
    assert_eq!(
        define(&mut k, "(define (sibling x) (+ x 100))")
            .field("gen")
            .number(),
        2
    );
    let before = Before::take(&k);
    let candidate = status(&mut k, id);
    for (op, args) in [
        ("define-form", r#"(module "missing") (source ")")"#),
        ("edit", "(edits ())"),
        ("replace-root", r#"(root "missing") (expr ")")"#),
        ("release-root", r#"(root "missing")"#),
        ("retry", ""),
        ("shelve", ""),
        ("discard", ""),
    ] {
        let r = Node::List(error(
            &mut k,
            &format!("repair-{op} (candidate {id}) (expected-gen 1) {args}"),
            "stale-generation",
        ));
        assert_eq!(r.field("expected-gen").number(), 1);
        assert_eq!(r.field("gen").number(), 2);
        before.unchanged(&k);
        assert_eq!(status(&mut k, id), candidate);
    }
    let rebased = ok(&mut k, &format!("repair-rebase (candidate {id})"));
    assert_eq!(rebased.list()[0].text(), "rebased");
    assert_eq!(rebased.field("base-gen").number(), 2);
    commit(&mut k, id, 3);
    assert_eq!(value(&mut k, "(sibling 1)"), "101");
    assert_eq!(value(&mut k, "(f false)"), "true");
    assert!(k.with_user(|s| !s.roots.contains_key("cb")));
}

#[test]
fn candidate_shelve_rebase_and_discard_are_explicit_states() {
    let mut k = session("(define (f x) (+ x 1))");
    bind(&mut k, "cb", "f");
    let (id, _) = needs(define(&mut k, "(define (f x) (not x))"));
    assert_eq!(
        repair(&mut k, id, "shelve", ""),
        parse(&format!("(shelved (candidate {id}))"))
    );
    assert_eq!(status(&mut k, id).field("status").text(), "shelved");
    let refused = error(
        &mut k,
        &format!("repair-retry (candidate {id}) (expected-gen 1)"),
        "invalid-request",
    );
    assert!(refused[2].text().contains("shelved"));
    ok(&mut k, &format!("repair-rebase (candidate {id})"));
    assert_eq!(status(&mut k, id).field("status").text(), "open");
    assert_eq!(
        repair(&mut k, id, "discard", ""),
        parse(&format!("(discarded (candidate {id}))"))
    );
    let terminal = status(&mut k, id);
    assert_eq!(terminal.field("status").text(), "discarded");
    assert!(terminal.field("conditions").list().is_empty());
    assert_eq!(value(&mut k, "(cb 1)"), "2");
}

#[test]
fn ln5_invalid_replacement_and_runtime_trap_roll_back_everything() {
    let mut k = session("(define (f x) (+ x 1))");
    bind(&mut k, "cb", "f");
    bind(&mut k, "saved", "42");
    let (id, _) = needs(define(&mut k, "(define (f x) (not x))"));
    repair(&mut k, id, "release-root", r#"(root "cb")"#);
    let before = Before::take(&k);
    let candidate = status(&mut k, id);
    for (expr, reason, token) in [
        (" )", "mismatched closing delimiter", ")"),
        ("cb", "unknown value `cb`", "cb"),
        (
            "(+ true 1)",
            "1st argument to `+` has the wrong type",
            "true",
        ),
    ] {
        let r=error(&mut k,&format!("repair-replace-root (candidate {id}) (expected-gen 1) (root \"saved\") (expr {expr:?})"),"invalid-replacement");
        assert!(
            r[2].text().contains("saved") && r[2].text().contains(reason),
            "{r:?}"
        );
        assert_eq!(
            Node::List(r).field("span").span(),
            exact_span(1, expr, token)
        );
        assert_eq!(status(&mut k, id), candidate);
    }
    let trap = "(/ 1 0)";
    repair(
        &mut k,
        id,
        "replace-root",
        &format!("(root \"saved\") (expr {trap:?})"),
    );
    let r = error(
        &mut k,
        &format!("repair-retry (candidate {id}) (expected-gen 1)"),
        "runtime-trap",
    );
    assert!(r[2].text().contains("division by zero"));
    assert_eq!(
        Node::List(r).field("span").span(),
        exact_span(1, trap, trap)
    );
    before.unchanged(&k);
    assert_eq!(status(&mut k, id).field("status").text(), "open");
    assert_eq!(value(&mut k, "(cb 1)"), "2");
}

#[test]
fn removed_definition_reports_absent_scheme_and_global_obstacle() {
    let mut k = session("(define (f x) (+ x 1))\n(define (g x) (+ (f x) 1))");
    bind(&mut k, "cb", "f");
    let callback = root(&k, "cb");
    let rev = k.with_user(|s| s.active_gen.revisions[&DefId("app.f".into())]);
    let (_, c) = needs(ok(&mut k, r#"undefine (module "app") (name "f")"#));
    caller(
        &c,
        "app.f",
        "nil",
        "(module app)\n\n(define (g x) (+ (f x) 1))\n",
        "f",
    );
    let obstacle = tagged(&c, "live-closure-obstacle");
    assert_eq!(obstacle.field("root").text(), "cb");
    assert_eq!(*obstacle.field("path"), parse(r#"((root "cb"))"#));
    assert_eq!(obstacle.field("gc-id").text(), "nil");
    assert_eq!(obstacle.field("revision").number(), rev.0);
    assert_eq!(obstacle.field("def").text(), "app.f");
    assert_eq!(*obstacle.field("changed-target"), parse(r#"(def "app.f")"#));
    assert_eq!(root(&k, "cb"), callback);
    assert_eq!(value(&mut k, "(g 1)"), "3");
}

#[test]
fn heap_paths_cover_maps_empty_typed_roots_and_shortest_shared_nodes() {
    let mut k = session("(define-type Box (Box Int))");
    for (name, expr) in [
        ("empty", "(let [[xs : [Box]] []] xs)"),
        (
            "ints",
            "(int-map-insert 9 (Box 9) (int-map-insert -2 (Box 2) int-map-empty))",
        ),
        (
            "strings",
            "(str-map-insert \"z\" (Box 9) (str-map-insert \"a\" (Box 2) str-map-empty))",
        ),
        ("shared", "(let [b (Box 1)] (Pair [b] b))"),
    ] {
        bind(&mut k, name, expr);
    }
    let ty = k.with_user(|s| s.active_gen.modules["app"].types["Box"].0);
    let (_, conditions) = needs(define(&mut k, "(define-type Box (Box Int String))"));
    let actual = conditions
        .iter()
        .filter(|c| c.list()[0].text() == "live-value-obstacle")
        .map(|c| {
            assert_eq!(c.field("old-type-id").number(), ty.0);
            (c.field("root").text(), c.field("path").clone())
        })
        .collect::<Vec<_>>();
    assert_eq!(
        actual,
        [
            ("empty", parse(r#"((root "empty"))"#)),
            ("ints", parse(r#"((root "ints") (int-map-value -2))"#)),
            ("ints", parse(r#"((root "ints") (int-map-value 9))"#)),
            ("shared", parse(r#"((root "shared") (adt-field "Pair" 1))"#)),
            (
                "strings",
                parse(r#"((root "strings") (str-map-value "a"))"#)
            ),
            (
                "strings",
                parse(r#"((root "strings") (str-map-value "z"))"#)
            ),
        ]
    );
}

#[test]
fn ln3_compile_conditions_remain_retryable_without_runtime_mutation() {
    let mut k = session("(define (f x) (+ x 1))");
    bind(&mut k, "cb", "f");
    for (source, reason, token) in [
        ("(module app)\n)", "mismatched closing delimiter", ")"),
        (
            "(module app)\n(define (f x) missing)",
            "unknown value `missing`",
            "missing",
        ),
        (
            "(module app)\n(define (f x) (+ true 1))",
            "1st argument to `+` has the wrong type",
            "true",
        ),
        (
            "(module app)\n(define side (io-println \"no\"))",
            "live purity",
            "io-println",
        ),
    ] {
        let before = Before::take(&k);
        let (id, c) = needs(ok(
            &mut k,
            &format!("apply-edits (edits ((\"app\" {source:?})))"),
        ));
        for cs in [c, retry_conditions(&mut k, id)] {
            let d = tagged(&cs, "compile-error");
            assert!(d.field("message").text().contains(reason), "{d:?}");
            assert_eq!(d.field("span").span(), exact_span(0, source, token));
        }
        before.unchanged(&k);
        assert!(k.with_user(|s| s.vm.stdout.is_empty()));
        assert_eq!(value(&mut k, "(cb 1)"), "2");
    }
}

#[test]
fn malformed_module_load_and_candidate_added_module_remain_repairable() {
    let mut k = session("(define (f x) (+ x 1))");
    let before = Before::take(&k);
    let (_, c) = needs(ok(&mut k, r#"load-module (source ")")"#));
    let d = tagged(&c, "compile-error");
    assert!(d
        .field("message")
        .text()
        .contains("mismatched closing delimiter"));
    assert_eq!(d.field("span").span(), Span::new(0, 0, 1));
    before.unchanged(&k);
    let source = "(module fresh) (define answer missing)";
    let (id, c) = needs(ok(
        &mut k,
        &format!("apply-edits (edits ((\"fresh.gneiss\" {source:?})))"),
    ));
    let d = tagged(&c, "compile-error");
    assert!(d
        .field("message")
        .text()
        .contains("unknown value `missing`"));
    assert_eq!(d.field("span").span(), exact_span(1, source, "missing"));
    repair(
        &mut k,
        id,
        "define-form",
        r#"(module "fresh") (source "(define answer 42)")"#,
    );
    commit(&mut k, id, 2);
    assert_eq!(
        ok(&mut k, r#"eval (module "fresh") (expr "answer")"#)
            .field("value")
            .text(),
        "42"
    );
}

#[test]
fn cyclic_closure_scan_terminates_with_one_shortest_retaining_path() {
    let mut k = session("(define (helper x) (+ x 1))");
    let eval = bind(
        &mut k,
        "cyclic",
        "(let [] (define (loop n) (if (int= n 0) (helper 1) (loop (- n 1)))) [loop])",
    );
    let closure = k.with_user(|s| {
        let Value::Heap(id) = s.roots["cyclic"].value else {
            panic!("expected vector")
        };
        let Object::Vector(values) = s.vm.heap.get(id) else {
            panic!("expected vector")
        };
        let Value::Heap(inner) = values[0] else {
            panic!("expected closure")
        };
        let Object::Closure { env, .. } = s.vm.heap.get(inner) else {
            panic!("expected closure")
        };
        assert!(env.contains(&Value::Heap(inner)));
        inner
    });
    let before = Before::take(&k);
    let (_, c) = needs(define(
        &mut k,
        "(define (helper x) (if (int= x 0) \"zero\" \"other\"))",
    ));
    let [o] = c.as_slice() else {
        panic!("expected a single obstacle, got {c:?}")
    };
    assert_eq!(o.list()[0].text(), "live-closure-obstacle");
    assert_eq!(o.field("root").text(), "cyclic");
    assert_eq!(
        *o.field("path"),
        parse(r#"((root "cyclic") (vec-index 0))"#)
    );
    assert_eq!(o.field("gc-id").number(), u64::from(closure.0));
    assert_eq!(
        o.field("revision").number(),
        eval.field("revision").number()
    );
    assert_eq!(o.field("def").text(), "nil");
    assert_eq!(*o.field("changed-target"), parse(r#"(def "app.helper")"#));
    assert!(o
        .field("reason")
        .text()
        .contains("removed or incompatible definition app.helper"));
    before.unchanged(&k);
    assert_eq!(value(&mut k, "((vec-get 0 cyclic) 3)"), "2");
}
