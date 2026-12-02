//! Standalone macro tests execute the Stage 0-written expander through verified Core.
use gneiss::{
    core::{ir::DefId, verify},
    resolve,
    types::infer,
    vm::{bytecode::Program, compile, vm::Vm},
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
        let dir = std::env::temp_dir().join(format!(
            "gneiss-macros-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
const HARNESS: &str = r##"(module test)
(import gneiss.compiler.expand as e)
(import gneiss.compiler.syntax as s)
(import gneiss.reader as r)
(import gneiss.span as span)
(import gneiss.str as str)
(import gneiss.vec as vec)
(define (read text)
  (match (r.read 37 text) [(Ok xs) (vec.map s.from-sexp xs)] [(Err d) (panic (span.diagnostic-message d))]))
(define (render x)
  (match (s.syntax-kind x)
    [(s.SynAtom name _) name]
    [(s.SynKeyword name) (str-concat ":" name)]
    [(s.SynLit lit) (match lit
      [(r.LitInt n) (int->str n)] [(r.LitBool b) (if b "true" "false")]
      [(r.LitChar c) (str.escape-char c)] [(r.LitString t) (str.escape-string t)])]
    [(s.SynList delim xs)
      (let [(Pair open close) (match delim [r.Paren (Pair "(" ")")] [r.Bracket (Pair "[" "]")])]
        (str.join "" [open (str.join " " (vec.map render xs)) close]))]))
(define (report d)
  (let [p (e.expand-error-span d)]
    (io-println (str.join " " [(e.expand-error-message d) (int->str (span.span-file-id p)) (int->str (span.span-start p)) (int->str (span.span-end p))]))))
(define (definitions text)
  (define (loop xs i env)
    (if (int= i (vec-len xs)) (Ok env)
      (let [x (vec-get i xs)]
        (match (s.syntax-kind x)
          [(s.SynList _ children)
            (if (and (int> (vec-len children) 0)
                     (match (s.syntax-kind (vec-get 0 children)) [(s.SynAtom name _) (str= name "define-syntax")] [_ false]))
              (match (e.parse-define-syntax "test.macros" 100 x)
                [(Err d) (Err d)] [(Ok def) (loop xs (+ i 1) (e.insert-macro def env))])
              (loop xs (+ i 1) env))]
          [_ (loop xs (+ i 1) env)]))))
  (loop (read text) 0 e.prelude-macros))
(define (scopes x)
  (match (s.syntax-kind x)
    [(s.SynAtom name set)
      (io-println (str.join " " [name (if (s.scopes-eq? set s.empty-scopes) "caller" "introduced")]))]
    [(s.SynList _ xs) (vec-fold (fn [_ child] (scopes child)) () xs)]
    [_ ()]))
(define (origins x)
  (vec-fold (fn [_ origin] (io-println (s.origin-macro-name origin))) () (s.syntax-origin x)))
(define (main args)
  (match (definitions (vec-get 0 args))
    [(Err d) (report d) 1]
    [(Ok env)
      (let [input (vec-get 0 (read (vec-get 1 args)))
            state (e.ExpandState 1 (match (str->int (vec-get 3 args)) [(Some n) n] [None 100000]) 0)]
        (match (if (str= (vec-get 2 args) "head")
                 (match (e.expand-head env state input)
                   [(Err d) (Err d)]
                   [(Ok (Pair changed (Pair next output)))
                     (io-println (str.join " " [(if changed "changed" "unchanged")
                       (int->str (e.expand-state-step-budget next))
                       (int->str (e.expand-state-depth next))]))
                     (Ok (Pair next output))])
                 (if (str= (vec-get 2 args) "forms")
                   (match (s.syntax-kind input)
                     [(s.SynList delim nodes)
                       (match (e.expand-forms env state nodes)
                         [(Err d) (Err d)]
                         [(Ok (Pair next nodes))
                           (Ok (Pair next (s.syntax-with-kind (s.SynList delim nodes) input)))])]
                     [_ (panic "expected forms")])
                   (e.expand-syntax env state input)))
          [(Err d) (report d) 1]
          [(Ok (Pair _ output))
            (match (vec-get 2 args)
              ["scopes" (scopes output)]
              ["origins" (origins output)]
              ["location" (let [p (s.syntax-span output)]
                (io-println (str.join " " [(int->str (span.span-file-id p))
                  (int->str (span.span-start p)) (int->str (span.span-end p))
                  (int->str (vec-len (s.syntax-origin output)))])))]
              [_ (io-println (render output))])
            0]))]))
"##;
fn program() -> &'static Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let temp = Temp::new();
        let path = temp.0.join("test.gneiss");
        fs::write(&path, HARNESS).unwrap();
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
        compile::compile(&core).unwrap()
    })
}
fn run(definitions: &str, input: &str, mode: &str, budget: i64) -> (i64, String) {
    let mut vm = Vm::new(program().clone());
    let start = Instant::now();
    let code = vm
        .run(
            &DefId("test.main".into()),
            &[
                definitions.into(),
                input.into(),
                mode.into(),
                budget.to_string(),
            ],
        )
        .unwrap();
    eprintln!("macro case {input}: {:?}", start.elapsed());
    (code, vm.stdout)
}
fn expanded(defs: &str, input: &str, expected: &str) {
    let (code, text) = run(defs, input, "render", 100000);
    assert_eq!(code, 0, "{text}");
    assert_eq!(text.trim(), expected);
}
fn failure(defs: &str, input: &str, reason: &str, start: usize, end: usize, budget: i64) {
    let (code, text) = run(defs, input, "render", budget);
    assert_eq!(code, 1, "{text}");
    assert_eq!(text.trim(), format!("{reason} 37 {start} {end}"));
}
#[test]
fn all_standard_macros_match_the_source_definitions() {
    let definitions = fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stdlib/gneiss/macros.gneiss"),
    )
    .unwrap();
    for (input, expected) in [
        (
            "(cond [false 1 2] [:else 3 4])",
            "(if false (let [] 1 2) (let [] 3 4))",
        ),
        ("(when true 1 2)", "(if true (let [] 1 2) ())"),
        ("(unless false 1)", "(if false () (let [] 1))"),
        (
            "(let-ok [x a] x)",
            "(match a [(Ok x) (let [] x)] [(Err err) (Err err)])",
        ),
        (
            "(let-some [x a] x)",
            "(match a [(Some x) (let [] x)] [None None])",
        ),
        ("(and*)", "true"),
        ("(and* a)", "a"),
        ("(and* a b c)", "(and a (and b c))"),
        ("(or*)", "false"),
        ("(or* a)", "a"),
        ("(or* a b c)", "(or a (or b c))"),
    ] {
        expanded("", input, expected);
        expanded(&definitions, input, expected);
    }
}
#[test]
fn nested_repetitions_fixed_suffixes_keywords_and_delimiters() {
    expanded("(define-syntax my-let (syntax-rules [] [(my-let ([name value] ...) body ...) (let [(Pair name value) ...] body ...)]))", "(my-let ([x 1] [y 2]) x y)", "(let [(Pair x 1) (Pair y 2)] x y)");
    expanded(
        "(define-syntax tail (syntax-rules [] [(tail first xs ... last) [last xs ... first]]))",
        "(tail 1 2 3 4)",
        "[4 2 3 1]",
    );
    expanded(
        "(define-syntax kw (syntax-rules [] [(kw :yes x) x]))",
        "(kw :yes 7)",
        "7",
    );
    expanded(
        "(define-syntax nested (syntax-rules [] [(nested ([x ...] ...)) [[x ...] ...]]))",
        "(nested ([1 2] [] [3]))",
        "[[1 2] [] [3]]",
    );
    let def = "(define-syntax brackets (syntax-rules [] [(brackets [x]) x]))";
    failure(
        def,
        "(brackets (1))",
        "no matching syntax-rules clause",
        0,
        14,
        100000,
    );
}
#[test]
fn scopes_protect_introduced_binders_and_free_names() {
    let (code, text) = run(
        "(define-syntax bind (syntax-rules [] [(bind x) (let [tmp x] tmp)]))",
        "(bind tmp)",
        "scopes",
        100000,
    );
    assert_eq!(code, 0, "{text}");
    assert_eq!(
        text,
        "let introduced\ntmp introduced\ntmp caller\ntmp introduced\n"
    );
    let (code, text) = run(
        "(define-syntax my-mac (syntax-rules [] [(my-mac) helper]))",
        "(let [helper 1] (my-mac))",
        "scopes",
        100000,
    );
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("helper caller\n"), "{text}");
    assert!(text.contains("helper introduced\n"), "{text}");
}
#[test]
fn lexical_binders_shadow_macros() {
    for input in [
        "(fn [cond] (cond 1))",
        "(let [cond f] (cond 1))",
        "(match x [(Some cond) (cond 1)])",
        "(define (f cond) (cond 1))",
        "(define-fn f [(cond) (cond 1)])",
        "(fn [_] (define cond f) (cond 1))",
        "(fn [_] (define (cond x) x) (cond 1))",
    ] {
        expanded("", input, input);
    }
}
#[test]
fn nested_expansions_retain_origin_chain() {
    let (code, text) = run(
        "(define-syntax outer (syntax-rules [] [(outer x) (when x 1)]))",
        "(outer true)",
        "origins",
        100000,
    );
    assert_eq!(code, 0, "{text}");
    assert_eq!(text, "when\nouter\n");
}
#[test]
fn validation_errors_have_exact_spans() {
    for (def, reason, offending) in [
        (
            "(define-syntax m (syntax-rules [] [(m x x) x]))",
            "duplicate pattern variable in syntax-rules",
            "x) x",
        ),
        (
            "(define-syntax m (syntax-rules [] [(m ... x) x]))",
            "invalid ellipsis in syntax-rules pattern",
            "...",
        ),
        (
            "(define-syntax m (syntax-rules [] [(m x ...) x]))",
            "pattern variable ellipsis depth mismatch",
            "x]))",
        ),
        (
            "(define-syntax m (syntax-rules [] [(m x) [1 ...]]))",
            "ellipsis template contains no repeated pattern variables",
            "1 ...",
        ),
    ] {
        let start = def.find(offending).unwrap();
        let len = if offending == "..." { 3 } else { 1 };
        failure(def, "(m 1)", reason, start, start + len, 100000);
    }
}
#[test]
fn expansion_failures_point_to_call_site() {
    let defs = "(define-syntax zip (syntax-rules [] [(zip [x ...] [y ...]) [(Pair x y) ...]]))";
    let call = "(zip [1 2] [3])";
    failure(
        defs,
        call,
        "mismatched ellipsis repetition lengths",
        0,
        call.len(),
        100000,
    );
    let defs = "(define-syntax forever (syntax-rules [] [(forever) (forever)]))";
    failure(
        defs,
        "(forever)",
        "macro expansion depth limit exceeded",
        0,
        9,
        100000,
    );
    failure(
        defs,
        "(forever)",
        "macro expansion step limit exceeded",
        0,
        9,
        3,
    );
}

const SYNTAX_HARNESS: &str = r##"(module syntax-test)
(import gneiss.compiler.syntax as s)
(import gneiss.reader as r)
(import gneiss.span as span)
(define location (span.Span 37 3 6))
(define (deep count leaf)
  (if (int= count 0) leaf
    (deep (- count 1) (s.Syntax (s.SynList r.Bracket [leaf]) location []))))
(define (leaf node)
  (match (s.syntax-kind node)
    [(s.SynList _ children) (leaf (vec-get 0 children))]
    [_ node]))
(define (check label success)
  (io-println (str-concat label (if success " ok" " FAILED"))))
(define (main args)
  (let [a (s.scopes-add 1 s.empty-scopes)
        b (s.scopes-add 2 a)
        id (s.Syntax (s.SynAtom "tmp" a) location [])
        origin (s.Origin location "outer" location)
        inner (s.Origin location "inner" location)
        size (match (str->int (vec-get 0 args)) [(Some n) n] [None 0])
        tree (deep size id)
        result (s.stamp-origin inner (s.stamp-origin origin
          (s.flip-scope 5 (s.flip-scope 5 (s.add-scope 2 tree)))))
        atom (leaf result)
        roundtrip (leaf (s.from-sexp (s.to-sexp result)))]
    (check "subset" (and (s.scopes-subset? a b) (not (s.scopes-subset? b a))))
    (check "flip" (s.scopes-eq? (s.scopes-flip 2 b) a))
    (check "add-idempotent" (s.scopes-eq? (s.scopes-add 1 a) a))
    (check "unique" (match (s.resolve-binding b [(Pair a 1) (Pair b 2)])
      [(Some x) (int= x 2)] [None false]))
    (check "tie" (match (s.resolve-binding b [(Pair b 1) (Pair b 2)])
      [None true] [(Some _) false]))
    (check "incomparable-tie" (match (s.resolve-binding b [(Pair a 1) (Pair (s.scopes-add 2 s.empty-scopes) 2)])
      [None true] [(Some _) false]))
    (check "missing" (match (s.resolve-binding a [(Pair b 1)])
      [None true] [(Some _) false]))
    (check "empty-candidates" (match (s.resolve-binding a [])
      [None true] [(Some _) false]))
    (check "empty-subset" (match (s.resolve-binding a [(Pair s.empty-scopes 7)])
      [(Some x) (int= x 7)] [None false]))
    (check "later-unique" (match (s.resolve-binding b [(Pair a 1) (Pair a 2) (Pair b 3)])
      [(Some x) (int= x 3)] [None false]))
    (check "tree-scopes" (match (s.syntax-kind atom)
      [(s.SynAtom name scopes) (and (str= name "tmp") (s.scopes-eq? b scopes))]
      [_ false]))
    (check "origins" (and (int= 2 (vec-len (s.syntax-origin atom)))
      (and (str= "inner" (s.origin-macro-name (vec-get 0 (s.syntax-origin atom))))
        (str= "outer" (s.origin-macro-name (vec-get 1 (s.syntax-origin atom)))))))
    (check "spans" (and (int= 37 (span.span-file-id (s.syntax-span atom)))
      (and (int= 3 (span.span-start (s.syntax-span atom)))
        (int= 6 (span.span-end (s.syntax-span atom))))))
    (check "roundtrip-strips" (and (int= 0 (vec-len (s.syntax-origin roundtrip)))
      (match (s.syntax-kind roundtrip)
        [(s.SynAtom name scopes) (and (str= name "tmp") (s.scopes-eq? scopes s.empty-scopes))]
        [_ false])))
    (check "delimiter" (match (s.syntax-kind result)
      [(s.SynList r.Bracket _) true] [_ false]))
    0))
"##;

#[test]
fn syntax_scope_resolution_and_deep_traversal_use_bounded_frames() {
    let temp = Temp::new();
    let path = temp.0.join("syntax-test.gneiss");
    fs::write(&path, SYNTAX_HARNESS).unwrap();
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
    let expected = "subset ok\nflip ok\nadd-idempotent ok\nunique ok\ntie ok\nincomparable-tie ok\nmissing ok\nempty-candidates ok\nempty-subset ok\nlater-unique ok\ntree-scopes ok\norigins ok\nspans ok\nroundtrip-strips ok\ndelimiter ok\n";
    let mut frame_counts = Vec::new();
    for depth in [100, 2000] {
        let start = Instant::now();
        let mut vm = Vm::new(program.clone());
        assert_eq!(
            vm.run(&DefId("syntax-test.main".into()), &[depth.to_string()])
                .unwrap(),
            0
        );
        assert_eq!(vm.stdout, expected);
        assert!(
            vm.max_frames <= 32,
            "depth {depth}: {} frames",
            vm.max_frames
        );
        frame_counts.push(vm.max_frames);
        eprintln!(
            "syntax depth {depth}: {:?}, {} frames",
            start.elapsed(),
            vm.max_frames
        );
    }
    assert_eq!(frame_counts[0], frame_counts[1]);
}

#[test]
fn literal_matching_zero_repetitions_and_suffix_boundaries() {
    let def = "(define-syntax choose (syntax-rules [literal] [(choose literal :key 42 true #\\a \"ok\") 7] [(choose x ...) 8]))";
    expanded(def, "(choose literal :key 42 true #\\a \"ok\")", "7");
    expanded(def, "(choose different :key 42 true #\\a \"ok\")", "8");
    expanded(def, "(choose literal :other 42 true #\\a \"ok\")", "8");
    expanded(def, "(choose)", "8");
    let def = "(define-syntax ends (syntax-rules [] [(ends a xs ... z) [a [xs ...] z]]))";
    expanded(def, "(ends 1 2)", "[1 [] 2]");
    failure(
        def,
        "(ends 1)",
        "no matching syntax-rules clause",
        0,
        8,
        100000,
    );
    let def = "(define-syntax nest (syntax-rules [] [(nest [[x ...] ...]) [[x ...] ...]]))";
    expanded(def, "(nest [])", "[]");
    expanded(def, "(nest [[] []])", "[[] []]");
}

#[test]
fn nested_mismatch_and_multiple_pattern_ellipses_have_exact_spans() {
    let def = "(define-syntax zip (syntax-rules [] [(zip [[x ...] ...] [[y ...] ...]) [[(Pair x y) ...] ...]]))";
    let call = "(zip [[1] [2 3]] [[4] [5]])";
    failure(
        def,
        call,
        "mismatched ellipsis repetition lengths",
        0,
        call.len(),
        100000,
    );
    let def = "(define-syntax m (syntax-rules [] [(m x ... y ...) x]))";
    let start = def.rfind("...").unwrap();
    failure(
        def,
        "(m)",
        "invalid ellipsis in syntax-rules pattern",
        start,
        start + 3,
        100000,
    );
}

#[test]
fn head_expansion_is_one_step_and_preserves_non_macro_state() {
    let (code, text) = run("", "(and* a b c)", "head", 17);
    assert_eq!(code, 0, "{text}");
    assert_eq!(text, "changed 16 1\n(and a (and* b c))\n");
    let (code, text) = run("", "(f (when true 1))", "head", 17);
    assert_eq!(code, 0, "{text}");
    assert_eq!(text, "unchanged 17 0\n(f (when true 1))\n");
}

#[test]
fn fresh_introduction_scopes_do_not_collide_with_definition_scopes() {
    let calls = format!("[{}]", vec!["(fresh 1)"; 110].join(" "));
    let (code, text) = run(
        "(define-syntax fresh (syntax-rules [] [(fresh x) tmp]))",
        &calls,
        "scopes",
        100000,
    );
    assert_eq!(code, 0, "{text}");
    assert_eq!(text, "tmp introduced\n".repeat(110));
}

#[test]
fn lexical_shadowing_keeps_caller_and_introduced_identifiers_separate() {
    expanded(
        "(define-syntax outer (syntax-rules [] [(outer x) (when x 1)]))",
        "(fn [when] (outer true))",
        "(fn [when] (if true (let [] 1) ()))",
    );
    expanded(
        "(define-syntax wrap (syntax-rules [] [(wrap x) (let [when f] x)]))",
        "(fn [when] (wrap (when 1)))",
        "(fn [when] (let [when f] (when 1)))",
    );
    expanded(
        "",
        "(let [x (when true 1) when f] (when x))",
        "(let [x (if true (let [] 1) ()) when f] (when x))",
    );
}

#[test]
fn substituted_arguments_keep_caller_span_and_origin() {
    let (code, text) = run(
        "(define-syntax id (syntax-rules [] [(id x) x]))",
        "(id caller)",
        "location",
        100000,
    );
    assert_eq!(code, 0, "{text}");
    assert_eq!(text, "37 4 10 0\n");
}

#[test]
fn deeply_nested_matching_and_expansion_use_bounded_frames() {
    let mut frames = Vec::new();
    for depth in [100, 2000] {
        let nested_pattern = format!("{}x{}", "[".repeat(depth), "]".repeat(depth));
        let nested_input = format!("{}7{}", "[".repeat(depth), "]".repeat(depth));
        let definitions =
            format!("(define-syntax deep (syntax-rules [] [(deep {nested_pattern}) x]))");
        let call = format!("(deep {nested_input})");
        let mut vm = Vm::new(program().clone());
        let start = Instant::now();
        let code = vm
            .run(
                &DefId("test.main".into()),
                &[definitions, call, "render".into(), "100000".into()],
            )
            .unwrap();
        assert_eq!(code, 0, "{}", vm.stdout);
        assert_eq!(vm.stdout, "7\n");
        eprintln!(
            "macro matching depth {depth}: {:?}, {} frames",
            start.elapsed(),
            vm.max_frames
        );
        frames.push(vm.max_frames);
        let mut vm = Vm::new(program().clone());
        let code = vm
            .run(
                &DefId("test.main".into()),
                &["".into(), nested_input, "location".into(), "100000".into()],
            )
            .unwrap();
        assert_eq!(code, 0, "{}", vm.stdout);
        assert_eq!(vm.stdout, format!("37 0 {} 0\n", depth * 2 + 1));
        frames.push(vm.max_frames);
    }
    assert_eq!(
        frames[0], frames[2],
        "matcher frames grew with depth: {frames:?}"
    );
    assert_eq!(
        frames[1], frames[3],
        "expansion frames grew with depth: {frames:?}"
    );
}

#[test]
fn form_groups_shadow_prelude_macros_across_mutual_definitions() {
    let (code, text) = run(
        "",
        "[(cond 1) (define cond f) (when true 1)]",
        "forms",
        100000,
    );
    assert_eq!(code, 0, "{text}");
    assert_eq!(text, "[(cond 1) (define cond f) (if true (let [] 1) ())]\n");
}
