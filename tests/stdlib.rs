#[path = "support/library.rs"]
mod library;

use gneiss::{
    core::{ir::DefId, verify},
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Source(PathBuf);
impl Source {
    fn new(text: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gneiss-stdlib-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let source = Self(dir);
        fs::write(source.path(), text).unwrap();
        source
    }
    fn path(&self) -> PathBuf {
        self.0.join("test.gneiss")
    }
}
impl Drop for Source {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stdlib")
}
fn run(source: &str) -> Vm {
    let file = Source::new(source);
    // This suite retains the Stage 2 span utility checks, now in tools.
    let tools = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools");
    let resolved = resolve::load_with_roots(&file.path(), &[root(), tools]).unwrap();
    let core = infer::infer(&resolved).unwrap();
    verify::verify(&core).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("test.main".into()), &[]).unwrap(), 0);
    vm
}
fn checks(imports: &str, definitions: &str, expressions: &[&str]) {
    let mut source = format!("(module test)\n{imports}\n{definitions}\n(define (assert label value) (if value () (panic label)))\n(define (main args)\n");
    for (i, expression) in expressions.iter().enumerate() {
        source.push_str(&format!("(assert \"check {i}\" {expression})\n"));
    }
    source.push_str("0)");
    run(&source);
}
#[test]
fn all_stdlib_modules_pass_the_trust_boundary() {
    let paths = library::stage0_sources(&root());
    assert!(paths.len() >= 17, "stdlib inventory unexpectedly shrank");
    for path in paths {
        let resolved = resolve::load_with_roots(&path, &[root()]).unwrap();
        let core = infer::infer(&resolved).unwrap();
        verify::verify(&core).unwrap();
        compile::compile(&core).unwrap();
    }
}
#[test]
fn option_and_result_combinators() {
    checks(
        "(import gneiss.option as o) (import gneiss.result as r)",
        r##"
    (define (some n x) (match x [None false] [(Some v) (int= n v)]))
    (define (ok n x) (match x [(Err _) false] [(Ok v) (int= n v)]))
    (define (err n x) (match x [(Err v) (int= n v)] [(Ok _) false]))
    "##,
        &[
            "(some 3 (o.map (+ 1) (Some 2)))",
            "(o.is-none? (o.map (+ 1) None))",
            "(some 3 (o.and-then (fn [x] (Some (+ x 1))) (Some 2)))",
            "(o.is-none? (o.and-then (fn [_] (panic \"lazy\")) None))",
            "(int= 9 (o.unwrap-or 9 None))",
            "(int= 2 (o.unwrap-or 9 (Some 2)))",
            "(int= 9 (o.unwrap-or-else (fn [_] 9) None))",
            "(int= 2 (o.unwrap-or-else (fn [_] (panic \"lazy\")) (Some 2)))",
            "(o.is-some? (Some 1))",
            "(not (o.is-some? None))",
            "(not (o.is-none? (Some 1)))",
            "(some 2 (o.filter (int< 1) (Some 2)))",
            "(o.is-none? (o.filter (int< 3) (Some 2)))",
            "(o.is-none? (o.filter (fn [_] (panic \"lazy\")) None))",
            "(some 7 (o.or-else (fn [_] (Some 7)) None))",
            "(some 2 (o.or-else (fn [_] (panic \"lazy\")) (Some 2)))",
            "(ok 2 (o.ok-or 9 (Some 2)))",
            "(err 9 (o.ok-or 9 None))",
            "(ok 3 (r.map (+ 1) (Ok 2)))",
            "(err 7 (r.map (+ 1) (Err 7)))",
            "(err 8 (r.map-err (+ 1) (Err 7)))",
            "(ok 2 (r.map-err (+ 1) (Ok 2)))",
            "(ok 3 (r.and-then (fn [x] (Ok (+ x 1))) (Ok 2)))",
            "(err 7 (r.and-then (fn [_] (panic \"lazy\")) (Err 7)))",
            "(int= 9 (r.unwrap-or 9 (Err 7)))",
            "(int= 2 (r.unwrap-or 9 (Ok 2)))",
            "(int= 8 (r.unwrap-or-else (+ 1) (Err 7)))",
            "(int= 2 (r.unwrap-or-else (fn [_] (panic \"lazy\")) (Ok 2)))",
            "(r.is-ok? (Ok 2))",
            "(not (r.is-ok? (Err 7)))",
            "(r.is-err? (Err 7))",
            "(not (r.is-err? (Ok 2)))",
            "(some 2 (r.ok (Ok 2)))",
            "(o.is-none? (r.ok (Err 7)))",
            "(some 7 (r.err (Err 7)))",
            "(o.is-none? (r.err (Ok 2)))",
        ],
    );
}
#[test]
fn lexical_character_classes_match_the_seed() {
    // Exhaust the ASCII domain and include non-ASCII scalars, independently
    // deriving expected classes from the lexical contract.
    let mut expressions = Vec::new();
    for c in (0..=127)
        .filter_map(char::from_u32)
        .chain(['é', 'λ', '😀', '\u{a0}'])
    {
        let alnum = c.is_ascii_alphanumeric();
        let expected = [
            ("is-ascii-digit?", c.is_ascii_digit()),
            ("is-ascii-hex?", c.is_ascii_hexdigit()),
            ("is-ascii-upper?", c.is_ascii_uppercase()),
            ("is-ascii-lower?", c.is_ascii_lowercase()),
            ("is-ascii-alpha?", c.is_ascii_alphabetic()),
            ("is-ascii-alnum?", alnum),
            ("is-whitespace?", " \t\n\r".contains(c)),
            (
                "is-ident-start-lower?",
                c.is_ascii_lowercase() || "+-*/<>=~$&|^%".contains(c),
            ),
            (
                "is-ident-cont-lower?",
                alnum || "-_?!'/<>=+*~$&|^%".contains(c),
            ),
            ("is-ident-cont-upper?", alnum || "-_?!".contains(c)),
            ("is-delimiter?", "()[];".contains(c)),
        ];
        for (function, value) in expected {
            expressions.push(format!(
                "(bool= {value} (c.{function} #\\u{{{:x}}}))",
                c as u32
            ));
        }
        let hex = c.to_digit(16).filter(|_| c.is_ascii());
        expressions.push(format!(
            "(match (c.hex-digit-value #\\u{{{:x}}}) [None {}] [(Some n) {}])",
            c as u32,
            hex.is_none(),
            hex.map_or("false".into(), |n| format!("(int= n {n})"))
        ));
    }
    // Keep individual Core trees small while checking every classification.
    for batch in expressions.chunks(120) {
        checks(
            "(import gneiss.char as c)",
            "",
            &batch.iter().map(String::as_str).collect::<Vec<_>>(),
        );
    }
}
#[test]
fn lists_preserve_order_and_fold_direction() {
    checks(
        "(import gneiss.list as l)",
        r##"
    (define xs (l.Cons 1 (l.Cons 2 (l.Cons 3 l.Nil))))
    (define (digits xs) (l.foldl (fn [n x] (+ (* n 10) x)) 0 xs))
    "##,
        &[
            "(l.is-empty? l.empty)",
            "(not (l.is-empty? xs))",
            "(int= 0 (l.len l.empty))",
            "(int= 3 (l.len xs))",
            "(int= 321 (digits (l.rev xs)))",
            "(l.is-empty? (l.rev l.empty))",
            "(int= 123123 (digits (l.append xs xs)))",
            "(int= 123 (digits (l.append l.empty xs)))",
            "(int= 123 (digits (l.append xs l.empty)))",
            "(int= 234 (digits (l.map (+ 1) xs)))",
            "(l.is-empty? (l.map (+ 1) l.empty))",
            "(int= 23 (digits (l.filter (int< 1) xs)))",
            "(l.is-empty? (l.filter (fn [_] false) xs))",
            "(int= 123 (digits xs))",
            "(int= 7 (l.foldl + 7 l.empty))",
            "(int= 2 (l.foldr - 0 xs))",
            "(int= 7 (l.foldr - 7 l.empty))",
        ],
    );
}
#[test]
fn vectors_cover_all_utilities_and_builder_order() {
    checks("(import gneiss.vec as v) (import gneiss.option as o)", r##"
    (define (eq xs ys) (and (int= (vec-len xs) (vec-len ys)) (v.all? (fn [p] (let [(Pair a b) p] (int= a b))) (v.zip xs ys))))
    (define (some n x) (match x [None false] [(Some v) (int= n v)]))
    "##, &[
        "(v.is-empty? v.empty)", "(not (v.is-empty? [1]))", "(eq [7] (v.singleton 7))", "(int= 2 (v.len [4 5]))", "(int= 5 (v.get 1 [4 5]))",
        "(some 4 (v.get-opt 0 [4]))", "(o.is-none? (v.get-opt -1 [4]))", "(o.is-none? (v.get-opt 1 [4]))",
        "(some 4 (v.first [4 5]))", "(some 5 (v.last [4 5]))", "(o.is-none? (v.first []))", "(o.is-none? (v.last []))",
        "(eq [2 3] (v.map (+ 1) [1 2]))", "(eq [] (v.map (+ 1) []))",
        "(eq [10 21] (v.map-indexed + [10 20]))", "(int= 123 (v.fold (fn [n x] (+ (* n 10) x)) 0 [1 2 3]))",
        "(int= 32 (v.fold-indexed (fn [acc i x] (+ acc (+ i x))) 1 [10 20]))",
        "(eq [2 3] (v.filter (int< 1) [1 2 3]))", "(eq [] (v.filter (fn [_] false) [1]))",
        "(eq [20 30] (v.filter-map (fn [x] (if (int< 1 x) (Some (* 10 x)) None)) [1 2 3]))",
        "(eq [1 1 2 2] (v.flat-map (fn [x] [x x]) [1 2]))", "(eq [] (v.flat-map (fn [_] []) [1]))",
        "(v.any? (int= 2) [1 2])", "(not (v.any? (fn [_] (panic \"empty\")) []))",
        "(v.all? (int< 0) [1 2])", "(v.all? (fn [_] (panic \"empty\")) [])", "(not (v.all? (int< 1) [1 2]))",
        "(some 2 (v.find (int< 1) [1 2 3]))", "(o.is-none? (v.find (int< 9) [1]))",
        "(eq [3 2 1] (v.rev [1 2 3]))", "(eq [] (v.rev []))", "(eq [2 3] (v.slice 1 3 [1 2 3 4]))",
        "(eq [1 2 3] (v.concat [1] [2 3]))", "(eq [1 2 3] (v.concat-all [[1] [] [2 3]]))", "(eq [] (v.concat-all []))",
        "(eq [2 3 4] (v.range 2 5))", "(eq [] (v.range 3 3))", "(eq [] (v.range 5 2))",
        "(int= 1 (v.len (v.zip [1 2] [3])))", "(v.is-empty? (v.zip [] [3]))",
        "(eq [1 2 3] (v.from-list (v.to-list [1 2 3])))", "(eq [] (v.from-list (v.to-list [])))",
        "(eq [] (v.builder-finish v.builder-empty))",
        "(eq [1 2 3 4 5 6 7] (~> v.builder-empty (v.builder-push 1) (v.builder-push-all [2 3 4]) (v.builder-push-all []) (v.builder-push 5) (v.builder-push-all [6 7]) v.builder-finish))",
        "(v.any? (fn [x] (if (int= x 1) true (panic \"short circuit\"))) [1 2])",
        "(not (v.all? (fn [x] (if (int= x 1) false (panic \"short circuit\"))) [1 2]))",
    ]);
}
#[test]
fn strings_are_utf8_safe_and_escape_canonical_literals() {
    checks(
        "(import gneiss.str as s) (import gneiss.option as o)",
        r##"
    (define (some n x) (match x [None false] [(Some v) (int= n v)]))
    "##,
        &[
            r##"(s.is-empty? s.empty)"##,
            r##"(not (s.is-empty? "é"))"##,
            r##"(int= 6 (s.byte-len "é😀"))"##,
            r##"(int= 195 (s.byte-at 0 "é"))"##,
            r##"(str= "😀" (s.slice-bytes 2 6 "é😀"))"##,
            r##"(s.starts-with? "é" "é😀")"##,
            r##"(s.ends-with? "😀" "é😀")"##,
            r##"(s.starts-with? "" "")"##,
            r##"(s.ends-with? "" "")"##,
            r##"(not (s.starts-with? "é" "ê"))"##,
            r##"(not (s.ends-with? "é" "😀"))"##,
            r##"(str= "a\r" (vec-get 0 (s.split-lines "a\r")))"##,
            r##"(int= 1 (vec-len (s.split-lines "\n")))"##,
            r##"(str= "" (vec-get 0 (s.split-lines "\n")))"##,
            r##"(not (s.starts-with? "é😀x" "é😀"))"##,
            r##"(not (s.ends-with? "x" "é😀"))"##,
            r##"(s.contains-char? #\u{1f600} "é😀")"##,
            r##"(not (s.contains-char? #\x ""))"##,
            r##"(some 2 (s.index-of-byte 120 "éx"))"##,
            r##"(o.is-none? (s.index-of-byte 120 "é"))"##,
            r##"(str= "a|b||é" (s.join "|" (s.split-lines "a\r\nb\n\né\n")))"##,
            r##"(int= 0 (vec-len (s.split-lines "")))"##,
            r##"(str= "" (s.join "," []))"##,
            r##"(str= "é" (s.join "," ["é"]))"##,
            r##"(str= "é😀é😀é😀" (s.repeat 3 "é😀"))"##,
            r##"(str= "" (s.repeat 0 "x"))"##,
            r##"(str= "" (s.repeat -3 "x"))"##,
            r##"(str= "é" (s.repeat 1 "é"))"##,
            r##"(str= "abababab" (s.repeat 4 "ab"))"##,
            r##"(str= "xxxxx" (s.repeat 5 "x"))"##,
            r##"(str= "" (s.repeat 1000000 ""))"##,
            r##"(str= "é 😀" (s.trim " \t\r\né 😀 \n"))"##,
            r##"(str= "" (s.trim " \r\n\t"))"##,
            r##"(str= "\u{a0}" (s.trim "\u{a0}"))"##,
            r##"(str= "\"é😀\\n\\r\\t\\0\\\\\\\"\\u{1}\\u{7f}\\u{85}\"" (s.escape-string "é😀\n\r\t\0\\\"\u{1}\u{7f}\u{85}"))"##,
            r##"(str= "\"\"" (s.escape-string ""))"##,
            r##"(str= "#\\space" (s.escape-char #\space))"##,
            r##"(str= "#\\newline" (s.escape-char #\newline))"##,
            r##"(str= "#\\tab" (s.escape-char #\tab))"##,
            r##"(str= "#\\return" (s.escape-char #\return))"##,
            r##"(str= "#\\\\" (s.escape-char #\\))"##,
            r##"(str= "#\\u{28}" (s.escape-char #\u{28}))"##,
            r##"(str= "#\\é" (s.escape-char #\é))"##,
            r##"(str= "" (s.builder-finish s.builder-empty))"##,
            r##"(str= "aé😀\nz" (~> s.builder-empty (s.builder-push "a") (s.builder-push-char #\é) (s.builder-push-line "😀") (s.builder-push "z") s.builder-finish))"##,
        ],
    );
}
#[test]
fn spans_track_scalar_columns_and_render_diagnostics() {
    checks(
        "(import gneiss.span as s)",
        r##"
    (define file (s.source-file 7 "unicode.gneiss" "aé😀\r\nx\n"))
    (define index (s.source-file-lines file))
    (define (pos line col offset) (let [p (s.offset->pos index offset)] (and (int= line (s.pos-line p)) (int= col (s.pos-col p)))))
    (define diag (s.Diagnostic (s.Span 7 1 7) "bad"))
    "##,
        &[
            "(pos 1 1 -3)",
            "(pos 1 1 0)",
            "(pos 1 2 1)",
            "(pos 1 2 2)",
            "(pos 1 3 3)",
            "(pos 1 4 7)",
            "(pos 2 1 9)",
            "(pos 3 1 11)",
            "(pos 3 1 999)",
            r##"(str= "aé😀\r\nx\n" (s.line-index-text index))"##,
            "(int= 3 (vec-len (s.line-index-starts index)))",
            "(int= 9 (vec-get 1 (s.line-index-starts index)))",
            r##"(str= "unicode.gneiss:1:2: bad\naé😀\n ^^" (s.format-diagnostic file diag))"##,
            r##"(str= "unicode.gneiss:1:3: multi\naé😀\n  ^" (s.format-diagnostic file (s.Diagnostic (s.Span 7 3 10) "multi")))"##,
            r##"(str= "unicode.gneiss:2:1: empty\nx\n^" (s.format-diagnostic file (s.Diagnostic (s.Span 7 9 9) "empty")))"##,
            r##"(str= "unicode.gneiss:3:1: eof\n\n^" (s.format-diagnostic file (s.Diagnostic (s.Span 7 999 1000) "eof")))"##,
            r##"(str= "empty:1:1: bad\n\n^" (s.format-diagnostic (s.source-file 8 "empty" "") (s.Diagnostic (s.Span 8 0 0) "bad")))"##,
            r##"(str= "unicode.gneiss:1:2: bad\naé😀\n ^^" (s.format-diagnostic-in (int-map-insert 7 file int-map-empty) diag))"##,
            r##"(str= "file 7:1..7: bad" (s.format-diagnostic-in int-map-empty diag))"##,
            "(int= 1 (s.pos-line (s.offset->pos (s.build-line-index \"\") 0)))",
            "(int= 7 (s.source-file-id file))",
            "(int= 7 (s.span-file-id (s.diagnostic-span diag)))",
            "(int= 1 (s.span-start (s.diagnostic-span diag)))",
            "(int= 7 (s.span-end (s.diagnostic-span diag)))",
            r##"(str= "bad" (s.diagnostic-message diag))"##,
        ],
    );
}
#[test]
fn s2_p3_external_cli_imports_stdlib() {
    let file = Source::new(
        r##"(module test)
      (import gneiss.vec as v) (import gneiss.str as s)
      (define (main args) (io-println (s.join "," (v.map int->str (v.range 1 4)))) 0)"##,
    );
    let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .env_remove("GNEISS_FRONTEND")
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .env_remove("GNEISS_CACHE_DIR")
        .env("GNEISS_NO_CACHE", "1")
        .args(["run", "--root"])
        .arg(root())
        .arg(file.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert_eq!(output.stdout, b"1,2,3\n");
    assert!(output.stderr.is_empty(), "{output:?}");
}
#[test]
fn s2_p4_builders_and_lists_scale_with_bounded_frames() {
    let vm = run(r##"(module test)
      (import gneiss.vec as v) (import gneiss.str as s) (import gneiss.list as l)
      (define (assert b) (if b () (panic "scale invariant")))
      (define (vectors i b) (if (int= i 10000) (v.builder-finish b) (vectors (+ i 1) (v.builder-push i b))))
      (define (strings i b) (if (int= i 10000) (s.builder-finish b) (strings (+ i 1) (s.builder-push (if (int= (mod i 2) 0) "é" "😀") b))))
      (define (main args)
        (let [xs (vectors 0 v.builder-empty)
              text (strings 0 s.builder-empty)
              ls (v.to-list (v.range 0 5000))
              mapped (l.map (+ 1) ls)
              filtered (l.filter (fn [x] (int= (mod x 2) 0)) ls)]
          (assert (int= (v.len xs) 10000))
          (assert (v.all? (fn [p] (let [(Pair i x) p] (int= i x))) (v.zip (v.range 0 10000) xs)))
          (assert (int= (s.byte-len text) 30000))
          (assert (str= text (s.repeat 5000 "é😀")))
          (assert (int= (l.len ls) 5000))
          (assert (int= (l.len (l.rev ls)) 5000))
          (assert (int= (l.len (l.append ls ls)) 10000))
          (assert (int= (l.len filtered) 2500))
          (assert (int= (l.foldl + 0 mapped) 12502500))
          (assert (int= (l.foldr + 0 mapped) 12502500))
          0))"##);
    assert!(
        vm.max_frames <= 32,
        "stack grew to {} frames",
        vm.max_frames
    );
}
