//! Parser behavior uses the shipped self-hosted frontend, including imported macros.
use gneiss::{
    core::{ir::DefId, sexp::parse_core},
    vm::{bytecode::Program, compile, vm::Vm},
};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::{Duration, Instant},
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-parse-{}-{}",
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
        fs::write(&path, SOURCE).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
            .args([
                "emit-core",
                "--sysroot",
                env!("CARGO_MANIFEST_DIR"),
                "--root",
            ])
            .arg(&temp.0)
            .arg(&path)
            .env("GNEISS_FRONTEND", "self-hosted")
            .env_remove("GNEISS_HOME")
            .env_remove("GNEISS_LIB")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let core = parse_core(0, &String::from_utf8(output.stdout).unwrap()).unwrap();
        let program = compile::compile(&core).unwrap();
        eprintln!(
            "parser acceptance self-hosted compilation: {:?}",
            start.elapsed()
        );
        program
    })
}

fn run(name: &str, args: &[String]) -> Duration {
    let mut vm = Vm::new(program().clone());
    vm.initialize().unwrap();
    let start = Instant::now();
    assert_eq!(vm.run(&DefId(format!("test.{name}")), args).unwrap(), 0);
    let elapsed = start.elapsed();
    assert!(vm.max_frames < 128, "{} parser VM frames", vm.max_frames);
    eprintln!("parser {name} execution: {elapsed:?}");
    elapsed
}

#[test]
fn core_combinators_and_applicative_pipeline() {
    run("core", &[]);
}
#[test]
fn character_byte_scanning_and_whitespace() {
    run("scanning", &[]);
}
#[test]
fn backtracking_commit_and_repetition_progress() {
    run("backtracking", &[]);
}
#[test]
fn exact_error_locations_context_and_formatting() {
    run("errors", &[]);
}
#[test]
fn recursive_grammar_and_hygienic_imported_macros() {
    run("recursive", &[]);
}
#[test]
fn real_world_command_sequence() {
    run("commands", &[]);
}
#[test]
fn thousands_of_tokens_scale_linearly() {
    for count in [2500, 5000] {
        run("scale", &["123 ".repeat(count), count.to_string()]);
    }
}

const SOURCE: &str = r#"
(module test)
(import gneiss.parse as p)
(import gneiss.parse [let-parse])
(import gneiss.char as c)
(import gneiss.vec as v)
(import gneiss.str as s)

(define (assert message ok) (if ok () (panic message)))
(define (unwrap result) (match result [(Ok value) value] [(Err err) (panic (p.format-error err))]))
(define (same eq xs ys)
  (and (int= (v.len xs) (v.len ys))
    (v.all? (fn [pair] (let [(Pair x y) pair] (eq x y))) (v.zip xs ys))))
(define (ok eq expected parser input) (eq expected (unwrap (p.parse-string parser input))))
(define (prefix eq expected rest parser input)
  (let [(Pair got suffix) (unwrap (p.parse-prefix parser input))]
    (and (eq expected got) (str= rest suffix))))
(define (some eq expected got) (match got [(Some value) (eq expected value)] [None false]))
(define (pair-eq x y) (let [(Pair a b) x (Pair c d) y] (and (int= a c) (int= b d))))
(define (option-eq eq a b) (match a [None (match b [None true] [_ false])] [(Some x) (some eq x b)]))
(define (error expected-offset expected-message parser input)
  (match (p.parse-string parser input)
    [(Ok _) false]
    [(Err e) (and (int= expected-offset (p.parse-error-offset e))
                 (str= expected-message (p.parse-error-message e)))]))

(define (core args)
  (assert "pure" (ok int= 7 (p.pure 7) ""))
  (assert "fail" (error 0 "no" (p.fail "no") ""))
  (assert "map" (ok int= 8 (p.map (fn [n] (+ n 1)) p.uint) "7"))
  (assert "map2" (ok int= 3 (p.map2 + (p.keep-left p.uint (p.char #\,)) p.uint) "1,2"))
  (assert "and-then" (ok str= "xyz" (p.and-then p.take (p.keep-left p.uint (p.char #\:))) "3:xyz"))
  (assert "apply" (ok int= 6 (p.apply (p.pure (fn [n] (* n 2))) p.uint) "3"))
  (assert "keep/skip pipeline"
    (ok pair-eq (Pair 4 -2)
      (~> (p.pure Pair) (p.keep p.int) (p.skip (p.char #\,)) (p.keep p.int)) "4,-2"))
  (assert "keep-left" (ok int= 7 (p.keep-left p.uint (p.char #\!)) "7!"))
  (assert "keep-right" (ok int= 7 (p.keep-right (p.char #\!) p.uint) "!7"))
  (assert "both" (ok pair-eq (Pair 1 2) (p.both (p.keep-left p.uint (p.char #\,)) p.uint) "1,2"))
  (assert "alt" (ok str= "ab" (p.alt (p.string "ac") (p.string "ab")) "ab"))
  (assert "choice" (ok int= 2 (p.choice [(p.keep-right (p.char #\a) (p.pure 1)) (p.keep-right (p.char #\b) (p.pure 2))]) "b"))
  (assert "option" (ok int= 9 (p.option 9 p.uint) ""))
  (assert "optional some" (ok (option-eq int=) (Some 12) (p.optional p.uint) "12"))
  (assert "optional none" (match (unwrap (p.parse-string (p.optional p.uint) "")) [None true] [_ false]))
  (assert "many" (ok (same int=) [1 2 3] (p.many (p.lexeme p.uint)) "1 2 3 "))
  (assert "many empty" (ok (same int=) [] (p.many p.uint) ""))
  (assert "many1" (ok (same int=) [1 2] (p.many1 (p.lexeme p.uint)) "1 2"))
  (assert "many1 empty" (error 0 "expected at least one matching character" (p.many1 p.uint) ""))
  (assert "count" (ok (same char=) [#\a #\b #\c] (p.count 3 p.any-char) "abc"))
  (assert "count zero" (ok (same char=) [] (p.count 0 p.any-char) ""))
  (assert "count negative" (ok (same char=) [] (p.count -1 p.any-char) ""))
  (assert "sep-by" (ok (same int=) [1 2 3] (p.sep-by (p.char #\,) p.uint) "1,2,3"))
  (assert "sep-by empty" (ok (same int=) [] (p.sep-by (p.char #\,) p.uint) ""))
  (assert "sep-by1" (ok (same int=) [4] (p.sep-by1 (p.char #\,) p.uint) "4"))
  (assert "sep-by1 empty" (error 0 "expected at least one matching character" (p.sep-by1 (p.char #\,) p.uint) ""))
  (assert "many-till" (ok (same char=) [#\a #\b] (p.many-till (p.string "END") p.any-char) "abEND"))
  (assert "between" (ok int= 42 (p.between (p.char #\() (p.char #\)) p.uint) "(42)"))
  (assert "skip-many" (ok bool= true (p.keep-right (p.skip-many (p.char #\a)) p.at-end?) "aaa"))
  (assert "at-end" (prefix bool= false "a" p.at-end? "a"))
  (assert "end-of-input" (error 0 "expected end of input" p.end-of-input "a"))
  0)

(define (scanning args)
  (assert "peek-byte" (prefix (option-eq int=) (Some 97) "a" p.peek-byte "a"))
  (assert "peek-char" (prefix (option-eq char=) (Some #\😀) "😀" p.peek-char "😀"))
  (assert "peek-byte empty" (match (unwrap (p.parse-string p.peek-byte "")) [None true] [_ false]))
  (assert "peek-char empty" (match (unwrap (p.parse-string p.peek-char "")) [None true] [_ false]))
  (assert "any-byte" (ok int= 97 p.any-byte "a"))
  (assert "UTF8 bytes" (ok (same int=) [195 169] (p.count 2 p.any-byte) "é"))
  (assert "any-char" (ok (same char=) [#\é #\λ #\😀] (p.count 3 p.any-char) "éλ😀"))
  (assert "satisfy" (ok char= #\9 (p.satisfy c.is-ascii-digit?) "9"))
  (assert "satisfy-byte" (ok int= 90 (p.satisfy-byte (fn [b] (int= b 90))) "Z"))
  (assert "not-char" (ok char= #\λ (p.not-char #\a) "λ"))
  (assert "string UTF8" (ok str= "é😀" (p.string "é😀") "é😀"))
  (assert "string empty" (prefix str= "" "x" (p.string "") "x"))
  (assert "take scalars" (prefix str= "é😀" "x" (p.take 2) "é😀x"))
  (assert "take short" (error 0 "not enough input for take" (p.take 2) "é"))
  (assert "take-while" (prefix str= "123" "!" (p.take-while c.is-ascii-digit?) "123!"))
  (assert "take-while1" (ok str= "12" (p.take-while1 c.is-ascii-digit?) "12"))
  (assert "take-till" (prefix str= "éab" ",rest" (p.take-till (fn [c] (char= c #\,))) "éab,rest"))
  (assert "skip-while" (prefix bool= false "!" (p.keep-right (p.skip-while c.is-ascii-digit?) p.at-end?) "123!"))
  (assert "spaces" (ok bool= true (p.keep-right p.spaces p.at-end?) " \t\r\n"))
  (assert "spaces1" (ok bool= true (p.keep-right p.spaces1 p.at-end?) "\n"))
  (assert "spaces1 empty" (error 0 "unexpected end of input" p.spaces1 ""))
  (assert "hspace" (prefix bool= false "\n" (p.keep-right p.hspace p.at-end?) " \t\n"))
  (assert "LF" (ok bool= true (p.keep-right p.newline p.at-end?) "\n"))
  (assert "CRLF" (ok bool= true (p.keep-right p.newline p.at-end?) "\r\n"))
  (assert "uint max" (ok int= 9223372036854775807 p.uint "9223372036854775807"))
  (assert "uint overflow" (error 19 "integer out of range: 9223372036854775808" p.uint "9223372036854775808"))
  (assert "int min" (ok int= -9223372036854775808 p.int "-9223372036854775808"))
  (assert "int plus" (ok int= 12 p.int "+12"))
  (assert "int negative" (ok int= -12 p.int "-12"))
  (assert "lexeme" (ok int= 7 (p.lexeme p.int) "7 \n"))
  0)

(define (backtracking args)
  (let [branch (p.keep-right (p.string "ab") (p.string "c"))
        committed (p.keep-right (p.string "ab") (p.keep-right p.commit (p.string "c")))]
    (assert "consumption backtracks" (ok str= "abd" (p.alt branch (p.string "abd")) "abd"))
    (assert "commit blocks alt" (error 2 "expected \"c\"" (p.alt committed (p.string "abd")) "abd"))
    (assert "commit blocks choice" (error 2 "expected \"c\"" (p.choice [committed (p.string "abd")]) "abd"))
    (assert "commit blocks option" (error 2 "expected \"c\"" (p.option "fallback" committed) "abd"))
    (assert "commit blocks optional" (error 2 "expected \"c\"" (p.optional committed) "abd"))
    (assert "commit blocks many" (error 2 "expected \"c\"" (p.many committed) "abd"))
    (assert "commit blocks skip-many" (error 2 "expected \"c\"" (p.skip-many committed) "abd")))
  (assert "successful committed repetition stops normally"
    (ok (same str=) ["abc"]
      (p.many (p.keep-left (p.string "abc") p.commit)) "abc"))
  (assert "successful committed skip-many stops normally"
    (ok bool= true
      (p.keep-right (p.skip-many (p.keep-left (p.string "abc") p.commit)) p.at-end?) "abc"))
  ;; Successful repetitions must retain commitment for a later enclosing failure.
  (let [item (p.keep-left (p.string "abc") p.commit)]
    (assert "many success preserves commit"
      (error 3 "later" (p.alt (p.keep-right (p.many item) (p.fail "later")) (p.pure "fallback")) "abc"))
    (assert "skip-many success preserves commit"
      (error 3 "later" (p.alt (p.keep-right (p.skip-many item) (p.fail "later")) (p.pure "fallback")) "abc"))
    (assert "sep-by1 success preserves commit"
      (error 3 "later" (p.alt (p.keep-right (p.sep-by1 (p.char #\,) item) (p.fail "later")) (p.pure "fallback")) "abc")))
  (assert "sep-by1 committed separator failure blocks fallback"
    (error 2 "expected at least one matching character"
      (p.alt (p.sep-by1 (p.keep-left (p.char #\,) p.commit) p.uint) (p.pure [])) "1,x"))
  (assert "sep-by1 successful separator preserves commit"
    (error 3 "later"
      (p.alt (p.keep-right (p.sep-by1 (p.keep-left (p.char #\,) p.commit) p.uint) (p.fail "later"))
        (p.pure "fallback")) "1,2"))
  (let [item (p.alt (p.string "a") (p.keep-left (p.string "b") p.commit))]
    (assert "sep-by1 second item preserves commit"
      (error 3 "later"
        (p.alt (p.keep-right (p.sep-by1 (p.char #\,) item) (p.fail "later")) (p.pure "fallback")) "a,b"))
    (assert "many1 second item preserves commit"
      (error 2 "later"
        (p.alt (p.keep-right (p.many1 item) (p.fail "later")) (p.pure "fallback")) "ab")))
  (assert "minus without digit backtracks" (ok str= "-x" (p.alt (p.map int->str p.int) (p.string "-x")) "-x"))
  (assert "minus prefix error" (error 1 "expected at least one matching character" p.int "-x"))
  (assert "many zero progress" (ok (same int=) [] (p.many (p.pure 1)) ""))
  (assert "many1 zero progress" (ok (same int=) [1] (p.many1 (p.pure 1)) ""))
  (assert "skip-many zero progress" (ok bool= true (p.keep-right (p.skip-many (p.pure 1)) p.at-end?) ""))
  (assert "many-till zero progress" (error 0 "many-till item made no progress" (p.many-till (p.char #\!) (p.pure 1)) "a"))
  (assert "sep-by trailing separator backtracks" (prefix (same int=) [1] "," (p.sep-by1 (p.char #\,) p.uint) "1,"))
  (assert "empty choice" (error 0 "no choice matched" (p.choice []) ""))
  (assert "choice furthest error" (error 2 "deep" (p.choice [(p.keep-right (p.take 2) (p.fail "deep")) (p.fail "shallow")]) "abc"))
  (assert "choice tie first" (error 0 "first" (p.choice [(p.fail "first") (p.fail "second")]) ""))
  0)

(define (check-location input offset line col expected)
  (match (p.parse-string (p.label "outer" (p.label "inner" (p.keep-right (p.take 4) (p.fail "bad")))) input)
    [(Ok _) false]
    [(Err e)
      (and (int= offset (p.parse-error-offset e))
        (and (int= line (p.parse-error-line e))
          (and (int= col (p.parse-error-col e))
            (and (same str= ["outer" "inner"] (p.parse-error-context e))
              (str= expected (p.format-error e))))))]))
(define (errors args)
  (assert "LF exact error" (check-location "a\néλ!" 6 2 3 "line 2, col 3: bad (in outer > inner)"))
  (assert "CRLF exact error" (check-location "\r\né😀!" 8 2 3 "line 2, col 3: bad (in outer > inner)"))
  (assert "first line scalars" (check-location "éλ😀a!" 9 1 5 "line 1, col 5: bad (in outer > inner)"))
  (assert "unlabelled formatting"
    (match (p.parse-string (p.fail "oops") "")
      [(Err e)
        (and (int= 0 (p.parse-error-offset e))
          (and (str= "oops" (p.parse-error-message e))
            (str= "line 1, col 1: oops" (p.format-error e))))]
      [_ false]))
  0)

(define (expression unit)
  (p.alt p.int
    (p.between (p.char #\() (p.char #\))
      (p.map2 + (p.keep-left (p.lazy expression) (p.char #\+)) (p.lazy expression)))))
(define (recursive args)
  (assert "recursive lazy grammar" (ok int= 15 (p.lazy expression) "((1+2)+(3+(4+5)))"))
  (assert "qualified hygienic let-parse"
    (let [pure (fn [_] (panic "captured pure")) and-then (fn [_ _] (panic "captured bind"))]
      (ok int= 5 (p.let-parse [x p.int _ (p.char #\,) y p.int] (+ x y)) "2,3")))
  (assert "selective hygienic let-parse"
    (let [pure (fn [_] (panic "captured pure")) and-then (fn [_ _] (panic "captured bind")) x 100]
      (ok int= 9 (let-parse [x p.int] (+ x 2)) "7")))
  (assert "destructuring let-parse with multiple body expressions"
    (ok int= 5
      (let-parse [(Pair a b) (p.both (p.keep-left p.int (p.char #\,)) p.int)]
        (define sum (+ a b))
        (assert "destructured first binding" (int= a 2))
        sum)
      "2,3"))
  (assert "empty let-parse" (ok int= 8 (let-parse [] 8) ""))
  0)

(define-type Command (Note Int) (Multiply Int) (Divide Int) (Slide Int Int) Oct Backspace)
(define command
  (p.between (p.char #\[) (p.char #\])
    (p.choice [
      (p.map2 Slide (p.keep-left p.uint (p.string "->")) p.uint)
      (p.map Note p.uint)
      (p.keep-right (p.char #\*) (p.map Multiply p.uint))
      (p.keep-right (p.char #\/) (p.map Divide p.uint))
      (p.keep-right (p.string "oct") (p.pure Oct))
      (p.keep-right (p.string "bksp") (p.pure Backspace))])))
(define (command-code command)
  (match command [(Note n) n] [(Multiply n) (* n 10)] [(Divide n) (- 0 n)]
    [(Slide x y) (+ (* x 100) y)] [Oct 1000] [Backspace 2000]))
(define (commands args)
  (assert "command sequence"
    (ok (same int=) [9 90 -2 109 1000 2000]
      (p.map (v.map command-code) (p.many1 (p.lexeme command)))
      "[9] [*9] [/2] [1->9] [oct] [bksp]"))
  0)
(define (scale args)
  (let [values (unwrap (p.parse-string (p.many1 (p.lexeme p.uint)) (v.get 0 args)))
        expected (match (str->int (v.get 1 args)) [(Some n) n] [None (panic "expected count")])]
    (assert "scale count" (int= (v.len values) expected))
    (assert "scale sum" (int= (v.sum values) (* expected 123))))
  0)
(define (main args) 0)
"#;
