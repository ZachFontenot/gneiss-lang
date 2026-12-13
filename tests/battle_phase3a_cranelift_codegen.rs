//! Phase 3a differential tests: compile the same verified Core to bytecode and
//! a linked host executable. Native stderr carries an extra stats trailer.
use gneiss::{
    backend::{cranelift, link, lower, perceus},
    core::{ir::*, verify},
    diag::{render_diagnostic, Diagnostic},
    live::{Frontend, SelfHostedFrontend},
    project,
    resolve::{self, SourceFile},
    span::Span,
    types::infer,
    vm::{compile, host_io::LiveHostIo, vm::Vm},
};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss phase3a {} {}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, text).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Program {
    core: CoreProgram,
    entry: DefId,
    sources: Vec<SourceFile>,
}

impl Program {
    fn seed(entry: &Path) -> Self {
        let resolved = resolve::load_with_roots(entry, &[]).unwrap();
        Self {
            core: infer::infer(&resolved)
                .unwrap_or_else(|err| panic!("{}", render_diagnostic(&err, &resolved.sources))),
            entry: DefId(format!("{}.main", resolved.entry)),
            sources: resolved.sources,
        }
    }

    fn build(&self, dir: &Scratch) -> PathBuf {
        let start = Instant::now();
        let lir = lower::lower_program(&self.core).unwrap();
        let owned = perceus::perceus_pass(&lir).unwrap();
        let object = cranelift::emit(&owned, &self.entry, &self.sources).unwrap();
        let executable = dir.0.join("linked Gneiss program");
        link::link(&object, &executable).unwrap();
        eprintln!("{} native build: {:?}", self.entry.0, start.elapsed());
        executable
    }

    fn compare(&self, exe: &Path, args: &[&str], stdout: &str, expected: Expected<'_>) {
        let start = Instant::now();
        let mut vm = Vm::new(compile::compile(&self.core).unwrap());
        vm.set_host_io(Rc::new(LiveHostIo));
        let result = vm.run(
            &self.entry,
            &args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>(),
        );
        let vm_time = start.elapsed();
        let (code, trap_span) = match expected {
            Expected::Return(value) => {
                assert_eq!(result.unwrap(), value);
                (i32::from(u8::try_from(value).unwrap_or(1)), None)
            }
            Expected::Trap { file, site, reason } => {
                let (file_id, src) = self
                    .sources
                    .iter()
                    .enumerate()
                    .find(|(_, src)| src.path.file_name().unwrap() == file)
                    .unwrap();
                let start = src.text.find(site).unwrap();
                assert_eq!(src.text.rfind(site), Some(start), "ambiguous origin {site}");
                let origin = Span::new(file_id as u32, start, start + site.len());
                let trap = result.unwrap_err();
                assert!(trap.message.contains(reason), "{trap:?}");
                assert_eq!(trap.span, origin, "{trap:?}");
                vm.stderr.push_str(&render_diagnostic(
                    &Diagnostic::new(trap.span, trap.message).with_title("RUNTIME TRAP"),
                    &self.sources,
                ));
                vm.stderr.push('\n');
                (1, Some(origin))
            }
        };
        assert_eq!(vm.stdout, stdout);
        let start = Instant::now();
        let native = Command::new(exe)
            .args(args)
            .env("GNEISS_RT_STATS", "1")
            .output()
            .unwrap();
        eprintln!(
            "{} {args:?} VM: {vm_time:?}; native: {:?}",
            self.entry.0,
            start.elapsed()
        );
        let stderr = std::str::from_utf8(&native.stderr).unwrap();
        assert_eq!(
            native.status.code(),
            Some(code),
            "status: {}; stderr: {stderr}; VM stderr: {}",
            native.status,
            vm.stderr
        );
        assert_eq!(native.stdout, vm.stdout.as_bytes());
        let (err, counters) = stderr
            .rsplit_once("reuse_hits=")
            .unwrap_or_else(|| panic!("missing stats: {stderr}"));
        let (hits, live) = counters.split_once(" live_allocs=").unwrap();
        let _: u64 = hits.parse().unwrap();
        let trailer = trap_span.map_or_else(String::new, |span| {
            format!("trap_span={}:{}..{}\n", span.file_id, span.start, span.end)
        });
        // Compare stderr and the full native origin even when an RC regression
        // also affects the same execution.
        assert_eq!(
            (err, live),
            (format!("{}{trailer}", vm.stderr).as_str(), "0\n"),
            "native stderr: {stderr}"
        );
    }
}

enum Expected<'a> {
    Return(i64),
    Trap {
        file: &'a str,
        site: &'a str,
        reason: &'a str,
    },
}

fn division_at<'a>(file: &'a str, site: &'a str) -> Expected<'a> {
    Expected::Trap {
        file,
        site,
        reason: "division by zero",
    }
}

fn run(source: &str, stdout: &str, expected: Expected<'_>) {
    let dir = Scratch::new();
    let program = Program::seed(&dir.write("test.gneiss", source));
    program.compare(&program.build(&dir), &[], stdout, expected);
}

fn ints(arity: usize) -> String {
    format!("{}Int", "Int -> ".repeat(arity))
}

fn digits(params: &str) -> String {
    params
        .split_whitespace()
        .fold("0".into(), |acc, param| format!("(+ (* {acc} 10) {param})"))
}

#[test]
fn self_tail_loop_preserves_both_fuel_trap_sites() {
    let source = r#"(module test)
(decl spin : Int -> String -> String)
(define (spin n payload)
  (if (int= n 0) payload (spin (- n 1) payload)))
(decl main : [String] -> Int)
(define (main args) (str-byte-len (spin 4 "owned")))
"#;
    let dir = Scratch::new();
    let program = Program::seed(&dir.write("test.gneiss", source));
    let exe = program.build(&dir);
    let definition = "(define (spin n payload)\n  (if (int= n 0) payload (spin (- n 1) payload)))";
    for (fuel, site) in [(12, "(spin (- n 1) payload)"), (13, definition)] {
        let output = Command::new(&exe)
            .env("GNEISS_FUEL", fuel.to_string())
            .env("GNEISS_RT_STATS", "1")
            .output()
            .unwrap();
        let stderr = std::str::from_utf8(&output.stderr).unwrap();
        let start = source.find(site).unwrap();
        let end = start + site.len();
        assert_eq!(output.status.code(), Some(1), "{stderr}");
        assert!(stderr.contains("execution fuel exhausted"), "{stderr}");
        assert!(
            stderr.contains(&format!("trap_span=0:{start}..{end}\n")),
            "{stderr}"
        );
        assert!(stderr.ends_with("live_allocs=0\n"), "{stderr}");
    }
}

#[test]
fn mixed_arity_direct_tail_stack_arguments() {
    let wide = "n a b c d e f g h i j k";
    run(
        &format!(
            r#"(module test)
(decl nine : {})
(define (nine a b c d e f g h i) {})
(decl sixteen : {})
(define (sixteen a b c d e f g h i j k l m n o p) {})
(decl wide : {})
(define (wide {wide})
  (if (int= n 0)
    (sixteen a b c d e f g h i j k 2 3 4 5 6)
    (narrow (- n 1) k)))
(decl narrow : Int -> Int -> Int)
(define (narrow n last)
  (wide n 1 2 3 4 5 6 7 8 9 0 (if (int= last 1) 7 1)))
(decl main : [String] -> Int)
(define (main args)
  (io-println (int->str (nine 9 8 7 6 5 4 3 2 1)))
  (io-println (int->str (wide 100000 1 2 3 4 5 6 7 8 9 0 1)))
  73)"#,
            ints(9),
            digits("a b c d e f g h i"),
            ints(16),
            digits("a b c d e f g h i j k l m n o p"),
            ints(12)
        ),
        "987654321\n1234567890123456\n",
        Expected::Return(73),
    );
}

#[test]
fn wide_pap_crosses_c_to_tail_abi() {
    run(
        &format!(
            r#"(module test)
(decl wide : {})
(define (wide a b c d e f g h i j k l) {})
(decl from-value : ({}) -> ({}) )
(define (from-value f) (f 1 2 3 4 5))
(decl saturate : ({}) -> Int)
(define (saturate f) (f 6 7 8 9 1 2 3))
(decl main : [String] -> Int)
(define (main args)
  (let [known (wide 9 8 7 6 5)
        dynamic (from-value wide)]
    (io-println (int->str (known 4 3 2 1 9 8 7)))
    (io-println (int->str (saturate dynamic)))
    (io-println (int->str (saturate dynamic)))
    57))"#,
            ints(12),
            digits("a b c d e f g h i j k l"),
            ints(12),
            ints(7),
            ints(7),
        ),
        "987654321987\n123456789123\n123456789123\n",
        Expected::Return(57),
    );
}

#[test]
fn wide_mutual_letrec_with_shared_heap_captures() {
    let captures = (0..11)
        .map(|index| format!("s{index} (str-concat \"capture-\" \"{index},\")"))
        .collect::<Vec<_>>()
        .join("\n        ");
    let text = (0..11).rev().fold("\"\"".to_owned(), |rest, index| {
        format!("(str-concat s{index} {rest})")
    });
    run(
        &format!(
            r#"(module test)
(decl main : [String] -> Int)
(define (main args)
  (let [{captures}]
    (define (left n a b c d e f g h i j)
      (if (int= n 0)
        (let [_ (io-println {text})] {})
        (right (- n 1) b c d e f g h i j a)))
    (define (right n a b c d e f g h i j)
      (if (int= n 0) (str-byte-len s10)
        (left (- n 1) a b c d e f g h i j)))
    (let [entry left]
      (io-println (int->str (entry 2000 1 2 3 4 5 6 7 8 9 0)))
      31)))"#,
            digits("a b c d e f g h i j")
        ),
        "capture-0,capture-1,capture-2,capture-3,capture-4,capture-5,capture-6,capture-7,capture-8,capture-9,capture-10,\n1234567890\n",
        Expected::Return(31),
    );
}

#[test]
fn primitive_shim_uses_each_saturating_site() {
    let dir = Scratch::new();
    let program = Program::seed(&dir.write(
        "test.gneiss",
        r#"(module test)
(decl invoke : (Int -> Int) -> Int)
(define (invoke f) (f 0))
(decl main : [String] -> Int)
(define (main args)
  (match (vec-get 0 args)
    ["value" (let [d /] (d 10 0))]
    ["partial" (invoke (/ 10))]
    ["boxed-callback" (vec-len (vec-map (/ 9223372036854775807) [1 0]))]
    [_ (vec-len (vec-map (/ 10) [2 0]))]))"#,
    ));
    let exe = program.build(&dir);
    for (mode, site) in [
        ("value", "(d 10 0)"),
        ("partial", "(f 0)"),
        ("boxed-callback", "(vec-map (/ 9223372036854775807) [1 0])"),
        ("callback", "(vec-map (/ 10) [2 0])"),
    ] {
        program.compare(&exe, &[mode], "", division_at("test.gneiss", site));
    }
}

#[test]
fn deep_mixed_dynamic_and_direct_tail_calls_preserve_trap_origin() {
    let dir = Scratch::new();
    let program = Program::seed(&dir.write(
        "test.gneiss",
        r#"(module test)
(decl direct : (Int -> Int) -> Int -> Int)
(define (direct next n)
  (if (int= n 0) (/ 10 n) (next (- n 1))))
(decl bounce : Int -> Int)
(define (bounce n) (direct bounce n))
(decl main : [String] -> Int)
(define (main args)
  (io-println "entered")
  (bounce (if (int= (vec-len args) 0) 100000 100)))"#,
    ));
    let exe = program.build(&dir);
    for args in [&["shallow"][..], &[]] {
        program.compare(
            &exe,
            args,
            "entered\n",
            division_at("test.gneiss", "(/ 10 n)"),
        );
    }
}

#[test]
fn literal_case_covers_boxed_immediate_and_utf8_values() {
    let long = "é😀abc".repeat(100);
    run(
        &format!(
            r#"(module test)
(decl integer : Int -> Int)
(define (integer x)
  (match x [-9223372036854775808 1] [9223372036854775807 2]
    [2305843009213693952 3] [2305843009213693951 4] [_ 5]))
(decl character : Char -> Int)
(define (character x) (match x [#\λ 6] [#\😀 7] [_ 8]))
(decl boolean : Bool -> Int)
(define (boolean x) (match x [false 9] [true 10]))
(decl string : String -> Int)
(define (string x) (match x ["{long}" 11] ["" 12] [_ 13]))
(decl main : [String] -> Int)
(define (main args)
  (vec-fold (fn [_ n] (io-println (int->str n))) ()
    [(integer (- -9223372036854775807 1)) (integer (+ 9223372036854775806 1))
     (integer (+ 2305843009213693951 1)) (integer 2305843009213693951)
     (integer 2305843009213693953)
     (character #\λ) (character #\😀) (character #\é)
     (boolean false) (boolean true)
     (string (str-concat "{long}" "")) (string (str-concat "" ""))
     (string (str-concat "{long}" "z"))])
  0)"#
        ),
        "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n13\n",
        Expected::Return(0),
    );
}

#[test]
fn checked_arithmetic_at_the_immediate_boundary() {
    let dir = Scratch::new();
    let program = Program::seed(&dir.write(
        "test.gneiss",
        r#"(module test)
(decl product : Int -> Int -> Int)
(define (product a b) (* a b))
(decl main : [String] -> Int)
(define (main args)
  (let [lo -2305843009213693952 hi 2305843009213693951]
    (match (vec-get 0 args)
      ["overflow" (+ (product lo -4) (vec-len args))]
      [_ (vec-fold (fn [_ n] (io-println (int->str n))) ()
           [(+ hi 0) (+ hi 1) (- lo 0) (- lo 1)
            (product lo 1) (product hi 2) (product lo 4)
            (+ (product lo 4) 1)])
         0])))"#,
    ));
    let exe = program.build(&dir);
    program.compare(
        &exe,
        &["values"],
        "2305843009213693951\n2305843009213693952\n\
         -2305843009213693952\n-2305843009213693953\n\
         -2305843009213693952\n4611686018427387902\n\
         -9223372036854775808\n-9223372036854775807\n",
        Expected::Return(0),
    );
    program.compare(
        &exe,
        &["overflow"],
        "",
        Expected::Trap {
            file: "test.gneiss",
            site: "(* a b)",
            reason: "Int overflow",
        },
    );
}

#[test]
fn exhaustive_case_mixes_nullary_and_heap_tags() {
    run(
        r#"(module test)
(define-type Many A (B Int) C (D String) E F G H I J K (L String Int))
(decl classify : Many -> Int)
(define (classify x)
  (match x [A 0] [(B n) n] [C 2] [(D s) (str-byte-len s)]
    [E 4] [F 5] [G 6] [H 7] [I 8] [J 9] [K 10]
    [(L s n) (+ (str-byte-len s) n)]))
(decl main : [String] -> Int)
(define (main args)
  (vec-fold (fn [_ x] (io-println (int->str (classify x)))) ()
    [A (B 21) C (D "éx") E F G H I J K (L "🦀" 37)])
  0)"#,
        "0\n21\n2\n3\n4\n5\n6\n7\n8\n9\n10\n41\n",
        Expected::Return(0),
    );
}

#[test]
fn evaluation_order_through_nested_joins_and_curried_stages() {
    run(
        r#"(module test)
(define-type Payload (Pack String String))
(decl mark : String -> a -> a)
(define (mark tag value) (io-println tag) value)
(decl staged : String -> String -> String)
(define (staged x) (io-println "apply:stage1")
  (fn [y] (io-println "apply:stage2") (str-concat x y)))
(decl main : [String] -> Int)
(define (main args)
  (let [joined (if (mark "if:cond" true)
                 (str-concat (match (mark "case:scrutinee" (Some "left"))
                               [(Some x) (mark "case:arm" x)]
                               [None (mark "wrong:case" "")])
                             (mark "join:continue" "right"))
                 (mark "wrong:if" ""))
        applied ((mark "app:head" staged) (mark "app:arg1" "a") (mark "app:arg2" "b"))
        fields (Pack (mark "adt:field1" joined) (mark "adt:field2" applied))
        elems [(mark "vec:elem1" fields) (mark "vec:elem2" fields)]
        empty (mark "let:empty" (: [] [Int]))]
    (define (left n) (if (int= n 0) (mark "rec:left" joined) (right (- n 1))))
    (define (right n) (if (int= n 0) (mark "rec:right" applied) (left (- n 1))))
    (io-println (mark "letrec:body" (left 1)))
    (io-println (match (vec-get 0 elems) [(Pack x y) (str-concat x y)]))
    (vec-len empty)))"#,
        "if:cond\ncase:scrutinee\ncase:arm\njoin:continue\napp:head\napp:arg1\napply:stage1\napp:arg2\napply:stage2\nadt:field1\nadt:field2\nvec:elem1\nvec:elem2\nlet:empty\nrec:right\nletrec:body\nab\nleftrightab\n",
        Expected::Return(0),
    );
}

#[test]
fn diamond_initialization_runs_functions_before_eager_values() {
    diamond(false);
}

#[test]
fn diamond_initializer_trap_stops_pass_two() {
    diamond(true);
}

fn diamond(trap: bool) {
    let dir = Scratch::new();
    dir.write(
        "base.gneiss",
        r#"(module base)
(export prefix decorate)
(decl prefix : String)
(define prefix (let [_ (io-println "base")] (invoke decorate "B")))
(decl invoke : (String -> String) -> String -> String)
(define (invoke f x) (f x))
(decl decorate : String -> String)
(define (decorate x) (str-concat "<" x))"#,
    );
    dir.write(
        "left.gneiss",
        r#"(module left)
(import base)
(export value)
(decl value : String)
(define value (let [_ (io-println "left")] (str-concat base.prefix "L")))"#,
    );
    dir.write(
        "right.gneiss",
        &format!(
            r#"(module right)
(import base)
(export value)
(decl value : String)
(define value
  (let [v (str-concat base.prefix "R") _ (io-println "right")
        n (if {} (/ (str-byte-len v) 0) 0)]
    (str-concat v (int->str n))))"#,
            if trap { "true" } else { "false" }
        ),
    );
    let program = Program::seed(&dir.write(
        "test.gneiss",
        r#"(module test)
(import left)
(import right)
(decl combined : String)
(define combined
  (let [_ (io-println "combined")] (str-concat left.value right.value)))
(decl main : [String] -> Int)
(define (main args) (io-println combined) 37)"#,
    ));
    let exe = program.build(&dir);
    if trap {
        program.compare(
            &exe,
            &[],
            "base\nleft\nright\n",
            division_at("right.gneiss", "(/ (str-byte-len v) 0)"),
        );
    } else {
        program.compare(
            &exe,
            &[],
            "base\nleft\nright\ncombined\n<BL<BR0\n",
            Expected::Return(37),
        );
    }
}

#[test]
fn self_hosted_modules_derive_do_and_collections() {
    let start = Instant::now();
    let dir = Scratch::new();
    let lib = dir.write(
        "boxes.gneiss",
        r#"(module boxes)
(export BoxSig MakeBox Base BaseAlias Hidden)
(define-sig KeySig
  (type T)
  (decl bump : T -> T))
(define-sig BoxSig
  (type Key)
  (type Box)
  (decl make : Key -> Box)
  (decl read : Box -> Key))
(define-struct Base : (KeySig :where [T Int])
  (type T = Int)
  (decl bump : T -> T)
  (define (bump n) (+ n 1)))
(define-struct BaseAlias Base)
(define-functor (MakeBox [K : KeySig])
  (type Key = K.T)
  (define-type Box (Packed Key))
  (decl make : Key -> Box)
  (define (make n) (Packed (K.bump n)))
  (decl read : Box -> Key)
  (define (read b) (match b [(Packed n) n])))
(define-struct Visible (MakeBox Base))
(define-struct Hidden :seal (BoxSig :where [Key Int]) Visible)"#,
    );
    let entry = dir.write(
        "test.gneiss",
        r#"(module test)
(import boxes)
(import gneiss.parse as p)
(import gneiss.map as m)
(import gneiss.vec as v)
(import gneiss.ord as ord)
(define-struct A (boxes.MakeBox boxes.Base))
(define-struct B (boxes.MakeBox boxes.BaseAlias))
(define-record Score :derive [Eq Ord Show] [points : Int] [label : String])
(decl main : [String] -> Int)
(define (main args)
  (let [input (p.parse-string (do [x p.int _ (p.string ":") y p.int]
                                (p.pure (Pair x y))) "8:2")
        sorted (match input
                 [(Ok (Pair x y))
                   (let [table (m.insert 2 (Score (B.read (A.make x)) "high")
                                 (m.insert 1 (Score (boxes.Hidden.read (boxes.Hidden.make y)) "low")
                                   (m.empty ord.compare-int)))]
                     (sort (v.rev (m.values table))))]
                 [(Err _) []])]
    (io-println (show sorted))
    (io-println (show (do [a (v.first sorted) b (v.last sorted)]
                        (Some (ord.is-lt? (compare a b))))))
    (io-println (show (eq? (v.get 0 sorted) (Score 3 "low"))))
    (io-eprintln "compiled with modules")
    (v.len sorted)))"#,
    );
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let stdlib = root.join("stdlib/gneiss");
    let files = [entry, lib]
        .into_iter()
        .chain(
            [
                "parse", "map", "vec", "ord", "list", "option", "char", "str",
            ]
            .map(|name| stdlib.join(format!("{name}.gneiss"))),
        )
        .map(|path| {
            (
                path.to_str().unwrap().to_owned(),
                fs::read_to_string(path).unwrap(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let sysroot = project::discover_sysroot(Some(root)).unwrap();
    let frontend = SelfHostedFrontend::new(&sysroot, false).unwrap();
    let compiled = frontend.compile_entry(&files, "test").unwrap();
    eprintln!("test.main self-hosted frontend: {:?}", start.elapsed());
    let program = Program {
        core: compiled.core,
        entry: DefId(format!("{}.main", compiled.entry)),
        sources: compiled.sources,
    };
    program.compare(
        &program.build(&dir),
        &[],
        "[(Score 3 \"low\") (Score 9 \"high\")]\n(Some true)\ntrue\n",
        Expected::Return(2),
    );
}

#[test]
fn hand_built_core_reuses_local_ids_across_case_arms() {
    let dir = Scratch::new();
    let mut program = Program::seed(&dir.write(
        "test.gneiss",
        r#"(module test)
(define-type Choice (Left String) (Right String))
(decl unpack : Choice -> String)
(define (unpack x) (match x [(Left s) s] [(Right s) s]))
(decl main : [String] -> Int)
(define (main args)
  (io-println (unpack (Left "left")))
  (io-println (unpack (Right "right")))
  19)"#,
    ));
    let unpack = program
        .core
        .defs
        .iter_mut()
        .find(|def| def.id == DefId("test.unpack".into()))
        .unwrap();
    let span = unpack.span;
    let CoreExpr::Lam {
        param,
        param_ty,
        body,
        ..
    } = &mut unpack.body
    else {
        panic!("expected unpack lambda");
    };
    let CoreType::Adt(type_id, _) = param_ty else {
        panic!("expected Choice parameter");
    };
    let choice = program
        .core
        .types
        .iter()
        .find(|ty| ty.id == *type_id)
        .unwrap();
    let string = CoreType::Prim(PrimType::String);
    let unit = CoreType::Prim(PrimType::Unit);
    let local = |id| CoreExpr::Local {
        id: LocalId(id),
        ty_args: vec![],
        span,
    };
    let app = |func, arg| CoreExpr::App {
        func: Box::new(func),
        arg: Box::new(arg),
        span,
    };
    let unit_value = || CoreExpr::Lit {
        val: Literal::Unit,
        span,
    };
    let let_value = |id, rhs, body| CoreExpr::Let {
        id: LocalId(id),
        ty_params: vec![],
        val_ty: string.clone(),
        rhs: Box::new(rhs),
        body: Box::new(body),
        span,
    };
    let rec = |id, param, rhs, body| CoreExpr::LetRec {
        ty_params: vec![],
        bindings: vec![CoreRecBinding {
            id: LocalId(id),
            ty: CoreType::fun(unit.clone(), string.clone()),
            rhs: CoreExpr::Lam {
                param: LocalId(param),
                param_ty: unit.clone(),
                body: Box::new(rhs),
                span,
            },
        }],
        body: Box::new(body),
        span,
    };
    **body = CoreExpr::Case {
        scrutinee: Box::new(local(param.0)),
        scrutinee_ty: param_ty.clone(),
        result_ty: string.clone(),
        arms: choice
            .ctors
            .iter()
            .map(|ctor| CoreCaseArm::Ctor {
                ctor: ctor.id,
                binders: vec![(LocalId(900), string.clone())],
                // The two 901 bindings have disjoint scopes (RHS vs. body).
                // Each constructor arm reuses the IDs of the entire other arm.
                body: let_value(
                    901,
                    let_value(901, local(900), local(901)),
                    rec(
                        902,
                        903,
                        local(901),
                        rec(
                            904,
                            905,
                            app(local(902), unit_value()),
                            app(local(904), unit_value()),
                        ),
                    ),
                ),
            })
            .collect(),
        default: None,
        span,
    };
    verify::verify(&program.core).unwrap();
    program.compare(
        &program.build(&dir),
        &[],
        "left\nright\n",
        Expected::Return(19),
    );
}
