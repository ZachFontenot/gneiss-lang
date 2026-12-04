use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::{
    fmt::Write,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Temp(PathBuf);

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn compile_test(body: &str) -> (Vm, Vec<resolve::SourceFile>) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "gneiss-stdlib-core-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir(&dir).unwrap();
    let temp = Temp(dir);
    let entry = temp.0.join("test.gneiss");
    fs::write(&entry, body).unwrap();
    let lib = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stdlib");
    let resolved = resolve::load_with_roots(&entry, &[lib]).unwrap();
    let core = infer::infer(&resolved).unwrap();
    let program = compile::compile(&core).unwrap();
    (Vm::new(program), resolved.sources)
}

const IMPORTS: &str = "(module test)
(import gneiss.int as int)
(import gneiss.ord as ord)
(import gneiss.pair as pair)
(import gneiss.option as opt)
(import gneiss.str as str)
(import gneiss.vec as vec)";

const EQUALITY: &str = "
(define (same eq xs ys)
  (and (int= (vec-len xs) (vec-len ys))
       (vec.all? (fn [p] (let [(Pair x y) p] (eq x y))) (vec.zip xs ys))))
(define (some eq want actual)
  (match actual [None false] [(Some got) (eq want got)]))
(define (pair-eq left right x y)
  (let [(Pair a b) x (Pair c d) y] (and (left a c) (right b d))))";

fn checks(defs: &str, expressions: &[&str]) -> Vm {
    let mut source = format!("{IMPORTS}\n{EQUALITY}\n{defs}\n(define (main args)\n");
    for (i, expression) in expressions.iter().enumerate() {
        writeln!(source, "(if {expression} () (panic \"check {i}\"))").unwrap();
    }
    source.push_str("0)");
    let (mut vm, _) = compile_test(&source);
    let result = vm.run(&DefId("test.main".into()), &[]);
    if let Err(trap) = &result {
        if let Some(i) = trap
            .message
            .strip_prefix("check ")
            .and_then(|s| s.parse::<usize>().ok())
        {
            panic!("failed Gneiss assertion: {}", expressions[i]);
        }
    }
    assert_eq!(result.unwrap(), 0);
    assert!(vm.max_frames <= 64, "{} VM frames", vm.max_frames);
    vm
}

#[test]
fn ordering_and_comparator_composition() {
    checks(
        r#"(define (ascending cmp a b)
             (and (ord.is-lt? (cmp a b))
                  (and (ord.is-eq? (cmp a a)) (ord.is-gt? (cmp b a)))))
           (define primary (ord.by pair.first ord.compare-int))
           (define secondary (ord.by pair.second ord.compare-str))"#,
        &[
            "(ascending ord.compare-int -9223372036854775808 9223372036854775807)",
            r#"(ascending ord.compare-str "é" "😀")"#,
            r"(ascending ord.compare-char #\λ #\😀)",
            "(ascending ord.compare-bool false true)",
            "(ascending (ord.reverse ord.compare-int) 1 -1)",
            r#"(ascending (ord.then primary secondary) (Pair 1 "a") (Pair 1 "z"))"#,
            r#"(ascending (ord.then primary secondary) (Pair 1 "z") (Pair 2 "a"))"#,
            "(not (ord.is-lt? ord.Eq))",
            "(not (ord.is-eq? ord.Gt))",
            "(not (ord.is-gt? ord.Lt))",
        ],
    );
}

#[test]
fn signed_integer_arithmetic_and_conversion() {
    checks(
        "",
        &[
            "(int= 7 (int.abs -7))",
            "(int= 0 (int.abs 0))",
            "(int= -8 (int.min -8 1))",
            "(int= 1 (int.max -8 1))",
            "(int= -2 (int.clamp -2 3 -4))",
            "(int= 1 (int.clamp -2 3 1))",
            "(int= 3 (int.clamp -2 3 4))",
            "(same int= [-1 0 1] (vec.map int.signum [-9 0 12]))",
            "(same bool= [true false true] (vec.map int.even? [-4 -3 0]))",
            "(same bool= [false true false] (vec.map int.odd? [-4 -3 0]))",
            "(same int= [-3 -2 0 2] (vec.map (int.div-euclid 3) [-7 -6 0 7]))",
            "(same int= [2 0 0 1] (vec.map (int.mod-euclid 3) [-7 -6 0 7]))",
            "(same int= [3 -2] (vec.map (int.div-euclid -3) [-7 7]))",
            "(same int= [2 1] (vec.map (int.mod-euclid -3) [-7 7]))",
            "(int= 6 (int.gcd -54 24))",
            "(vec.all? (fn [d] (vec.all? (fn [x] (let [q (int.div-euclid d x) r (int.mod-euclid d x)] (and (int= x (+ (* d q) r)) (and (int>= r 0) (int< r (int.abs d)))))) [-7 -6 -1 0 1 6 7])) [-3 -1 1 3])",
            "(int= 1 (int.div-euclid -9223372036854775808 -1))",
            "(int= 0 (int.div-euclid -9223372036854775808 1))",
            "(int= 9 (int.gcd 0 -9))",
            "(int= 0 (int.gcd 0 0))",
            "(int= 2 (int.gcd -9223372036854775808 6))",
            "(int= 36 (int.lcm -12 -18))",
            "(int= 0 (int.lcm 0 -7))",
            "(int= 0 (int.lcm -7 0))",
            "(int= 1 (int.pow 0 0))",
            "(int= -243 (int.pow 5 -3))",
            "(int= 9223372036854775807 (int.pow 1 9223372036854775807))",
            "(int= -1 (int.pow 9223372036854775807 -1))",
            r#"(some int= -9223372036854775808 (int.parse "-9223372036854775808"))"#,
            r#"(opt.is-none? (int.parse "5x"))"#,
            r#"(opt.is-none? (int.parse "9223372036854775808"))"#,
            r#"(str= "-9223372036854775808" (int.to-string -9223372036854775808))"#,
        ],
    );
}

#[test]
fn heterogeneous_pair_transformations() {
    checks(
        r#"(define sample (pair.make -3 "é"))"#,
        &[
            "(int= -3 (pair.first sample))",
            r#"(str= "é" (pair.second sample))"#,
            r#"((pair-eq str= int=) (Pair "é" -3) (pair.swap sample))"#,
            r#"((pair-eq str= str=) (Pair "-3" "é") (pair.map-first int.to-string sample))"#,
            "((pair-eq int= int=) (Pair -3 2) (pair.map-second str.byte-len sample))",
            r#"((pair-eq str= int=) (Pair "-3" 2) (pair.both int.to-string str.byte-len sample))"#,
        ],
    );
}

#[test]
fn substring_operations_use_byte_offsets_and_preserve_fields() {
    checks(
        "",
        &[
            r#"(same char= [#\é #\😀] (str.chars "é😀"))"#,
            r#"(str= "é😀" (str.from-chars [#\é #\😀]))"#,
            r#"(str= "é \t" (str.trim-start "\t \ré \t"))"#,
            r#"(str= " é" (str.trim-end " é\r\n "))"#,
            r#"(str= "" (str.trim-start "\r\n"))"#,
            r#"(str= "" (str.trim-end ""))"#,
            r#"(some str= "😀" (str.strip-prefix "é" "é😀"))"#,
            r#"(some str= "é" (str.strip-suffix "😀" "é😀"))"#,
            r#"(opt.is-none? (str.strip-prefix "ê" "é"))"#,
            r#"(opt.is-none? (str.strip-suffix "λλ" "λ"))"#,
            r#"(some str= "" (str.strip-prefix "" ""))"#,
            r#"(some str= "λ" (str.strip-suffix "" "λ"))"#,
            r#"(some int= 4 (str.index-of "aba" "😀ababa"))"#,
            r#"(some int= 0 (str.index-of "" ""))"#,
            r#"(opt.is-none? (str.index-of "aaab" "aaaaa"))"#,
            r#"(str.contains? "é" "λéλ")"#,
            r#"(not (str.contains? "éé" "é"))"#,
            r#"(same str= ["" "é" "" ""] (str.split "λλ" "λλéλλλλ"))"#,
            r#"(same str= ["é😀"] (str.split "" "é😀"))"#,
            r#"(same str= [""] (str.split "x" ""))"#,
            r#"(same str= ["" "λ" ""] (str.split-char #\😀 "😀λ😀"))"#,
            r#"(some (pair-eq str= str=) (Pair "a" "b:c") (str.split-once ":" "a:b:c"))"#,
            r#"(some (pair-eq str= str=) (Pair "" "é") (str.split-once "" "é"))"#,
            r#"(opt.is-none? (str.split-once "," ""))"#,
            r#"(same str= ["a" "é\u{a0}b"] (str.split-whitespace "\t a\r\n\u{b}\u{c}é\u{a0}b "))"#,
            r#"(same str= [] (str.split-whitespace " \n"))"#,
            r#"(str= "λλa" (str.replace "aa" "λ" "aaaaa"))"#,
            r#"(str= "x" (str.replace "λ" "" "λxλ"))"#,
            r#"(str= "a" (str.replace "" "x" "a"))"#,
            r#"(same int= [-5 -3 0 4] (str.parse-ints "--5 - a -3 ００ 0000 +4 -"))"#,
            r#"(same int= [-9223372036854775808 9223372036854775807 2]
                    (str.parse-ints "-9223372036854775808 -9223372036854775809 9223372036854775807 9223372036854775808 2"))"#,
            r#"(same int= [] (str.parse-ints ""))"#,
        ],
    );
}

#[test]
fn vector_queries_ranges_and_transformations() {
    checks(
        "(define xs [3 -2 3 0]) (define (cmp x) (ord.compare-int x 3))",
        &[
            r#"(same (same str=) [["a"] [] ["b" "c"]] (vec.concat-all [[["a"] []] [] [["b" "c"]]]))"#,
            r#"(same str= ["1" "1" "3" "3"] (vec.flat-map (fn [n] (if (int= n 0) [] [(int->str n) (int->str n)])) [1 0 3]))"#,
            "(same int= [] (vec.sort-ints []))",
            "(same int= [-2 0 3 3] (vec.sort-ints xs))",
            r#"(same str= ["" "é" "é" "λ"] (vec.sort-strs ["λ" "é" "" "é"]))"#,
            "(some int= 2 (vec.binary-search-by cmp [-1 0 3]))",
            "(opt.is-none? (vec.binary-search-by cmp []))",
            "(opt.is-none? (vec.binary-search-by cmp [1 2 4]))",
            "(some int= 0 (vec.find-index (int= 3) xs))",
            "(opt.is-none? (vec.find-index (int= 6) xs))",
            "(vec.contains-by? int= -2 xs)",
            "(not (vec.contains-by? int= 3 []))",
            "(same int= [3 -2] (vec.take 2 xs))",
            "(same int= [] (vec.take -1 xs))",
            "(same int= xs (vec.take 15 xs))",
            "(same int= [3 0] (vec.drop 2 xs))",
            "(same int= xs (vec.drop -1 xs))",
            "(same int= [] (vec.drop 15 xs))",
            "(same int= [3] (vec.take-while (int< 0) xs))",
            "(same int= [-2 3 0] (vec.drop-while (int< 0) xs))",
            "(same int= [] (vec.take-while (int= 7) xs))",
            "(same int= [] (vec.drop-while (fn [_] true) xs))",
            "(same (same int=) [[3 -2 3] [0]] (vec.chunks 3 xs))",
            "(vec.is-empty? (vec.chunks 0 xs))",
            "(vec.is-empty? (vec.chunks 2 []))",
            "(same (same int=) [xs] (vec.chunks 9223372036854775807 xs))",
            "(same (same int=) [[3 -2] [-2 3] [3 0]] (vec.windows 2 xs))",
            "(vec.is-empty? (vec.windows -1 xs))",
            "(vec.is-empty? (vec.windows 5 xs))",
            "(vec.is-empty? (vec.windows 0 []))",
            "(same int= [6 -22] (vec.zip-with - [10 -20 8] [4 2]))",
            "(vec.is-empty? (vec.zip-with + [] [3]))",
            r#"(same (pair-eq int= str=) [(Pair 0 "z") (Pair 1 "a")] (vec.enumerate ["z" "a"]))"#,
            "(int= 2 (vec.count int.even? xs))",
            "((pair-eq (same int=) (same int=)) (Pair [3 3] [-2 0]) (vec.partition int.odd? xs))",
            "(some int= -2 (vec.min-by ord.compare-int xs))",
            "(some int= 3 (vec.max-by ord.compare-int xs))",
            "(opt.is-none? (vec.min-by ord.compare-int []))",
            "(opt.is-none? (vec.max-by ord.compare-int []))",
            "(int= 4 (vec.sum xs))",
            "(int= 0 (vec.sum []))",
            "(int= -24 (vec.product [-2 3 4]))",
            "(int= 1 (vec.product []))",
            "(same int= [10 7 9 6 6] (vec.scan - 10 xs))",
            "(same int= [10] (vec.scan - 10 []))",
            "(same (same int=) [[1 4] [2 5] [3 6]] (vec.transpose [[1 2 3] [4 5 6]]))",
            "(vec.is-empty? (vec.transpose []))",
            "(vec.is-empty? (vec.transpose [[] []]))",
            "(same int= [] (vec.unique-ints []))",
            "(same str= [] (vec.unique-strs []))",
            "(same int= [-1 -2 3 0] (vec.set 0 -1 xs))",
            "(same int= [3 -2 3 1] (vec.update 3 (+ 1) xs))",
            "(same int= [3 -2 3 0] xs)",
        ],
    );
}

#[test]
fn sort_integers_and_records_stably_across_merge_runs() {
    // 2,064 input records interleave 16 keys. For each key, its 129 serials
    // must still be in input order, including across the last partial merge.
    checks(
        r#"
(define-record Item [key : Int] [serial : Int])
(define n 2064)
(define descending (vec-from-fn n (fn [i] (- (- n 1) i))))
(define items (vec-from-fn n (fn [i] (Item (mod i 16) i))))
(define sorted (vec.sort-by (ord.by item-key ord.compare-int) items))
(define (expected i)
  (let [key (/ i 129)] (Item key (+ key (* 16 (mod i 129))))))
(define (same-item a b)
  (and (int= (item-key a) (item-key b)) (int= (item-serial a) (item-serial b))))"#,
        &[
            "(same int= (vec.range 0 n) (vec.sort-ints descending))",
            "(same same-item (vec-from-fn n expected) sorted)",
        ],
    );
}

#[test]
fn binary_search_probes_logarithmically_on_a_miss() {
    let vm = checks(
        r#"(define (compare x) (io-print ".") (ord.compare-int x 65535))"#,
        &["(opt.is-none? (vec.binary-search-by compare (vec-from-fn 65536 (fn [i] (* 2 i)))))"],
    );
    assert!(vm.stdout.len() <= 17, "{} comparisons", vm.stdout.len());
}

#[test]
fn unique_retains_first_occurrences_across_thousands_of_values() {
    checks(
        r#"
(define keys (vec-from-fn 2053 (fn [i] (- 700 i))))
(define duplicates (vec-concat keys (vec.rev keys)))
(define labels (vec-map int->str keys))"#,
        &[
            "(same int= keys (vec.unique-ints duplicates))",
            "(same str= labels (vec.unique-strs (vec-map int->str duplicates)))",
        ],
    );
}

#[test]
fn parse_signed_coordinates_across_hundreds_of_lines() {
    checks(
        r#"
(define (line i)
  (str.join "" ["Sensor at x=" (int->str i) ", y=-18: closest beacon is at x=-2, y=15"]))
(define text (str.join "\n" (vec-from-fn 321 line)))
(define (coordinate i) (match (mod i 4) [0 (/ i 4)] [1 -18] [2 -2] [_ 15]))"#,
        &["(same int= (vec-from-fn 1284 coordinate) (str.parse-ints text))"],
    );
}

#[test]
fn split_and_replace_long_text_with_repeated_partial_matches() {
    checks(
        r#"
(define field (str.repeat 32 "a"))
(define delimiter (str-concat field "λ"))
(define chunk (str-concat field delimiter))
(define text (str.repeat 400 chunk))
(define fields (str.split delimiter text))
(define absent (str-concat (str.repeat 512 "a") "z"))"#,
        &[
            "(same str= (vec-from-fn 401 (fn [i] (if (int= i 400) \"\" field))) fields)",
            r#"(str= (str.repeat 400 (str-concat field "😀")) (str.replace delimiter "😀" text))"#,
            r#"(opt.is-none? (str.index-of absent (str.repeat 10000 "a")))"#,
        ],
    );
}

#[test]
fn invalid_arithmetic_and_vector_operations_report_the_offending_call() {
    let cases = [
        (
            "(int.abs -9223372036854775808)",
            "int",
            "Int overflow",
            "(- 0 x)",
        ),
        (
            "(int.gcd -9223372036854775808 0)",
            "int",
            "Int overflow",
            "(- 0 x)",
        ),
        (
            "(int.gcd -9223372036854775808 -9223372036854775808)",
            "int",
            "Int overflow",
            "(- 0 x)",
        ),
        (
            "(int.pow -1 2)",
            "int",
            "negative exponent",
            r#"(panic "negative exponent")"#,
        ),
        ("(int.div-euclid 0 2)", "int", "division by zero", "(/ x d)"),
        (
            "(int.mod-euclid 0 2)",
            "int",
            "division by zero",
            "(mod x m)",
        ),
        (
            "(vec.set -1 0 [1])",
            "vec",
            "vector index out of bounds",
            "(vec-get index xs)",
        ),
        (
            "(vec.update 1 (+ 1) [0])",
            "vec",
            "vector index out of bounds",
            "(vec-get index xs)",
        ),
        (
            "(vec.transpose [[] [1]])",
            "vec",
            "transpose requires rectangular rows",
            r#"(panic "transpose requires rectangular rows")"#,
        ),
    ];
    let mut source = format!("{IMPORTS}\n(define (main args) (match (vec-get 0 args)\n");
    for (i, (call, ..)) in cases.iter().enumerate() {
        writeln!(source, "[\"{i}\" (let [ignored {call}] 0)]").unwrap();
    }
    source.push_str("[_ 0]))");
    let (vm, files) = compile_test(&source);
    for (i, (call, module, reason, offending)) in cases.into_iter().enumerate() {
        let trap = vm
            .clone()
            .run(&DefId("test.main".into()), &[i.to_string()])
            .unwrap_err();
        assert!(trap.message.contains(reason), "{call}: {trap}");
        let file = &files[trap.span.file_id as usize];
        assert!(
            file.path.ends_with(format!("{module}.gneiss")),
            "{call}: {trap}"
        );
        assert_eq!(
            &file.text[trap.span.start as usize..trap.span.end as usize],
            offending,
            "{call}: {trap}"
        );
    }
}

#[test]
fn short_circuit_traversals() {
    checks(
        r#"
(define (ok-int expected result)
  (match result [(Ok value) (int= expected value)] [(Err _) false]))
(define (err-is expected result)
  (match result [(Ok _) false] [(Err error) (str= expected error)]))
(define (ok-vec expected result)
  (match result [(Ok value) (same str= expected value)] [(Err _) false]))
(define (digits acc x) (+ (* acc 10) x))
(define (until acc x)
  (if (int= x 2) (vec.Done (+ acc 20))
    (vec.Continue (digits acc (/ 1 x)))))
(define (fallible acc x)
  (if (int= x 2) (Err "stop") (Ok (digits acc (/ 1 x)))))
(define (result-map x)
  (if (int= x 2) (Err "stop") (Ok (int->str (/ 1 x)))))
(define (option-map x)
  (if (int= x 2) None (Some (/ 1 x))))
"#,
        &[
            "(int= 123 (vec.fold-until (fn [acc x] (vec.Continue (digits acc x))) 0 [1 2 3]))",
            "(int= 21 (vec.fold-until until 0 [1 2 0]))",
            "(int= 20 (vec.fold-until until 0 [2 0]))",
            "(int= 7 (vec.fold-until until 7 []))",
            "(ok-int 123 (vec.fold-result (fn [acc x] (Ok (digits acc x))) 0 [1 2 3]))",
            "(ok-int 7 (vec.fold-result fallible 7 []))",
            "(err-is \"stop\" (vec.fold-result fallible 0 [1 2 0]))",
            "(err-is \"stop\" (vec.fold-result fallible 0 [2 0]))",
            "(ok-vec [\"3\" \"1\" \"2\"] (vec.traverse-result (fn [x] (Ok (int->str x))) [3 1 2]))",
            "(ok-vec [] (vec.traverse-result result-map []))",
            "(err-is \"stop\" (vec.traverse-result result-map [1 2 0]))",
            "(err-is \"stop\" (vec.traverse-result result-map [2 0]))",
            "(some (same str=) [\"3\" \"1\" \"2\"] (vec.traverse-option (fn [x] (Some (int->str x))) [3 1 2]))",
            "(some (same int=) [] (vec.traverse-option option-map []))",
            "(opt.is-none? (vec.traverse-option option-map [1 2 0]))",
            "(opt.is-none? (vec.traverse-option option-map [2 0]))",
        ],
    );
}

#[test]
fn indexed_window_reverse_and_byte_folds() {
    checks(
        r#"
(define (window acc xs start end)
  (vec.builder-push [start end (vec-len xs) (vec-get start xs) (vec-get (- end 1) xs)] acc))
(define (windows size xs)
  (vec.builder-finish (vec.fold-windows size window vec.builder-empty xs)))
(define (unused acc xs start end) (panic "invalid window callback"))
(define (bytes acc i byte) (vec.Continue (vec.builder-push (Pair i byte) acc)))
(define (stop-byte acc i byte)
  (if (int= byte 98) (vec.Done (+ acc i))
    (if (int= byte 99) (panic "past byte stop") (vec.Continue (+ acc byte)))))
"#,
        &[
            "(same (same int=) [[0 2 3 4 5] [1 3 3 5 6]] (windows 2 [4 5 6]))",
            "(same (same int=) [[0 1 3 4 4] [1 2 3 5 5] [2 3 3 6 6]] (windows 1 [4 5 6]))",
            "(same (same int=) [[0 3 3 4 6]] (windows 3 [4 5 6]))",
            "(int= 9 (vec.fold-windows 0 unused 9 [1]))",
            "(int= 9 (vec.fold-windows -1 unused 9 [1]))",
            "(int= 9 (vec.fold-windows 2 unused 9 [1]))",
            "(int= 9 (vec.fold-windows 1 unused 9 []))",
            "(int= 9 (vec.fold-windows 0 unused 9 []))",
            "(same int= [26 15 4] (vec.builder-finish (vec.fold-rev-indexed (fn [acc i x] (vec.builder-push (+ (* i 10) x) acc)) vec.builder-empty [4 5 6])))",
            "(int= 7 (vec.fold-rev-indexed (fn [_ _ _] (panic \"empty reverse\")) 7 []))",
            "(int= 4 (vec.fold-rev-indexed (fn [acc i x] (+ acc (+ i x))) 0 [4]))",
            "(same (pair-eq int= int=) [(Pair 0 97) (Pair 1 195) (Pair 2 169)] (vec.builder-finish (str.fold-bytes-until bytes vec.builder-empty \"aé\")))",
            "(int= 7 (str.fold-bytes-until stop-byte 7 \"\"))",
            "(int= 98 (str.fold-bytes-until stop-byte 0 \"abc\"))",
            "(int= 7 (str.fold-bytes-until stop-byte 7 \"bc\"))",
        ],
    );
}
