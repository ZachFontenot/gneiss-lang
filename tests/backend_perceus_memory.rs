//! Differential ownership tests through the native CLI and the bytecode VM.
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

struct Fixture {
    dir: PathBuf,
    source: String,
    started: Instant,
}

fn cli(command: &str) -> Command {
    let mut cli = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    cli.env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .args([command, "--frontend", "seed", "--no-stdlib", "--no-cache"]);
    cli
}

enum Exit<'a> {
    Success,
    Trap { message: &'a str, origin: &'a str },
}

fn division_by_zero(origin: &str) -> Exit<'_> {
    Exit::Trap {
        message: "division by zero",
        origin,
    }
}

impl Fixture {
    fn build(name: &str, body: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gneiss-perceus-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let fixture = Self {
            dir,
            source: format!("(module memory)\n{body}"),
            started: Instant::now(),
        };
        let source = fixture.dir.join("memory.gneiss");
        fs::write(&source, &fixture.source).unwrap();
        let build = cli("build")
            .args(["--target", "native", "-o"])
            .arg(fixture.dir.join("program"))
            .arg(&source)
            .output()
            .unwrap();
        assert!(
            build.status.success(),
            "{name}: native build failed: {}",
            String::from_utf8_lossy(&build.stderr)
        );
        fixture
    }

    #[track_caller]
    fn run(&self, args: &[&str], expected_stdout: &str, exit: Exit<'_>) -> u64 {
        let vm = cli("run")
            .arg(self.dir.join("memory.gneiss"))
            .arg("--")
            .args(args)
            .output()
            .unwrap();
        let native = Command::new(self.dir.join("program"))
            .env("GNEISS_RT_STATS", "1")
            .args(args)
            .output()
            .unwrap();
        let vm_err = std::str::from_utf8(&vm.stderr).unwrap();
        let native_err = std::str::from_utf8(&native.stderr).unwrap();
        let code = match exit {
            Exit::Success => {
                assert_eq!(vm_err, "");
                0
            }
            Exit::Trap { message, .. } => {
                assert!(vm_err.contains("-- RUNTIME TRAP "), "{vm_err}");
                assert!(vm_err.ends_with(&format!("\n\n{message}\n")), "{vm_err}");
                1
            }
        };
        assert_eq!(vm.status.code(), Some(code), "{vm_err}");
        assert_eq!(vm.stdout, expected_stdout.as_bytes());
        assert_eq!(native.status.code(), Some(code), "{native_err}");
        assert_eq!(native.stdout, vm.stdout, "{native_err}");
        let (diagnostic, counters) = native_err
            .rsplit_once("reuse_hits=")
            .unwrap_or_else(|| panic!("missing runtime counters: {native_err}"));
        let (hits, live) = counters
            .strip_suffix('\n')
            .unwrap()
            .split_once(" live_allocs=")
            .unwrap();
        match exit {
            Exit::Success => assert_eq!(diagnostic, vm_err),
            Exit::Trap { origin, .. } => {
                let mut matches = self.source.match_indices(origin);
                let (start, _) = matches.next().expect("trap origin in fixture");
                assert_eq!(matches.next(), None, "ambiguous origin {origin}");
                let end = start + origin.len();
                assert_eq!(diagnostic, format!("{vm_err}trap_span=0:{start}..{end}\n"));
            }
        }
        assert_eq!(live.parse::<i64>().unwrap(), 0, "{native_err}");
        hits.parse().unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        eprintln!(
            "{}: {:.3}s (including native build)",
            self.dir.file_name().unwrap().to_string_lossy(),
            self.started.elapsed().as_secs_f64()
        );
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn mixed_parameter_aliases() {
    // The observers borrow their inputs; returning move/packing it into Pair
    // makes that slot owned. The recursive edge forwards one loan and one owner.
    Fixture::build(
        "mixed-parameter-aliases",
        r#"
(define-type Boxed (Boxed String))
(decl see-box : Boxed -> String)
(define (see-box box) (match box [(Boxed s) (str-concat "" s)]))
(decl see-int : Int -> String)
(define (see-int n) (int->str n))
(decl see-str : String -> String)
(define (see-str s) (str-concat "" s))
(decl see-vec : [String] -> String)
(define (see-vec xs) (vec-get 0 xs))
(decl see-map : IntMap String -> String)
(define (see-map m) (match (int-map-get 1 m) [(Some s) s] [None "missing"]))
(decl see-fn : (Int -> String) -> String)
(define (see-fn f) (f 2))
(decl two : (a -> String) -> a -> a -> a)
(define (two see loan move)
  (io-println (see loan))
  move)
(decl three : (a -> String) -> a -> a -> a -> Pair a String)
(define (three see loan move other-loan)
  (Pair move (str-concat (see loan) (see other-loan))))
(decl tail : Int -> (a -> String) -> a -> a -> a)
(define (tail n see loan move)
  (if (int= n 0) (two see loan move) (tail (- n 1) see loan move)))
(decl check : (a -> String) -> a -> Unit)
(define (check see x)
  (let [direct (two see x x)
        (Pair pair-value printed) (three see direct direct direct)
        dynamic (three see)
        (Pair dynamic-value dynamic-printed) (dynamic pair-value pair-value pair-value)
        tail-value (tail 4 see dynamic-value dynamic-value)]
    (io-println printed)
    (io-println dynamic-printed)
    (io-println (see tail-value))))
(decl with-env : String -> Int -> String)
(define (with-env text)
  (define (a n) (if (int= n 0) text (b (- n 1))))
  (define (b n) (if (int= n 0) text (a (- n 1))))
  a)
(decl main : [String] -> Int)
(define (main args)
  (check see-box (Boxed "box"))
  (check see-int 9223372036854775807)
  (check see-str "string")
  (check see-vec ["vector"])
  (check see-map (int-map-insert 1 "map" int-map-empty))
  (check see-fn (fn [n] (str-concat "pap" (int->str n))))
  (check see-fn (with-env "env"))
  0)
"#,
    )
    .run(
        &[],
        &[
            "box",
            "9223372036854775807",
            "string",
            "vector",
            "map",
            "pap2",
            "env",
        ]
        .map(|s| format!("{s}\n{s}\n{s}{s}\n{s}{s}\n{s}\n"))
        .concat(),
        Exit::Success,
    );
}

#[test]
fn reset_sinks_past_trap_and_preserves_shared_and_global_values() {
    let program = Fixture::build(
        "reset-sinking",
        r#"
(define-type Cell Empty (Cell String Int))
(decl saved : Cell)
(define saved (Cell "global" 9223372036854775807))
(decl empty : Cell)
(define empty Empty)
(decl rebuild : Int -> Cell -> Cell)
(define (rebuild d cell)
  (match cell
    [(Cell text n) (Cell (str-concat text "!") (/ n d))]
    [_ Empty]))
(decl print-cell : Cell -> Unit)
(define (print-cell cell)
  (match cell
    [(Cell text n) (io-println (str-concat text (int->str n)))]
    [Empty (io-println "empty")]))
(decl main : [String] -> Int)
(define (main args)
  (let [mode (vec-get 0 args)]
    (match mode
      ["unique" (print-cell (rebuild 1 (Cell "unique" 9223372036854775807)))]
      ["shared"
       (let [old (Cell "shared" 9223372036854775807)
             new (rebuild 1 old)]
         (print-cell new)
         (print-cell old))]
      ["global"
       (print-cell (rebuild 1 saved))
       (print-cell saved)
       (print-cell (rebuild 1 empty))
       (print-cell empty)]
      [_ (print-cell (rebuild 0 (Cell "trap" 9223372036854775807)))])
    0))
"#,
    );
    assert!(program.run(&["unique"], "unique!9223372036854775807\n", Exit::Success) > 0);
    assert_eq!(
        program.run(
            &["shared"],
            "shared!9223372036854775807\nshared9223372036854775807\n",
            Exit::Success,
        ),
        0
    );
    assert_eq!(
        program.run(
            &["global"],
            "global!9223372036854775807\nglobal9223372036854775807\nempty\nempty\n",
            Exit::Success,
        ),
        0
    );
    assert_eq!(program.run(&["trap"], "", division_by_zero("(/ n d)")), 0);
}

#[test]
fn nested_case_swaps_fields_and_drops_unused_fields() {
    let program = Fixture::build(
        "nested-case",
        r#"
(define-type Cell (Cell String String))
(decl swap : Cell -> Cell -> Pair Cell Cell)
(define (swap first second)
  (match first
    [(Cell left discard-left)
     (match second
       [(Cell discard-right right)
        (Pair (Cell right "right") (Cell left "left"))])]))
(decl print-cell : Cell -> Unit)
(define (print-cell cell)
  (match cell [(Cell a b) (io-println (str-concat a b))]))
(decl main : [String] -> Int)
(define (main args)
  (let [(Pair a b) (swap (Cell "L/" "dropped-left") (Cell "dropped-right" "R/"))]
    (print-cell a)
    (print-cell b)
    0))
"#,
    );
    assert_eq!(program.run(&[], "R/right\nL/left\n", Exit::Success), 2);
}

#[test]
fn nested_case_transfers_unique_child_before_reusing_parent_shell() {
    let program = Fixture::build(
        "unique-child",
        r#"
(define-type Child (Child String String))
(define-type Parent (Parent Child String))
(decl rebuild : Parent -> Parent)
(define (rebuild parent)
  (match parent
    [(Parent child _)
     (let [edited (match child [(Child keep _) (Child keep "/child")])]
       (Parent edited "/parent"))]))
(decl main : [String] -> Int)
(define (main args)
  (match (rebuild (Parent (Child "unique" "/discard-child") "/discard-parent"))
    [(Parent (Child a b) c) (io-println (str-concat a (str-concat b c)))])
  0)
"#,
    );
    assert_eq!(
        program.run(&[], "unique/child/parent\n", Exit::Success),
        2,
        "a uniquely owned child and its parent are both eligible for reuse"
    );
}

#[test]
fn join_loans_fresh_values_and_trap_landing() {
    let program = Fixture::build(
        "join",
        r#"
(define-type Choice Empty (Choice Int))
(decl choose : String -> String -> String)
(define (choose mode loan)
  (let [outer (str-concat mode "/outer")
        earlier [outer (str-concat mode "/earlier")]
        tag (if (str= mode "default") Empty (Choice 9223372036854775807))
        joined (if (str= mode "borrow")
                   loan
                   (match tag
                     [(Choice n)
                      (match mode
                        ["trap" (int->str (/ n 0))]
                        ["fresh" (str-concat outer "/fresh")]
                        [_ (str-concat loan "/literal-default")])]
                     [_ (vec-get 1 earlier)]))]
    (io-println (vec-get 0 earlier))
    (str-concat joined "!")))
(decl main : [String] -> Int)
(define (main args)
  (io-println (choose (vec-get 0 args) (str-concat "live" "/loan")))
  0)
"#,
    );
    for (mode, stdout) in [
        ("borrow", "borrow/outer\nlive/loan!\n"),
        ("fresh", "fresh/outer\nfresh/outer/fresh!\n"),
        ("default", "default/outer\ndefault/earlier!\n"),
        ("other", "other/outer\nlive/loan/literal-default!\n"),
    ] {
        program.run(&[mode], stdout, Exit::Success);
    }
    program.run(&["trap"], "", division_by_zero("(/ n 0)"));
}

#[test]
fn depth_50_non_tail_trap_drops_every_frame() {
    Fixture::build(
        "deep-trap",
        r#"
(define-type Frame (Frame String Int))
(decl climb : Int -> Int)
(define (climb depth)
  (let [max (+ 9223372036854775806 1)
        min (- -9223372036854775807 1)
        left (str-concat "left:" (int->str depth))
        right (str-concat "right:" (int->str depth))
        a (Frame left max)
        b (Frame right min)
        v1 [a b]
        v2 [max min]
        m1 (int-map-insert 1 a int-map-empty)
        m2 (int-map-insert 2 b int-map-empty)
        below (if (int= depth 0) (/ max depth) (climb (- depth 1)))]
    (+ below
       (vec-fold + 0 [(bit-and 1 max)
                      (str-byte-len left) (str-byte-len right)
                      (match a [(Frame _ n) (bit-and 1 n)])
                      (match b [(Frame _ n) (bit-and 1 n)])
                      (vec-len v1) (vec-len v2)
                      (int-map-len m1) (int-map-len m2)]))))
(decl main : [String] -> Int)
(define (main args) (climb 50))
"#,
    )
    .run(&[], "", division_by_zero("(/ max depth)"));
}

#[test]
fn unique_and_shared_pap_saturation_with_env_captures() {
    Fixture::build(
        "pap-saturation",
        r#"
(define-type Payload (Payload String))
(decl maker : Payload -> IntMap String -> Int -> String)
(define (maker payload m)
  (define (a n)
    (if (int= n 0)
      (match payload [(Payload s) s])
      (b (- n 1))))
  (define (b n)
    (if (int= n 0)
      (match (int-map-get 1 m) [(Some s) s] [None "missing"])
      (a (- n 1))))
  a)
(decl render : Int -> Payload -> (Int -> String) -> Int -> String)
(define (render max payload f n)
  (match payload
    [(Payload text)
     (str-concat (int->str max) (str-concat text (f n)))]))
(decl partial : String -> Int -> String)
(define (partial text)
  (let [payload (Payload text)
        closure (maker payload (int-map-insert 1 "map" int-map-empty))]
    (render 9223372036854775807 payload closure)))
(decl repeat : Int -> (Int -> String) -> Unit)
(define (repeat n f)
  (if (int= n 0)
    ()
    (let [_ (io-println (f n))] (repeat (- n 1) f))))
(decl main : [String] -> Int)
(define (main args)
  (let [unique (partial "unique:") shared (partial "shared:")]
    (io-println (unique 1))
    (repeat 10 shared)
    0))
"#,
    )
    .run(
        &[],
        &format!(
            "9223372036854775807unique:map\n{}",
            "9223372036854775807shared:shared:\n9223372036854775807shared:map\n".repeat(5)
        ),
        Exit::Success,
    );
}

#[test]
fn over_application_releases_later_owned_argument_on_middle_trap() {
    let program = Fixture::build(
        "over-application",
        r#"
(decl stage : String -> [String] -> String -> String)
(define (stage prefix)
  (if (int= (str-byte-len prefix) 0)
    (fn [xs] (if true (fn [text] text) (fn [text] text)))
    (fn [xs]
      (let [text (str-concat prefix (vec-get 0 xs))]
        (if (str= text "stage:ok")
          (fn [suffix] (str-concat text suffix))
          (fn [suffix] (str-concat text suffix)))))))
(decl main : [String] -> Int)
(define (main args)
  (let [later (str-concat "later" "!")
        input (if (int= (vec-len args) 0) [] ["ok"])
        result (((stage "stage:") input)
                (let [_ (io-println "third argument")] later))]
    (io-println result)
    0))
"#,
    );
    program.run(&["ok"], "third argument\nstage:oklater!\n", Exit::Success);
    program.run(
        &[],
        "",
        Exit::Trap {
            message: "vector index out of bounds",
            origin: "(vec-get 0 xs)",
        },
    );
}

#[test]
fn recursive_shared_env_in_vec_and_map_on_return_and_trap() {
    let program = Fixture::build(
        "recursive-env",
        r#"
(define-type Payload (Payload String Int))
(decl dispatch : Payload -> IntMap String -> Pair (Int -> String) (Int -> String))
(define (dispatch payload m)
  (define (a n)
    (match payload
      [(Payload label max)
       (if (int= n 0)
         (str-concat label (int->str max))
         (b (- n 1)))]))
  (define (b n)
    (match (int-map-get n m)
      [(Some s) (str-concat s (vec-get n ["!"]))]
      [None (a (- n 1))]))
  (Pair a b))
(decl main : [String] -> Int)
(define (main args)
  (let [(Pair a b) (dispatch (Payload "env:" 9223372036854775807)
                              (int-map-insert 0 "map" (int-map-insert 2 "trap" int-map-empty)))
        xs [a b]
        m (int-map-insert 1 (vec-get 1 xs) int-map-empty)
        from-vec (vec-get 0 xs)]
    (io-println (from-vec 8))
    (match (int-map-get 1 m)
      [(Some f) (io-println (f (if (int= (vec-len args) 0) 0 10)))]
      [None (io-println "missing")])
    0))
"#,
    );
    program.run(&[], "env:9223372036854775807\nmap!\n", Exit::Success);
    program.run(
        &["trap"],
        "env:9223372036854775807\n",
        Exit::Trap {
            message: "vector index out of bounds",
            origin: r#"(vec-get n ["!"])"#,
        },
    );
}

#[test]
fn unique_map_and_iterative_drop_of_50_000_boxed_list_nodes() {
    let program = Fixture::build(
        "iterative-drop",
        r#"
(define-type Chain End (Link Int Chain))
(decl build : Int -> Chain -> Chain)
(define (build n acc)
  (if (int= n 0)
    acc
    (build (- n 1) (Link (+ 9223372036854775806 1) acc))))
(decl invert : Chain -> Chain -> Chain)
(define (invert source acc)
  (match source
    [End acc]
    [(Link value rest) (invert rest (Link (bit-not value) acc))]))
(decl count-min : Chain -> Int -> Int)
(define (count-min source count)
  (match source
    [End count]
    [(Link value rest) (count-min rest (if (int= value -9223372036854775808)
                                         (+ count 1)
                                         count))]))
(decl main : [String] -> Int)
(define (main args)
  (let [mapped (invert (build 50000 End) End)]
    (io-println (int->str (count-min mapped 0)))
    (match mapped
      [(Link value _) (io-println (int->str value))]
      [End (io-println "empty")])
    0))
"#,
    );
    assert!(
        program.run(&[], "50000\n-9223372036854775808\n", Exit::Success) >= 50_000,
        "each uniquely owned source node should supply a same-size reuse token"
    );
}

#[test]
fn boxed_int_extrema_through_polymorphic_owners_and_tail_calls() {
    Fixture::build(
        "boxed-int",
        r#"
(decl identity : a -> a)
(define (identity x) x)
(decl forward : Int -> a -> a)
(define (forward n x)
  (if (int= n 0) (identity x) (forward (- n 1) x)))
(decl main : [String] -> Int)
(define (main args)
  (let [max (forward 25 (+ 9223372036854775806 1))
        min (identity (- -9223372036854775807 1))
        xs (identity [(Some (Pair max min)) (Some (Pair min max))])
        m (int-map-insert max (vec-get 0 xs)
             (int-map-insert min (vec-get 1 xs) int-map-empty))]
    (vec-fold
      (fn [_ key]
        (match (int-map-get key m)
          [(Some (Some (Pair x y)))
           (io-println (int->str (forward 5 x)))
           (io-println (int->str (identity y)))
           (match x
             [9223372036854775807 (io-println "max")]
             [-9223372036854775808 (io-println "min")]
             [_ (io-println "wrong")])]
          [_ (io-println "missing")]))
      () [max min])
    0))
"#,
    )
    .run(
        &[],
        "9223372036854775807\n-9223372036854775808\nmax\n-9223372036854775808\n9223372036854775807\nmin\n",
        Exit::Success,
    );
}

#[test]
fn vec_callback_trap_releases_partial_output_and_owned_inputs() {
    let program = Fixture::build(
        "vec-callback",
        r#"
(define-type Entry (Entry String Int))
(decl main : [String] -> Int)
(define (main args)
  (let [prefix (str-concat "fresh" ":")
        denominator (vec-len args)
        xs [(Entry "a" 1) (Entry "b" 1) (Entry "c" denominator) (Entry "d" 1)]
        ys (vec-map (fn [e] (match e [(Entry text n)
                                     (io-print text)
                                     (Entry (str-concat prefix text) (/ 9223372036854775807 n))]))
                    xs)]
    (io-println "")
    (match (vec-get 2 ys)
      [(Entry text n) (io-println (str-concat text (int->str n)))])
    0))
"#,
    );
    program.run(&["ok"], "abcd\nfresh:c9223372036854775807\n", Exit::Success);
    program.run(&[], "abc", division_by_zero("(/ 9223372036854775807 n)"));
}

#[test]
fn map_updates_replace_aliased_heap_values_and_preserve_snapshots() {
    let program = Fixture::build(
        "map-updates",
        r#"
(define-type Payload (Payload Int String))
(decl read-payload : Option Payload -> Unit)
(define (read-payload x)
  (match x
    [(Some (Payload n text)) (io-println (str-concat (int->str n) text))]
    [None (io-println "missing")]))
(decl main : [String] -> Int)
(define (main args)
  (let [old (Payload 9223372036854775807 "/old")
        new (Payload -9223372036854775808 "/new")
        i (int-map-insert 3 old (int-map-insert 2 old (int-map-insert 1 old int-map-empty)))
        s (str-map-insert "c" old (str-map-insert "b" old (str-map-insert "a" old str-map-empty)))
        i-branch (int-map-insert 2 new i)
        s-branch (str-map-insert "b" new s)]
    (read-payload (int-map-get 2 i))
    (read-payload (str-map-get "b" s))
    (read-payload (int-map-get 2 i-branch))
    (read-payload (str-map-get "b" s-branch))
    (let [i (int-map-remove 2 (int-map-insert 2 old i))
          s (str-map-remove "b" (str-map-insert "b" old s))]
      (read-payload (int-map-get 2 i))
      (read-payload (int-map-get 3 i))
      (read-payload (str-map-get "b" s))
      (read-payload (str-map-get "c" s))
      0)))
"#,
    );
    assert!(
        program.run(
            &[],
            concat!(
                "9223372036854775807/old\n9223372036854775807/old\n",
                "-9223372036854775808/new\n-9223372036854775808/new\n",
                "missing\n9223372036854775807/old\nmissing\n9223372036854775807/old\n"
            ),
            Exit::Success,
        ) > 0
    );
}
