use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
fn execute(expr: &str) -> (i64, String) {
    let r = resolve::resolve_source(&format!("(module primitives) (define (main args) {expr})"))
        .unwrap();
    let c = infer::infer(&r).unwrap();
    let mut vm = Vm::new(compile::compile(&c).unwrap());
    let n = vm.run(&DefId("primitives.main".into()), &[]).unwrap();
    (n, vm.stdout)
}
#[test]
fn concurrency_primitives_execute_and_report_invalid_capacity() {
    assert_eq!(execute("(fiber-yield ()) 0").0, 0);
    let call = "(chan-make -1)";
    let source = format!("(module primitives) (define (main args) (let [_ {call}] 0))");
    let core = infer::infer(&resolve::resolve_source(&source).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    let trap = vm.run(&DefId("primitives.main".into()), &[]).unwrap_err();
    assert_eq!(trap.message, "negative channel capacity");
    let start = source.find(call).unwrap();
    assert_eq!(
        trap.span,
        gneiss::span::Span::new(0, start, start + call.len())
    );
}

#[test]
fn checked_integer_and_boolean_operations() {
    for (expr,n) in [("(+ 20 22)",42),("(- 20 22)",-2),("(* 7 6)",42),("(/ -7 3)",-2),("(mod -7 3)",-1),("(neg 42)",-42),("(if (and (int<= 1 1) (and (int>= 2 1) (and (int> 3 2) (and (int< 1 2) (bool= (not false) true))))) 42 0)",42),("(match (str->int (int->str -42)) [None 0] [(Some n) n])",-42)] {assert_eq!(execute(expr).0,n,"{expr}")}
}
#[test]
fn unicode_strings_and_characters() {
    for (expr, n) in [
        (r"(char->int #\u{1f600})", 128512),
        (r"(if (char= #\space #\u{20}) 1 0)", 1),
        ("(str-byte-len \"é😀\")", 6),
        ("(str-byte-at 1 \"é\")", 169),
        ("(if (str= (str-slice-bytes 2 6 \"é😀\") \"😀\") 1 0)", 1),
        (
            "(if (str= (chars->str (str->chars \"é😀\")) \"é😀\") 1 0)",
            1,
        ),
        ("(match (int->char 55296) [None 1] [(Some _) 0])", 1),
    ] {
        assert_eq!(execute(expr).0, n, "{expr}")
    }
}
#[test]
fn vector_builders_and_slices() {
    for (expr, n) in [
        ("(vec-fold + 0 (vec-from-fn 10 (fn [x] x)))", 45),
        ("(vec-len (vec-concat [1 2] (vec-push 3 [])))", 3),
        ("(vec-fold + 0 (vec-slice 1 3 [1 2 3 4]))", 5),
        ("(vec-len (vec-map (fn [x] (+ x 1)) []))", 0),
    ] {
        assert_eq!(execute(expr).0, n, "{expr}")
    }
}

#[test]
fn native_vector_combinators_cover_empty_single_and_mixed_inputs() {
    // Print each kept value. Delimit the two output vectors so omissions,
    // duplicates and order changes are all observable.
    let (_, out) = execute(
        r#"(define (row xs)
             (define (positive x) (int< 0 x))
             (vec-fold (fn [_ x] (io-print (int->str x))) () (vec-filter positive xs))
             (io-print "/")
             (vec-fold (fn [_ s] (io-print s)) ()
               (vec-filter-map (fn [x] (if (positive x) (Some (int->str x)) None)) xs))
             (io-print (if (vec-any? positive xs) "/any" "/none"))
             (io-print (if (vec-all? positive xs) "/all" "/some-missing"))
             (io-println (match (vec-find positive xs) [(Some x) (int->str x)] [None "-"])))
           (row (vec-concat-all []))
           (row (vec-concat-all [[4]]))
           (row (vec-concat-all [[0]]))
           (row (vec-concat-all [[] [-1 3] [] [2 -5] [3] []]))
           0"#,
    );
    assert_eq!(
        out,
        "//none/all-\n4/4/any/all4\n//none/some-missing-\n323/323/any/some-missing3\n"
    );
}

#[test]
fn native_vector_callbacks_run_left_to_right_and_stop_at_decisive_element() {
    for (op, call, expected) in [
        ("vec-any?", "(if (scan pred xs) 1 0)", 1),
        ("vec-all?", "(if (scan (fn [s] (not (pred s))) xs) 1 0)", 0),
        (
            "vec-find",
            "(match (scan pred xs) [(Some s) (str-byte-len s)] [None 0])",
            3,
        ),
    ] {
        let expression = format!(
            r#"(define (pred s) (io-print s)
                 (if (str= s "late") (panic "past decisive element") (str= s "hit")))
               (let [xs ["no" "hit" "late"] scan {op}] {call})"#
        );
        assert_eq!(execute(&expression), (expected, "nohit".into()), "{op}");
    }
    for (op, reply) in [("vec-filter", "false"), ("vec-filter-map", "(str->int s)")] {
        let expr = format!(
            r#"(let [scan ({op} (fn [s] (io-print s) {reply}))] (vec-len (scan ["c" "a" "b"])))"#
        );
        assert_eq!(execute(&expr), (0, "cab".into()), "{op}");
    }
}

#[test]
fn native_vector_filter_callbacks_retain_heap_values_through_collection() {
    // Filter holds an input of closures. Filter-map builds new closures that
    // capture distinct strings. Check every retained capture after more GC.
    let source = r#"(module primitives)
        (define (make i) (let [s (int->str i)] (fn [_] s)))
        (define (main args)
          (let [label (str-concat "item" ":")
                fs (vec-filter (fn [f] (int> (str-byte-len (str-concat label (f ()))) 0))
                               (vec-from-fn 3000 make))
                gs (vec-filter-map (fn [f]
                         (let [s (str-concat label (f ()))] (Some (fn [_] s)))) fs)]
            (vec-fold (fn [i g] (if (str= (g ()) (str-concat label (int->str i)))
                                     (+ i 1) (panic "lost closure capture"))) 0 gs)))"#;
    let core = infer::infer(&resolve::resolve_source(source).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("primitives.main".into()), &[]).unwrap(), 3000);
    assert!(vm.heap.collections >= 2);
}

#[test]
fn native_vector_callback_traps_point_to_callback_body() {
    let failure = r#"(panic "callback failed")"#;
    for (op, keep_going) in [
        ("vec-filter", "true"),
        ("vec-filter-map", "(Some n)"),
        ("vec-any?", "false"),
        ("vec-all?", "true"),
        ("vec-find", "false"),
    ] {
        let source = format!(
            "(module primitives) (define (main args)
                (let [ignored ({op} (fn [n] (if (int= n 2) {failure} {keep_going})) [1 2 3])] 0))"
        );
        let core = infer::infer(&resolve::resolve_source(&source).unwrap()).unwrap();
        let mut vm = Vm::new(compile::compile(&core).unwrap());
        let trap = vm.run(&DefId("primitives.main".into()), &[]).unwrap_err();
        assert_eq!(trap.message, "callback failed", "{op}");
        let start = source.find(failure).unwrap();
        assert_eq!(
            trap.span,
            gneiss::span::Span::new(0, start, start + failure.len()),
            "{op}"
        );
    }
}

#[test]
fn string_and_character_order_and_concatenation() {
    for (expression, expected) in [
        (r#"(if (str< "z" "é") 1 0)"#, 1),
        (r#"(if (str< "é" "z") 1 0)"#, 0),
        (r#"(if (str< "é" "é") 1 0)"#, 0),
        (r"(if (char< #\a #\λ) 1 0)", 1),
        (r"(if (char< #\λ #\a) 1 0)", 0),
        (r#"(if (str= (str-concat "é" "😀") "é😀") 1 0)"#, 1),
        (
            r#"(let [chars (str->chars "aé🦀")] (if (and (int= (vec-len chars) 3) (and (char= (vec-get 0 chars) #\a) (and (char= (vec-get 1 chars) #\é) (char= (vec-get 2 chars) #\🦀)))) 1 0))"#,
            1,
        ),
    ] {
        assert_eq!(execute(expression).0, expected, "{expression}");
    }
}

#[test]
fn vector_get_and_optional_hits_and_misses() {
    for (expression, expected) in [
        ("(vec-get 1 [10 20 30])", 20),
        ("(match (vec-get-opt 1 [10 20]) [(Some n) n] [None -1])", 20),
        ("(match (vec-get-opt 2 [10 20]) [(Some _) -1] [None 1])", 1),
        ("(match (vec-get-opt -1 [10 20]) [(Some _) -1] [None 1])", 1),
    ] {
        assert_eq!(execute(expression).0, expected, "{expression}");
    }
}

#[test]
fn vector_from_fn_preserves_index_order() {
    let (_, out) = execute("(let [xs (vec-from-fn 4 (fn [i] i))] (vec-fold (fn [u x] (io-println (int->str x))) () xs) 0)");
    assert_eq!(out, "0\n1\n2\n3\n");
}

#[test]
fn int_map_persistence_lookup_and_order() {
    let (n, out) = execute(
        r#"(let [empty int-map-empty
        one (int-map-insert 9 90 empty)
        two (int-map-insert -1 10 one)
        replaced (int-map-insert 9 99 two)
        removed (int-map-remove 9 replaced)]
        (io-println (int->str (vec-len (int-map-entries empty))))
        (io-println (int->str (vec-len (int-map-entries one))))
        (vec-fold (fn [u entry] (let [(Pair key value) entry]
          (io-println (str-concat (int->str key) (str-concat ":" (int->str value)))))) () (int-map-entries two))
        (io-println (int->str (match (int-map-get 9 two) [(Some n) n] [None -1])))
        (io-println (int->str (match (int-map-get 9 replaced) [(Some n) n] [None -1])))
        (io-println (int->str (match (int-map-get 9 removed) [(Some _) -1] [None 1])))
        (io-println (int->str (vec-len (int-map-entries removed))))
        (match (int-map-get -1 removed) [(Some n) n] [None -1]))"#,
    );
    assert_eq!(n, 10);
    assert_eq!(out, "0\n1\n-1:10\n9:90\n90\n99\n1\n1\n");
}

#[test]
fn str_map_unicode_order_lookup_removal_and_persistence() {
    let (n, out) = execute(
        r#"(let [empty str-map-empty
        one (str-map-insert "z" 1 empty)
        two (str-map-insert "a" 2 one)
        three (str-map-insert "é" 3 two)
        removed (str-map-remove "a" three)]
        (io-println (int->str (vec-len (str-map-entries empty))))
        (io-println (int->str (vec-len (str-map-entries one))))
        (io-println (int->str (vec-len (str-map-entries two))))
        (vec-fold (fn [u entry] (let [(Pair key value) entry] (io-println key))) () (str-map-entries three))
        (io-println (int->str (match (str-map-get "a" three) [(Some n) n] [None -1])))
        (io-println (int->str (match (str-map-get "a" removed) [(Some _) -1] [None 1])))
        (io-println (int->str (vec-len (str-map-entries removed))))
        (match (str-map-get "é" removed) [(Some n) n] [None -1]))"#,
    );
    assert_eq!(n, 3);
    assert_eq!(out, "0\n1\n2\na\nz\né\n2\n1\n2\n");
}

#[test]
fn file_io_ok_and_err_branches() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Dir(std::path::PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = Dir(std::env::temp_dir().join(format!(
        "gneiss-source-io-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&dir.0).unwrap();
    let path = dir.0.join("data.txt");
    let write = format!(
        r#"(match (io-write-file {:?} "hello é\n") [(Ok ()) 1] [(Err message) (panic message)])"#,
        path.to_str().unwrap()
    );
    assert_eq!(execute(&write).0, 1);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "hello é\n");
    let is_file = format!(
        r#"(if (and (io-is-file? {:?})
                   (and (not (io-is-file? {:?}))
                        (not (io-is-file? {:?}))))
              10
              -1)"#,
        path.to_str().unwrap(),
        dir.0.to_str().unwrap(),
        dir.0.join("missing.txt").to_str().unwrap()
    );
    assert_eq!(execute(&is_file).0, 10);
    let read = format!(
        r#"(match (io-read-file {:?}) [(Ok text) (io-print text) 2] [(Err message) (panic message)])"#,
        path.to_str().unwrap()
    );
    assert_eq!(execute(&read), (2, "hello é\n".into()));
    let missing = dir.0.join("absent").join("data.txt");
    for call in [
        format!("(io-read-file {:?})", missing.to_str().unwrap()),
        format!("(io-write-file {:?} \"data\")", missing.to_str().unwrap()),
    ] {
        let source = format!(
            "(match {call} [(Ok _) -1] [(Err message) (if (int> (str-byte-len message) 0) 3 -2)])"
        );
        assert_eq!(execute(&source).0, 3, "{call}");
    }
    assert!(!missing.exists());
}

#[test]
fn large_string_tail_recursive_byte_scan() {
    let text = "aé".repeat(16_667);
    let expected: i64 = text.bytes().map(i64::from).sum();
    let source = format!(
        r#"(define (scan s i total)
            (if (int= i (str-byte-len s)) total
                (scan s (+ i 1) (+ total (str-byte-at i s)))))
           (scan "{text}" 0 0)"#
    );
    assert_eq!(execute(&source).0, expected);
}

#[test]
fn thousands_of_lookups_on_large_maps() {
    for (kind, key) in [("int", "i"), ("str", "(int->str i)")] {
        let lookup_key = if kind == "int" {
            "(mod i 2000)"
        } else {
            "(int->str (mod i 2000))"
        };
        let source = format!(
            r#"(define (build i m)
                 (if (int= i 2000) m
                     (build (+ i 1) ({kind}-map-insert {key} (* i 2) m))))
               (define (scan i total m)
                 (if (int= i 5000) total
                     (match ({kind}-map-get {lookup_key} m)
                       [None (panic "missing map key")]
                       [(Some value) (scan (+ i 1) (+ total value) m)])))
               (let [m (build 0 {kind}-map-empty)]
                 (+ (scan 0 0 m) (vec-len ({kind}-map-entries m))))"#
        );
        let expected: i64 = (0..5000).map(|i| (i % 2000) * 2).sum::<i64>() + 2000;
        assert_eq!(execute(&source).0, expected, "{kind}");
    }
}

#[test]
fn persistent_maps_at_scale() {
    // Fixed-width decimal string keys have the same ascending order as integers.
    // Heap-allocated string values also exercise tracing through shared nodes.
    for (prefix, key) in [("int", "i"), ("str", "(int->str (+ 10000 i))")] {
        let source = r#"
        (define (key i) KEY)
        (define (build i end m)
          (if (int= i end) m
            (build (+ i 1) end (MAP-map-insert (key i) (int->str i) m))))
        (define (remove-many i m)
          (if (int= i 3000) m (remove-many (+ i 1) (MAP-map-remove (key i) m))))
        (define (unwrap x)
          (match x [(Some s) (match (str->int s) [(Some n) n] [None (panic "bad integer")])]
                   [None (panic "missing key")]))
        (define (sum-gets i end m acc)
          (if (int= i end) acc
            (sum-gets (+ i 1) end m (+ acc (unwrap (MAP-map-get (key i) m))))))
        (define (check-missing i m)
          (if (int= i 3000) ()
            (match (MAP-map-get (key i) m)
              [None (check-missing (+ i 1) m)]
              [(Some _) (panic "removed key remains")])) )
        (define (check-entries start end m)
          (let [entries (MAP-map-entries m)
                count (vec-fold (fn [i entry]
                  (let [(Pair k v) entry]
                    (if (KEYEQ k (key i))
                      (if (int= (unwrap (Some v)) i) (+ i 1) (panic "entry value"))
                      (panic "entry order")))) start entries)]
            (if (and (int= count end) (int= (vec-len entries) (- end start)))
              () (panic "entry count"))))
        (let [snapshot (build 0 5000 MAP-map-empty)
              full (build 5000 10000 snapshot)
              changed (MAP-map-insert (key 4000) "-1" full)
              removed (remove-many 0 changed)]
          (check-missing 0 removed)
          (check-entries 0 5000 snapshot)
          (check-entries 0 10000 full)
          (check-entries 3000 10000 (MAP-map-insert (key 4000) "4000" removed))
          (if (and (int= (sum-gets 0 5000 snapshot 0) 12497500)
              (and (int= (sum-gets 0 10000 full 0) 49995000)
                   (int= (sum-gets 3000 10000 removed 0) 45492499)))
            (match (MAP-map-get (key 5000) snapshot)
              [None 1] [(Some _) (panic "snapshot grew")])
            (panic "lookup sum")))
        "#
        .replace("KEYEQ", if prefix == "int" { "int=" } else { "str=" })
        .replace("KEY", key)
        .replace("MAP", prefix);
        assert_eq!(execute(&source).0, 1, "{prefix} map");
    }
}

#[test]
fn bitwise_operations_and_data_last_shifts() {
    for (expression, expected) in [
        ("(bit-and 12 10)", 8),
        ("(bit-or 12 10)", 14),
        ("(bit-xor 12 10)", 6),
        ("(bit-not 0)", -1),
        ("(bit-not -9223372036854775808)", i64::MAX),
        ("(bit-shl 0 -7)", -7),
        ("(bit-shl 63 1)", i64::MIN),
        ("(bit-shl 1 -9223372036854775808)", 0),
        ("(bit-shr 1 -7)", -4),
        ("(bit-shr 63 -7)", -1),
        ("(bit-ushr 1 -1)", i64::MAX),
        ("(bit-ushr 63 -1)", 1),
        ("(bit-ushr 0 -1)", -1),
    ] {
        assert_eq!(execute(expression).0, expected, "{expression}");
    }
}

#[test]
fn shifts_reject_invalid_counts_at_call_span() {
    for op in ["bit-shl", "bit-shr", "bit-ushr"] {
        for count in [-1, 64, i64::MIN, i64::MAX] {
            let expression = format!("({op} {count} 1)");
            let source = format!("(module primitives) (define (main args) {expression})");
            let resolved = resolve::resolve_source(&source).unwrap();
            let core = infer::infer(&resolved).unwrap();
            let mut vm = Vm::new(compile::compile(&core).unwrap());
            let trap = vm.run(&DefId("primitives.main".into()), &[]).unwrap_err();
            assert!(
                trap.message.contains("shift count out of range"),
                "{trap:?}"
            );
            let start = source.find(&expression).unwrap();
            assert_eq!(
                trap.span,
                gneiss::span::Span::new(0, start, start + expression.len())
            );
        }
    }
}

#[test]
fn native_map_lengths_preserve_snapshots() {
    for (kind, key) in [("int", "7"), ("str", "\"é\"")] {
        let expression = format!(
            r#"(let [empty {kind}-map-empty
            one ({kind}-map-insert {key} 1 empty)
            replaced ({kind}-map-insert {key} 2 one)
            removed ({kind}-map-remove {key} replaced)]
          (+ ({kind}-map-len empty)
             (+ (* 10 ({kind}-map-len one))
                (+ (* 100 ({kind}-map-len replaced))
                   (* 1000 ({kind}-map-len removed))))))"#
        );
        assert_eq!(execute(&expression).0, 110);
    }
}

#[test]
fn sandbox_denies_host_access_at_the_primitive_call_span() {
    use gneiss::vm::host_io::{LiveHostIo, SandboxHostIo};
    use std::rc::Rc;
    for expression in [
        r#"(io-read-file "forbidden")"#,
        r#"(io-write-file "forbidden" "contents")"#,
        r#"(io-is-file? "forbidden")"#,
        "(io-read-line ())",
    ] {
        let source =
            format!("(module sandbox) (define (main args) (let [ignored {expression}] 0))");
        let core = infer::infer(&resolve::resolve_source(&source).unwrap()).unwrap();
        let mut vm = Vm::new(compile::compile(&core).unwrap());
        vm.set_host_io(Rc::new(SandboxHostIo));
        let error = vm.run(&DefId("sandbox.main".into()), &[]).unwrap_err();
        assert_eq!(
            error.message,
            "host I/O is disabled in sandboxed evaluation"
        );
        let start = source.find(expression).unwrap();
        assert_eq!(
            error.span,
            gneiss::span::Span::new(0, start, start + expression.len())
        );
        if expression == "(io-read-line ())" {
            vm.set_host_io(Rc::new(LiveHostIo));
            let error = vm.run(&DefId("sandbox.main".into()), &[]).unwrap_err();
            assert_eq!(
                error.message,
                "io-read-line is unavailable in non-interactive live eval"
            );
            assert_eq!(
                error.span,
                gneiss::span::Span::new(0, start, start + expression.len())
            );
        }
    }
}

#[test]
fn sandbox_and_live_capture_output_in_cloned_vms() {
    use gneiss::vm::host_io::{HostIo, LiveHostIo, SandboxHostIo};
    use std::rc::Rc;
    let source = r#"(module output) (define (main args) (io-print "one") (io-println "two") (io-eprintln "three") 0)"#;
    let core = infer::infer(&resolve::resolve_source(source).unwrap()).unwrap();
    for host in [
        Rc::new(SandboxHostIo) as Rc<dyn HostIo>,
        Rc::new(LiveHostIo),
    ] {
        let mut vm = Vm::new(compile::compile(&core).unwrap());
        vm.set_host_io(host);
        let mut clone = vm.clone();
        assert_eq!(clone.run(&DefId("output.main".into()), &[]).unwrap(), 0);
        assert_eq!(clone.stdout, "onetwo\n");
        assert_eq!(clone.stderr, "three\n");
        assert!(vm.stdout.is_empty());
        assert!(vm.stderr.is_empty());
    }
}

#[test]
fn finite_fuel_stops_tail_recursion_and_vm_can_run_again() {
    let expression = "(spin n)";
    let source = "(module budget) (define (spin n) (spin n)) (define (main args) (spin 0))";
    let core = infer::infer(&resolve::resolve_source(source).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    vm.fuel = Some(1000);
    let error = vm.run(&DefId("budget.main".into()), &[]).unwrap_err();
    assert_eq!(error.message, "execution fuel exhausted");
    let start = source.rfind(expression).unwrap();
    assert_eq!(
        error.span,
        gneiss::span::Span::new(0, start, start + expression.len())
    );
    assert!(vm.stack.is_empty());
    assert!(vm.locals.is_empty());
    vm.fuel = None;
    let identity = vm.heap.alloc(gneiss::vm::heap::Object::Prim {
        op: gneiss::vm::prims::PrimId::IntToStr,
        args: vec![],
    });
    let value = vm.call(identity, gneiss::vm::heap::Value::Int(42)).unwrap();
    let gneiss::vm::heap::Value::Heap(id) = value else {
        panic!("expected String")
    };
    assert!(matches!(vm.heap.get(id), gneiss::vm::heap::Object::String(s) if s == "42"));
}

#[test]
fn cancellation_token_stops_running_tail_recursion() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };
    let source = "(module cancel) (define (spin n) (spin n))";
    let core = infer::infer(&resolve::resolve_source(source).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    vm.initialize().unwrap();
    let token = Arc::new(AtomicBool::new(false));
    vm.cancel = Some(Arc::clone(&token));
    vm.fuel = Some(50_000_000);
    let worker = std::thread::spawn(move || token.store(true, Ordering::Relaxed));
    let spin = vm.global(&DefId("cancel.spin".into())).unwrap();
    let error = vm.call(spin, gneiss::vm::heap::Value::Int(0)).unwrap_err();
    worker.join().unwrap();
    assert_eq!(error.message, "execution interrupted");
    let start = source.rfind("(spin n)").unwrap();
    // Cancellation may arrive at either the global load or recursive call;
    // both point precisely into the loop, never at a stale initializer span.
    assert!(
        [
            gneiss::span::Span::new(0, start, start + "(spin n)".len()),
            gneiss::span::Span::new(0, start + 1, start + 5),
        ]
        .contains(&error.span),
        "{error:?}"
    );
    assert!(vm.stack.is_empty());
    assert!(vm.locals.is_empty());
    vm.install_live(
        Default::default(),
        std::sync::Arc::new(Default::default()),
        Default::default(),
    );
}
