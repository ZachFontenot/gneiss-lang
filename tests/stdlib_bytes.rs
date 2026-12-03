//! Observable byte operations are exercised through Stage 0 source and verified Core.
use gneiss::{
    core::ir::DefId,
    resolve,
    span::Span,
    types::infer,
    vm::{compile, host_io::SandboxHostIo, vm::Vm},
};
use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-bytes-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stdlib_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("stdlib")
}

fn resolve_entry(source: &str) -> resolve::Program {
    let dir = TempDir::new();
    let entry = dir.0.join("test.gneiss");
    fs::write(&entry, source).unwrap();
    resolve::load_with_roots(&entry, &[stdlib_root()]).unwrap()
}

fn vm(program: &resolve::Program) -> Vm {
    let core = infer::infer(program).unwrap_or_else(|e| {
        let source = &program.sources[e.span.file_id as usize];
        panic!(
            "{} at {:?}",
            e,
            &source.text[e.span.start as usize..e.span.end as usize]
        );
    });
    Vm::new(compile::compile(&core).unwrap())
}

fn run(definitions: &str, checks: &[&str]) -> Vm {
    let mut source = format!(
        r#"(module test)
(import gneiss.bytes as b)
(import gneiss.str as str)
(define (unwrap result) (match result [(Ok x) x] [(Err message) (panic message)]))
(define (index opt) (match opt [(Some x) x] [None -1]))
(define (error-is expected result) (match result [(Ok _) false] [(Err e) (str= expected e)]))
{definitions}
(define (main args)
"#
    );
    for (i, expr) in checks.iter().enumerate() {
        writeln!(source, "(if {expr} () (panic \"check {i}\"))").unwrap();
    }
    source.push_str("0)");
    let program = resolve_entry(&source);
    let mut vm = vm(&program);
    vm.set_host_io(Rc::new(SandboxHostIo));
    if let Err(trap) = vm.run(&DefId("test.main".into()), &[]) {
        if let Some(index) = trap
            .message
            .strip_prefix("check ")
            .and_then(|i| i.parse::<usize>().ok())
        {
            panic!("failed Gneiss assertion: {}", checks[index]);
        }
        panic!("{trap:?}");
    }
    vm
}

#[test]
fn bytes_primitives_and_data_last_wrappers() {
    run(
        r#"
(define text "aéaé")
(define data (b.from-str text))
(define pair (b.from-str "aé"))
(define comma (b.from-str ","))
(define parts (b.split-byte 44 (b.from-str ",a,,é,")))
(define long-needle (b.from-str "aaaaabaaaaaaaaaaaaab"))
(define tail (str-concat (str.repeat 300 "a") "?"))
(define view (b.slice 1 302 (b.from-str (str-concat ":" tail))))
"#,
        &[
            "(b.is-empty? b.empty)",
            "(int= 1 (bytes-len (bytes-singleton 0)))",
            "(int= 0 (bytes-get 0 (bytes-singleton 0)))",
            "(int= 255 (bytes-get 0 (bytes-singleton 255)))",
            "(int= (b.len data) 6)",
            "(int= (b.get 2 data) 169)",
            "(int= (index (b.get-opt 1 data)) 195)",
            "(int= (index (b.get-opt -1 data)) -1)",
            "(int= (index (b.get-opt 6 data)) -1)",
            "(str= text (unwrap (b.to-str data)))",
            r#"(error-is "invalid UTF-8" (b.to-str (b.slice 1 2 data)))"#,
            "(b.eq? pair (b.compact (b.slice 3 6 data)))",
            "(not (b.eq? data pair))",
            "(b.eq? data (bytes-concat pair pair))",
            "(b.eq? data (bytes-concat-many [b.empty pair b.empty pair]))",
            "(b.is-empty? (bytes-concat-many []))",
            "(b.is-empty? (b.slice 6 6 data))",
            "(int= 97 (b.get 0 view))",
            "(int= 300 (index (bytes-index-of-byte 63 299 view)))",
            r#"(int= 300 (index (bytes-index-of (b.from-str "?") 0 view)))"#,
            "(str= tail (unwrap (b.to-str (bytes-concat-many [b.empty view]))))",
            "(int= 5 (index (bytes-index-of-byte 169 3 data)))",
            "(int= -1 (index (bytes-index-of-byte 169 6 data)))",
            "(int= 3 (index (bytes-index-of pair 1 data)))",
            "(int= 6 (index (bytes-index-of b.empty 6 data)))",
            "(int= -1 (index (bytes-index-of data 0 pair)))",
            r#"(int= 4 (index (bytes-index-of long-needle 1 (b.from-str "aaaaaaaaabaaaaaaaaaaaaab"))))"#,
            "(int= 2 (index (str-index-of-byte 169 2 text)))",
            "(int= -1 (index (str-index-of-byte 169 6 text)))",
            r#"(int= -1 (index (str.index-of-byte 256 "é")))"#,
            r#"(str= "|é||λ|" (str.join "|" (str.split-char #\, ",é,,λ,")))"#,
            "(int= 2 (index (b.index-of-byte 169 data)))",
            "(int= 0 (index (b.index-of pair data)))",
            "(b.starts-with? pair data)",
            "(b.ends-with? pair data)",
            "(b.starts-with? b.empty data)",
            "(b.ends-with? b.empty data)",
            "(not (b.starts-with? data pair))",
            "(not (b.ends-with? comma data))",
            "(int= 5 (vec-len parts))",
            "(b.is-empty? (vec-get 0 parts))",
            r#"(b.eq? (b.from-str "a") (vec-get 1 parts))"#,
            "(b.is-empty? (vec-get 2 parts))",
            r#"(b.eq? (b.from-str "é") (vec-get 3 parts))"#,
            "(b.is-empty? (vec-get 4 parts))",
            "(int= 1 (vec-len (b.split-byte 44 b.empty)))",
            r#"(match (b.split-once (b.from-str "é") data)
               [(Some (Pair left right)) (and (b.eq? left (b.from-str "a")) (b.eq? right pair))] [None false])"#,
            "(match (b.split-once comma data) [(Some _) false] [None true])",
            "(match (b.split-once b.empty data) [(Some (Pair left right)) (and (b.is-empty? left) (b.eq? right data))] [None false])",
        ],
    );
}

fn assert_trap(call: &str, message: &str, sandbox: bool) {
    let source = format!(
        r#"(module test) (define data (bytes-from-str "é"))
(define (main args) (let [ignored {call}] 0))"#
    );
    let mut vm = vm(&resolve::resolve_source(&source).unwrap());
    if sandbox {
        vm.set_host_io(Rc::new(SandboxHostIo));
    }
    let error = vm.run(&DefId("test.main".into()), &[]).unwrap_err();
    assert_eq!(error.message, message, "{call}");
    let start = source.find(call).unwrap();
    assert_eq!(
        error.span,
        Span::new(0, start, start + call.len()),
        "{call}"
    );
}

#[test]
fn checked_byte_operations_trap_at_the_call() {
    for call in [
        "(bytes-get -1 data)",
        "(bytes-get 2 data)",
        "(bytes-slice -1 1 data)",
        "(bytes-slice 2 1 data)",
        "(bytes-slice 0 3 data)",
        "(bytes-index-of-byte 0 -1 data)",
        "(bytes-index-of-byte 255 3 data)",
        "(bytes-index-of data -1 data)",
        "(bytes-index-of data 3 data)",
        r#"(str-index-of-byte 0 -1 "é")"#,
        r#"(str-index-of-byte 255 3 "é")"#,
    ] {
        assert_trap(call, "bytes index out of bounds", false);
    }
    // An invalid byte takes precedence over an invalid start, as in indexOfByte.
    for call in [
        "(bytes-singleton -1)",
        "(bytes-singleton 256)",
        "(bytes-singleton -9223372036854775808)",
        "(bytes-singleton 9223372036854775807)",
        "(bytes-index-of-byte -1 0 data)",
        "(bytes-index-of-byte 256 3 data)",
        r#"(str-index-of-byte -1 3 "é")"#,
        r#"(str-index-of-byte 256 0 "é")"#,
    ] {
        assert_trap(call, "byte out of range", false);
    }
}

#[test]
fn binary_host_io_and_sandbox() {
    let dir = TempDir::new();
    let input = dir.0.join("input");
    let output = dir.0.join("output");
    let missing = dir.0.join("absent").join("file");
    fs::write(&input, [0xc0, 0x00, 0xff, 0x11]).unwrap();
    for call in [
        format!("(io-read-bytes {input:?})"),
        format!("(io-write-bytes {output:?} data)"),
    ] {
        assert_trap(&call, "host I/O is disabled in sandboxed evaluation", true);
    }
    assert!(!output.exists(), "sandbox write created a file");
    let source = format!(
        r#"
(module test)
(define (unwrap x) (match x [(Ok v) v] [(Err e) (panic e)]))
(define (failed? x) (match x [(Ok _) false] [(Err e) (int> (str-byte-len e) 0)]))
(define (main args)
  (let [data (unwrap (io-read-bytes {input:?}))]
    (unwrap (io-write-bytes {output:?} (bytes-slice 1 3 data)))
    (if (and (failed? (io-read-bytes {missing:?}))
             (failed? (io-write-bytes {missing:?} data)))
        (bytes-get 0 data) -1)))"#
    );
    let mut vm = vm(&resolve::resolve_source(&source).unwrap());
    assert_eq!(vm.run(&DefId("test.main".into()), &[]).unwrap(), 192);
    assert_eq!(fs::read(output).unwrap(), [0, 255]);
}

#[test]
fn builder_order_persistence_and_scale() {
    let vm = run(
        r#"
(define prefix (b.builder-push (b.from-str "first") b.builder-empty))
(define chunk (b.builder-push-str "é" prefix))
(define zeros (b.from-str (str.repeat 8192 "0")))
(define ones (b.from-str (str.repeat 8192 "1")))
(define (fill i acc)
  (if (int= i 512) (b.builder-finish acc)
    (fill (+ i 1) (b.builder-push (if (int= 0 (bit-and i 1)) zeros ones) acc))))
(define built (fill 0 chunk))
(define (ordered? i)
  (if (int= i 512) true
    (let [start (+ 7 (* 8192 i)) digit (+ 48 (bit-and 1 i))]
      (and (int= digit (b.get start built))
        (and (int= digit (b.get (+ 8191 start) built)) (ordered? (+ i 1)))))))
"#,
        &[
            "(b.is-empty? (b.builder-finish b.builder-empty))",
            r#"(b.eq? (b.from-str "first") (b.builder-finish prefix))"#,
            r#"(b.starts-with? (b.from-str "firsté") built)"#,
            "(int= 4194311 (b.len built))",
            "(ordered? 0)",
        ],
    );
    assert!(vm.max_frames < 64, "{} VM frames", vm.max_frames);
    // Appending into a fresh buffer on every push copies over a GiB here and
    // repeatedly crosses the VM's byte collection threshold. Chunk handles
    // plus one 4 MiB result stay comfortably inside this budget.
    assert!(
        vm.heap.collections < 32,
        "{} collections",
        vm.heap.collections
    );
}

#[test]
fn bytes_builder_contents_are_private() {
    let dir = TempDir::new();
    let entry = dir.0.join("test.gneiss");
    let import = "(import gneiss.bytes [Contents])";
    let source = format!("(module test)\n{import}\n(define (main args) 0)");
    fs::write(&entry, &source).unwrap();
    let error = resolve::load_with_roots(&entry, &[stdlib_root()]).unwrap_err();
    assert!(
        error.message.contains("item Contents is not exported"),
        "{error}"
    );
    let start = source.find(import).unwrap();
    assert_eq!(error.span, Span::new(0, start, start + import.len()));
}

#[test]
fn builder_rejects_out_of_range_octets() {
    let program = resolve_entry(
        r#"(module test)
           (import gneiss.bytes as b)
           (define (main args)
             (let [byte (if (int= 0 (vec-len args)) -1 256)
                   ignored (b.builder-push-byte byte b.builder-empty)]
               0))"#,
    );
    let mut vm = vm(&program);
    for args in [vec![], vec!["upper".to_owned()]] {
        let trap = vm.run(&DefId("test.main".into()), &args).unwrap_err();
        assert_eq!(trap.message, "byte out of range");
        let file = &program.sources[trap.span.file_id as usize];
        assert!(
            file.path.ends_with("gneiss/bytes.gneiss"),
            "{}",
            file.path.display()
        );
        assert_eq!(
            &file.text[trap.span.start as usize..trap.span.end as usize],
            "(bytes-singleton byte)"
        );
    }
}

#[test]
fn hexadecimal_and_rfc4648_base64() {
    run(
        r#"
(define (base64-vector raw encoded)
  (let [bytes (b.from-str raw)]
    (and (str= encoded (b.base64-encode bytes))
         (b.eq? bytes (unwrap (b.base64-decode encoded))))))
(define (build-all i acc)
  (if (int= i 256) (b.builder-finish acc)
    (build-all (+ i 1) (b.builder-push-byte i acc))))
(define all (build-all 0 b.builder-empty))
(define (all-in-order? i)
  (if (int= i 256) true
    (and (int= i (b.get i all)) (all-in-order? (+ i 1)))))
(define binary (unwrap (b.hex-decode "00aBC0c1f5FEff")))
(define high-bits (unwrap (b.hex-decode "fbff")))
"#,
        &[
            r#"(str= "" (b.hex-encode (unwrap (b.hex-decode ""))))"#,
            r#"(str= "00abc0c1f5feff" (b.hex-encode binary))"#,
            "(int= 255 (b.get 6 binary))",
            "(int= 256 (b.len all))",
            "(all-in-order? 0)",
            "(b.eq? all (unwrap (b.hex-decode (b.hex-encode all))))",
            "(b.eq? all (unwrap (b.base64-decode (b.base64-encode all))))",
            r#"(error-is "odd hex length" (b.hex-decode "a"))"#,
            r#"(error-is "invalid hex digit" (b.hex-decode "aG"))"#,
            r#"(error-is "invalid hex digit" (b.hex-decode "é"))"#,
            r#"(base64-vector "" "")"#,
            r#"(base64-vector "f" "Zg==")"#,
            r#"(base64-vector "fo" "Zm8=")"#,
            r#"(base64-vector "foo" "Zm9v")"#,
            r#"(base64-vector "foob" "Zm9vYg==")"#,
            r#"(base64-vector "fooba" "Zm9vYmE=")"#,
            r#"(base64-vector "foobar" "Zm9vYmFy")"#,
            r#"(str= "+/8=" (b.base64-encode high-bits))"#,
            r#"(b.eq? high-bits (unwrap (b.base64-decode "+/8=")))"#,
            r#"(error-is "invalid base64 length" (b.base64-decode "Zg="))"#,
            r#"(error-is "invalid base64 digit" (b.base64-decode "Zm?v"))"#,
            r#"(error-is "invalid base64 digit" (b.base64-decode "AA A"))"#,
            r#"(error-is "invalid base64 padding" (b.base64-decode "=AAA"))"#,
            r#"(error-is "invalid base64 padding" (b.base64-decode "A==="))"#,
            r#"(error-is "invalid base64 padding" (b.base64-decode "AA=A"))"#,
            r#"(error-is "invalid base64 padding" (b.base64-decode "AA==AAAA"))"#,
            r#"(error-is "invalid base64 padding" (b.base64-decode "AB=="))"#,
            r#"(error-is "invalid base64 padding" (b.base64-decode "AAB="))"#,
        ],
    );
}

#[test]
fn fixed_width_codecs_preserve_byte_order_and_all_64_bits() {
    let mut checks = Vec::new();
    for (width, value, decoded) in [
        (16, 0x1_81fd, 0x81fd),
        (16, -2, 65534),
        (32, 0x1_80c0feff, 0x80c0feff),
        (32, -2, 4294967294),
        (
            64,
            0xfedcba9876543210u64 as i64,
            0xfedcba9876543210u64 as i64,
        ),
        (64, i64::MIN, i64::MIN),
        (64, i64::MAX, i64::MAX),
    ] {
        for order in ["le", "be"] {
            let bytes = if order == "le" {
                value.to_le_bytes()[..width / 8].to_vec()
            } else {
                value.to_be_bytes()[8 - width / 8..].to_vec()
            };
            let hex = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
            let kind = format!("u{width}-{order}");
            checks.push(format!(
                r#"(str= "{hex}" (b.hex-encode (b.from-{kind} {value})))"#
            ));
            checks.push(format!(
                r#"(int= {decoded} (index (b.{kind} 1 (unwrap (b.hex-decode "ff{hex}")))))"#
            ));
            checks.push(format!(
                "(int= {decoded} (index (b.{kind} 0 (b.from-{kind} {value}))))"
            ));
        }
    }
    for kind in ["u16-be", "u16-le", "u32-be", "u32-le", "u64-be", "u64-le"] {
        for offset in [-1, 1, i64::MAX] {
            checks.push(format!(
                "(match (b.{kind} {offset} (b.from-{kind} 0)) [None true] [(Some _) false])"
            ));
        }
    }
    run("", &checks.iter().map(String::as_str).collect::<Vec<_>>());
}
