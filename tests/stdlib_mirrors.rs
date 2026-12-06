//! Observable byte operations are exercised through Stage 0 source and verified Core.
use gneiss::{
    core::ir::DefId,
    resolve,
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
            "gneiss-mirrors-{}-{}",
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
(import gneiss.char as char)
(import gneiss.int as int)
(import gneiss.vec as vec)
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
fn mirrors_preserve_utf8_offsets_case_and_primitive_semantics() {
    run(
        r#"(define data (b.from-str "aéaé"))
(define (some-int n opt) (match opt [(Some got) (int= n got)] [None false]))"#,
        &[
            r#"(int= 10 (str.len "aéλ😀z"))"#,
            r#"(int= (str.len "aéλ😀z") (str.byte-len "aéλ😀z"))"#,
            r#"(int= 5 (str.char-len "aéλ😀z"))"#,
            r#"(int= 0 (str.char-len ""))"#,
            r#"(str.eq? "aé" (str.concat "a" "é"))"#,
            r#"(str.eq? "aéz" (str.concat-all ["" "a" "é" "z" ""]))"#,
            r#"(str.eq? "" (str.concat-all []))"#,
            r#"(str.lt? "a" "b")"#,
            r#"(str.eq? "azéλ😀" (str.to-lower "AZéλ😀"))"#,
            r#"(str.eq? "AZéλ😀" (str.to-upper "azéλ😀"))"#,
            r#"(str.eq? "éλ😀" (str.to-upper "éλ😀"))"#,
            r#"(str.eq? "" (str.to-lower ""))"#,
            r#"(some-int 5 (str.index-of-byte-from 169 3 "aéaé"))"#,
            r#"(int= -1 (index (str.index-of-byte-from 97 -1 "a")))"#,
            r#"(int= -1 (index (str.index-of-byte-from 256 0 "a")))"#,
            r#"(int= -1 (index (str.index-of-byte-from 97 2 "a")))"#,
            r#"(int= -1 (index (str.index-of-byte-from 97 1 "a")))"#,
            r"(int= 128512 (char.to-int #\😀))",
            r"(match (char.from-int 128512) [(Some c) (char.eq? c #\😀)] [None false])",
            "(match (char.from-int 55296) [None true] [_ false])",
            "(match (char.from-int 1114112) [None true] [_ false])",
            r#"(str.eq? "😀" (char.to-string #\😀))"#,
            r"(char.lt? #\a #\b)",
            r"(char.eq? #\z (char.to-lower #\Z))",
            r"(char.eq? #\A (char.to-upper #\a))",
            r"(char.eq? #\é (char.to-upper #\é))",
            "(int= 3 (vec.len (vec.push 3 [1 2])))",
            "(int= 3 (vec.get 2 (vec.push 3 [1 2])))",
            "(int= 6 (vec.fold + 0 (vec.from-fn 4 (fn [i] i))))",
            "(vec.is-empty? (vec.from-fn 0 (fn [_] (panic \"empty callback\"))))",
            "(int= 255 (b.get 0 (b.singleton 255)))",
            "(b.eq? data (b.concat (b.from-str \"aé\") (b.from-str \"aé\")))",
            "(b.eq? data (b.concat-all [b.empty (b.from-str \"aé\") b.empty (b.from-str \"aé\")]))",
            "(b.is-empty? (b.concat-all []))",
            "(some-int 5 (b.index-of-byte-from 169 3 data))",
            "(some-int 3 (b.index-of-from (b.from-str \"aé\") 1 data))",
            "(some-int 6 (b.index-of-from b.empty 6 data))",
            "(int= 2 (int.band 6 3))",
            "(int= 7 (int.bor 6 3))",
            "(int= 5 (int.bxor 6 3))",
            "(int= -1 (int.bnot 0))",
            "(int= -9223372036854775808 (int.shl 63 1))",
            "(int= -1 (int.shr 63 -1))",
            "(int= 1 (int.ushr 63 -1))",
        ],
    );
}
