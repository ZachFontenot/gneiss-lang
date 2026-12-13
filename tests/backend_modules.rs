//! Cross-backend module, derive, and self-hosted stdlib parity.
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-p3b-luna5-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, source: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, source).unwrap();
        path
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(command: &str, frontend: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    cmd.env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .args([
            command,
            "--frontend",
            frontend,
            "--sysroot",
            env!("CARGO_MANIFEST_DIR"),
            "-I",
            "compiler",
            "-I",
            "tools",
            "-I",
            "stdlib",
        ]);
    cmd
}

fn bun() -> Command {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".bun/bin/bun");
    Command::new(if home.is_file() { home } else { "bun".into() })
}

fn text(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).unwrap()
}

#[test]
fn self_hosted_modules_derives_and_stdlib_match_vm_native_and_js() {
    let dir = Temp::new();
    dir.write(
        "boxes.gneiss",
        r#"(module boxes)
(export BoxSig MakeBox Base BaseAlias Hidden)
(define-sig KeySig (type T) (decl bump : T -> T))
(define-sig BoxSig
  (type Key) (type Box)
  (decl make : Key -> Box) (decl read : Box -> Key))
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
(import gneiss.str as s)
(define-struct A (boxes.MakeBox boxes.Base))
(define-struct B (boxes.MakeBox boxes.BaseAlias))
(define-type Tree :derive [Eq Ord Show] (Leaf Int) (Branch Tree Tree))
(define-record Score :derive [Eq Ord Show] [points : Int] [label : String])
(decl main : [String] -> Int)
(define (main args)
  (let [parsed (p.parse-string
                 (do [x p.int _ (p.string ":") y p.int] (p.pure (Pair x y)))
                 "8:2")
        output (match parsed
          [(Ok (Pair x y))
            (let [scores (sort
                           (v.rev
                             (m.values
                               (m.insert 2 (Score (B.read (A.make x)) "high")
                                 (m.insert 1 (Score
                                   (boxes.Hidden.read (boxes.Hidden.make y)) "low")
                                   (m.empty ord.compare-int))))))]
              (io-println (show scores))
              (io-println (show (eq? (v.get 0 scores) (Score 3 "low"))))
              (io-println (show (ord.is-lt? (compare (Leaf 1) (Branch (Leaf 1) (Leaf 2))))))
              (io-println (show (do [head (v.first scores)] (Some head))))
              (io-println (match (do [n (v.first [])] (Some n))
                [(Some _) "unexpected"] [None "none"]))
              (io-println (match (do [_ (p.parse-string
                (do [n p.int] (p.pure n)) "bad")] (Ok 9))
                [(Ok _) "unexpected"] [(Err _) "short-circuited"]))
              (+ (v.len scores) (s.char-len s.empty)))]
          [(Err _) 0])]
    (match (do [n (Ok output)] (if (int= n 2) (Ok n) (Err "length")))
      [(Ok n) n] [(Err _) (io-println "short-circuited") 0])))"#,
    );

    let output = dir.0.join("program");
    let native_build = cli("build", "self-hosted")
        .args(["--target", "native", "-o"])
        .arg(&output)
        .arg(&entry)
        .output()
        .unwrap();
    assert!(
        native_build.status.success(),
        "{}",
        text(&native_build.stderr)
    );
    let js_path = dir.0.join("program.mjs");
    let js_build = cli("build", "self-hosted")
        .args(["--target", "js", "-o"])
        .arg(&js_path)
        .arg(&entry)
        .output()
        .unwrap();
    assert!(js_build.status.success(), "{}", text(&js_build.stderr));

    let vm = cli("run", "self-hosted").arg(&entry).output().unwrap();
    assert_eq!(vm.status.code(), Some(2), "{}", text(&vm.stderr));
    let native = Command::new(output)
        .env("GNEISS_RT_STATS", "1")
        .output()
        .unwrap();
    assert_eq!(
        native.status.code(),
        vm.status.code(),
        "{}",
        text(&native.stderr)
    );
    let native_err = text(&native.stderr);
    assert!(native_err.ends_with(" live_allocs=0\n"), "{native_err}");
    assert_eq!(native.stdout, vm.stdout);
    assert_eq!(
        bun()
            .arg("run")
            .arg(js_path)
            .output()
            .map(|o| {
                assert_eq!(o.status.code(), vm.status.code(), "{}", text(&o.stderr));
                assert_eq!(o.stderr, vm.stderr);
                o.stdout
            })
            .unwrap(),
        vm.stdout
    );
    assert_eq!(vm.status.code(), Some(2));
    assert_eq!(
        text(&vm.stdout),
        "[(Score 3 \"low\") (Score 9 \"high\")]\ntrue\ntrue\n(Some (Score 3 \"low\"))\nnone\nshort-circuited\n"
    );
}
