//! Stackful scheduler stress: native results and leak accounting against the VM.
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "coro-battle-{}-{}",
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

fn bounded(command: &mut Command) -> Output {
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let start = Instant::now();
    loop {
        if child.try_wait().unwrap().is_some() {
            return child.wait_with_output().unwrap();
        }
        if start.elapsed() > Duration::from_secs(30) {
            child.kill().unwrap();
            let output = child.wait_with_output().unwrap();
            panic!(
                "subprocess timed out: stdout={:?} stderr={:?}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn check(src: &str, workers: usize, expected_stdout: &str) {
    let dir = Temp::new();
    let source = dir.0.join("cc.gneiss");
    let exe = dir.0.join("program");
    fs::write(&source, src).unwrap();
    let cli = env!("CARGO_BIN_EXE_gneiss");
    let build = bounded(
        Command::new(cli)
            .args(["build", "--frontend", "seed", "--no-stdlib", "-o"])
            .arg(&exe)
            .arg(&source),
    );
    assert!(
        build.status.success(),
        "build stdout={} stderr={}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let vm = bounded(
        Command::new(cli)
            .args(["run", "--frontend", "seed", "--no-stdlib", "--workers", "1"])
            .arg(&source),
    );
    assert_eq!(
        vm.status.code(),
        Some(42),
        "VM stdout={} stderr={}",
        String::from_utf8_lossy(&vm.stdout),
        String::from_utf8_lossy(&vm.stderr)
    );
    assert_eq!(vm.stdout, expected_stdout.as_bytes());
    let native = bounded(
        Command::new(exe)
            .env("GNEISS_WORKERS", workers.to_string())
            .env("GNEISS_RT_STATS", "1")
            .env_remove("GNEISS_FUEL"),
    );
    let err = String::from_utf8_lossy(&native.stderr);
    assert_eq!(
        native.status.code(),
        vm.status.code(),
        "workers={workers} stdout={} stderr={err}; VM stderr={}",
        String::from_utf8_lossy(&native.stdout),
        String::from_utf8_lossy(&vm.stderr)
    );
    assert_eq!(native.stdout, vm.stdout, "workers={workers} stderr={err}");
    assert!(
        err.ends_with(" live_allocs=0\n"),
        "workers={workers} stderr={err}"
    );
    let (prefix, stats) = err
        .rsplit_once("reuse_hits=")
        .expect("missing runtime stats");
    let prefix = prefix
        .lines()
        .filter(|line| !line.starts_with("active_workers="))
        .collect::<Vec<_>>()
        .join("\n");
    if let Some(start) = src.find("(panic \"boom\")") {
        let end = start + "(panic \"boom\")".len();
        assert_eq!(
            prefix,
            format!("fiber_trap=boom trap_span=0:{start}..{end}")
        );
        assert!(vm.stderr.is_empty());
    } else {
        assert_eq!(
            prefix.as_bytes(),
            vm.stderr,
            "workers={workers} stats={stats}"
        );
    }
}

const SCALE: &str = r#"(module cc)
(define-type Payload (Item Int Int))
(decl main : [String] -> Int)
(define (main args)
 (match (with-switch (fn [s]
   (let [c (chan-make 0)
         jobs (vec-from-fn 256 (fn [i] (fiber-fork s (fn [_]
           (let [item (Item i (+ i 1))]
             (fiber-yield ())
             (match (chan-send c item) [(Ok ()) i] [_ (panic "send")]))))))
         total (vec-fold (fn [sum _] (match (chan-recv c)
           [(Ok (Item a b)) (+ sum (+ a b))] [_ (panic "recv")])) 0 jobs)
         returns (vec-fold (fn [sum h] (match (fiber-await h)
           [(Ok n) (+ sum n)] [_ (panic "await")])) 0 jobs)]
     (Pair total returns))))
   [(Ok (Pair 65536 32640)) 42] [_ 0]))"#;

const FAIR: &str = r#"(module cc)
(decl spin : Int -> Int)
(define (spin n) (spin (+ n 1)))
(decl main : [String] -> Int)
(define (main args)
 (match (with-switch (fn [s]
   (let [c (chan-make 0) ready (chan-make 4)
         jobs (vec-from-fn 4 (fn [_] (fiber-fork s (fn [_]
           (let [_ (chan-send ready ())] (spin 0))))))]
     (vec-fold (fn [_ _] (let [_ (chan-recv ready)] ())) () jobs)
     (let [responder (fiber-fork s (fn [_] (match (chan-recv c) [(Ok n) n] [_ 0])))]
     (let [_ (chan-send c 42)] ())
     (match (fiber-await responder) [(Ok 42)
       (vec-fold (fn [sum h] (fiber-cancel h)
         (match (fiber-await h) [(Err Cancelled) (+ 1 sum)] [_ 0])) 0 jobs)] [_ 0])))))
   [(Ok 4) 42] [_ 0]))"#;

const DEEP: &str = r#"(module cc)
(decl direct : Int -> Int)
(define (direct n) (if (int= n 0) 20 (direct (- n 1))))
(decl step : (Int -> Int) -> Int -> Int)
(define (step f n) (f n))
(decl dynamic : Int -> Int)
(define (dynamic n) (if (int= n 0) 22 (step dynamic (- n 1))))
(decl main : [String] -> Int)
(define (main args)
 (match (with-switch (fn [s]
   (let [a (fiber-fork s (fn [_] (direct 100000)))
         b (fiber-fork s (fn [_] (dynamic 50000)))]
     (match (Pair (fiber-await a) (fiber-await b))
       [(Pair (Ok x) (Ok y)) (+ x y)] [_ 0]))))
   [(Ok 42) 42] [_ 0]))"#;

const CANCEL: &str = r#"(module cc)
(decl spin : Int -> Int)
(define (spin n) (spin (+ n 1)))
(decl main : [String] -> Int)
(define (main args)
 (let [ready (chan-make 32) [blocked : Chan Int] (chan-make 0)
       result (with-switch (fn [s]
         (let [jobs (vec-from-fn 32 (fn [i] (fiber-fork s (fn [_]
           (let [_ (chan-send ready i)] ())
           (if (int< i 16) (spin 0)
             (match (chan-recv blocked) [(Ok n) n] [_ 0]))))))]
           (vec-fold (fn [_ _] (let [_ (chan-recv ready)] ())) () jobs)
           (let [_ (fiber-fork s (fn [_] (panic "boom")))] ())
           (chan-recv blocked))))]
   (match result [(Err (Trapped "boom")) 42] [_ 0])))"#;

macro_rules! case {
    ($name:ident, $src:ident, $workers:expr, $out:expr) => {
        #[test]
        fn $name() {
            check($src, $workers, $out);
        }
    };
}
case!(scale_one, SCALE, 1, "");
case!(scale_four, SCALE, 4, "");
case!(fair_one, FAIR, 1, "");
case!(fair_four, FAIR, 4, "");
case!(deep_one, DEEP, 1, "");
case!(deep_four, DEEP, 4, "");
case!(cancel_one, CANCEL, 1, "");
case!(cancel_four, CANCEL, 4, "");
