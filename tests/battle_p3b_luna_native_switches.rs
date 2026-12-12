//! Deep native switch, cancellation, and cleanup regressions.
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Binary(PathBuf);

impl Drop for Binary {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn source(body: &str) -> String {
    format!(
        r#"(module luna)
        (decl ignore : a -> Unit) (define (ignore _) ())
        (decl main : [String] -> Int) (define (main args) {body})"#
    )
}

impl Binary {
    fn build(src: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "native-switch-luna-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let file = dir.join("test.gneiss");
        fs::write(&file, src).unwrap();
        let build = Command::new(env!("CARGO_BIN_EXE_gneiss"))
            .args(["build", "--frontend", "seed", "--no-stdlib", "-o"])
            .arg(dir.join("program"))
            .arg(file)
            .output()
            .unwrap();
        assert!(
            build.status.success(),
            "{}\n{src}",
            String::from_utf8_lossy(&build.stderr)
        );
        Self(dir)
    }

    fn command(&self, workers: usize) -> Command {
        let mut command = Command::new(self.0.join("program"));
        command
            .env("GNEISS_WORKERS", workers.to_string())
            .env("GNEISS_RT_STATS", "1")
            .env_remove("GNEISS_FUEL");
        command
    }

    fn check(&self, code: i32, stdout: &[u8]) {
        for workers in [1, 4] {
            let output = self.command(workers).output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(code), "{stderr}");
            assert!(
                stderr.ends_with(" live_allocs=0\n"),
                "workers={workers}: {stderr}"
            );
            assert_eq!(output.stdout, stdout, "workers={workers}: {stderr}");
        }
    }

    fn check_either(&self, code: i32, first: &[u8], second: &[u8]) {
        for workers in [1, 4] {
            let output = self.command(workers).output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(code), "{stderr}");
            assert!(
                stderr.ends_with(" live_allocs=0\n"),
                "workers={workers}: {stderr}"
            );
            assert!(
                output.stdout == first || output.stdout == second,
                "workers={workers}: stdout={:?}, stderr={stderr}",
                String::from_utf8_lossy(&output.stdout)
            );
        }
    }
}

#[test]
fn five_nested_switches_drain_hooks_inside_out_and_cancel_daemons() {
    let src = source(
        r#"(decl descend : Int -> Chan Int -> Chan Int -> Int)
        (define (descend depth audit blocked)
          (match (with-switch (fn [s]
            (let [_ (switch-on-release s (fn [_] (ignore (chan-send audit (+ (* depth 10) 1)))))
                  _ (switch-on-release s (fn [_] (ignore (chan-send audit (+ (* depth 10) 2)))))
                  _ (fiber-fork s (fn [_] (fiber-yield ()) depth))
                  _ (fiber-fork-daemon s (fn [_] (ignore (chan-recv blocked)) depth))]
              (if (int= depth 5) 42 (descend (+ depth 1) audit blocked)))))
            [(Ok value) value] [_ 0]))
        (let [audit (chan-make 16) blocked (chan-make 0)
              answer (descend 1 audit blocked)
              values (vec-from-fn 10 (fn [_] (match (chan-recv audit) [(Ok n) n] [_ 0])))]
          (vec-fold (fn [_ n] (io-println (int->str n))) () values)
          answer)"#,
    );
    Binary::build(&src).check(42, b"52\n51\n42\n41\n32\n31\n22\n21\n12\n11\n");
}

#[test]
fn nested_trap_is_data_and_outer_switch_survives() {
    let src = source(
        r#"(match (with-switch (fn [outer]
          (switch-on-release outer (fn [_] (io-print "outer-hook")))
          (let [sibling (fiber-fork outer (fn [_] (fiber-yield ()) 9))
                inner (with-switch (fn [inner]
                  (switch-on-release inner (fn [_] (io-print "inner-hook")))
                  (let [_ (fiber-fork inner (fn [_] (panic "inner-boom")))] 7)))]
            (match inner
              [(Err (Trapped "inner-boom")) (match (fiber-await sibling) [(Ok 9) 42] [_ 0])]
              [_ 0]))))
          [(Ok 42) 42] [_ 0])"#,
    );
    Binary::build(&src).check(42, b"inner-hookouter-hook");
}

#[test]
fn simultaneous_sibling_traps_keep_first_and_run_trapping_hooks() {
    let src = source(
        r#"(match (with-switch (fn [s]
          (switch-on-release s (fn [_] (io-print "old")))
          (switch-on-release s (fn [_] (panic "hook-boom")))
          (switch-on-release s (fn [_] (io-print "new")))
          (let [gate (chan-make 0)
                a (fiber-fork s (fn [_] (ignore (chan-recv gate)) (panic "fiber-a")))
                b (fiber-fork s (fn [_] (ignore (chan-recv gate)) (panic "fiber-b")))]
            (ignore (chan-send gate ()))
            (ignore (chan-send gate ()))
            (fiber-yield ())
            (Pair a b))))
          [(Err (Trapped _)) 42] [_ 0])"#,
    );
    Binary::build(&src).check(42, b"newold");
}

#[test]
fn cancel_nested_scope_and_blocked_awaiter_without_cancelling_target() {
    let src = source(
        r#"(match (with-switch (fn [outer]
          (let [victim_ready (chan-make 0)
                victim (fiber-fork outer (fn [_]
                    (with-switch (fn [inner]
                      (switch-on-release inner (fn [_] (io-print "nested-hook")))
                      (let [child (fiber-fork inner (fn [_] (ignore (chan-recv (chan-make 0))) 1))]
                        (ignore (chan-send victim_ready ()))
                        (fiber-await child))))))
                target_gate (chan-make 0)
                target (fiber-fork outer (fn [_] (ignore (chan-recv target_gate)) (io-print "target-finished") 17))
                waiter_ready (chan-make 0)
                waiter (fiber-fork outer (fn [_]
                  (ignore (chan-send waiter_ready ()))
                  (fiber-await target)))]
            (ignore (chan-recv victim_ready))
            (fiber-cancel victim)
            (ignore (chan-recv waiter_ready))
            (fiber-yield ())
            (fiber-cancel waiter)
            (match (Pair (fiber-await victim) (fiber-await waiter))
              [(Pair (Err Cancelled) (Err Cancelled))
                (ignore (chan-send target_gate ()))
                (match (fiber-await target) [(Ok 17) 42] [_ 0])]
              [_ 0]))))
          [(Ok 42) 42] [_ 0])"#,
    );
    Binary::build(&src).check_either(
        42,
        b"nested-hooktarget-finished",
        b"target-finishednested-hook",
    );
}
