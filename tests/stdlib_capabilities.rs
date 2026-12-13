#[path = "support/process.rs"]
mod process;
#[path = "support/temp.rs"]
mod temp;

use process::Process;
use std::{fs, process::Command, time::Duration};
use temp::Temp;

const PROGRAM: &str = r#"(module caps)
(import gneiss.bytes as bytes)
(import gneiss.fs as fs)
(import gneiss.net as net)
(import gneiss.flow as flow)
(import gneiss.http as http)

(decl unwrap : Result String a -> a)
(define (unwrap result)
  (match result [(Ok value) value] [(Err message) (panic message)]))

(decl check : String -> Bool -> Unit)
(define (check name passed) (if passed () (panic name)))

(decl failure : String -> Result String a -> Unit)
(define (failure expected result)
  (match result
    [(Ok _) (panic expected)]
    [(Err message) (check message (str= expected message))]))

(decl payload : Bytes)
(define payload (bytes.concat-all [(bytes.singleton 0) (bytes.singleton 255) (bytes.from-str "x")]))

(decl denied : Env -> Unit)
(define (denied mock)
  (failure "filesystem denied" (fs.subdir (env-fs mock) "../"))
  (failure "filesystem denied" (fs.read-bytes (env-fs mock) -1 "/invalid"))
  (failure "filesystem denied" (fs.write-text (env-fs mock) "guard" "changed"))
  (failure "network denied" (net.listen (env-net mock) "bad"))
  (failure "network denied" (net.connect (env-net mock) 0 "bad")))

(decl files : Fs -> Unit)
(define (files root)
  (let [child (unwrap (fs.subdir root "child"))]
    (unwrap (fs.write-bytes child "binary" payload))
    (check "binary" (bytes.eq? payload (unwrap (fs.read-bytes root 3 "child/binary"))))
    (failure "input too large" (fs.read-bytes child 2 "binary"))
    (failure "negative byte count" (fs.read-bytes child -1 "binary"))
    (failure "invalid UTF-8" (fs.read-text child 3 "binary"))
    (unwrap (fs.write-text child "text" "λ"))
    (check "text" (str= "λ" (unwrap (fs.read-text child 2 "text"))))
    (failure "input too large" (fs.read-text child 1 "text"))
    (failure "invalid relative path" (fs.subdir child ".."))
    (failure "invalid relative path" (fs.read-text child 32 "../guard"))
    (failure "invalid relative path" (fs.write-text child "../guard" "escaped"))))

(decl serve : net.Listener -> Unit)
(define (serve listener)
  (let [conn (unwrap (net.accept 5000 listener))
        request (unwrap (flow.read-all 256 (net.connection-source conn)))
        sink (net.connection-sink conn)]
    (check "GET" (bytes.eq? request
      (bytes.from-str "GET /bytes HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\n\r\n")))
    (unwrap (flow.write-text sink "HTTP/1.0 201 Created\r\nContent-Length: 3\r\n\r\n"))
    (unwrap (flow-write sink payload))
    (unwrap (net.close conn))))

(decl fetch : Net -> String -> Unit)
(define (fetch grant address)
  (let [conn (unwrap (net.connect grant 5000 address))
        sink (net.connection-sink conn)
        source (net.connection-source conn)]
    (unwrap (http.write-get sink "localhost" "/bytes"))
    (unwrap (flow-close sink))
    (failure "flow closed" (flow-write sink payload))
    (let [response (unwrap (http.read-response 256 source))]
      (check "status" (int= 201 (http.response-status response)))
      (check "body" (bytes.eq? payload (http.response-body response))))
    (check "EOF" (bytes.is-empty? (unwrap (flow-read source 1))))
    (unwrap (net.close conn))
    (failure "flow closed" (flow-read source 1))))

(decl serve-persistent : net.Listener -> Unit)
(define (serve-persistent listener)
  (let [conn (unwrap (net.accept 5000 listener))
        source (net.connection-source conn)
        sink (net.connection-sink conn)]
    (define (receive method expected reuse?)
      (match (unwrap (http.read-request-head 512 8 source))
        [None (panic "early request EOF")]
        [(Some head)
          (let [(Pair data done) (unwrap (http.read-body 3 (http.request-head-body head)))
                policy (http.request-head-persistence head)]
            (check "method" (str= method (http.request-head-method head)))
            (check "request payload" (bytes.eq? expected data))
            (check "request reuse" (if (http.can-reuse? policy done) reuse? (not reuse?)))
            (if (str= method "HEAD")
              (unwrap (http.write-head-response sink http.Http11 200 [] policy (Some 3)))
              (unwrap (http.write-response sink http.Http11 200 [] policy payload))))]))
    (receive "HEAD" bytes.empty true)
    (receive "POST" payload true)
    (receive "GET" bytes.empty false)
    (unwrap (net.close conn))))

(decl fetch-persistent : Net -> String -> Unit)
(define (fetch-persistent grant address)
  (let [conn (unwrap (net.connect grant 5000 address))
        sink (net.connection-sink conn)
        source (net.connection-source conn)]
    (define (exchange method data policy expected)
      (unwrap (http.write-request sink method "localhost" "/bytes" [] policy data))
      (let [head (unwrap (http.read-response-head method 512 8 source))
            (Pair body done) (unwrap (http.read-body 3 (http.response-head-body head)))]
        (check "response status" (int= 200 (http.response-head-status head)))
        (check "length" (match (http.find-header-str "Content-Length" (http.response-head-headers head))
          [(Some "3") true] [_ false]))
        (check "response payload" (bytes.eq? expected body))
        (check "response reuse"
          (if (http.can-reuse? (http.response-head-persistence head) done)
            (match policy [http.KeepAlive true] [_ false])
            (match policy [http.Close true] [_ false])))))
    (exchange "HEAD" bytes.empty http.KeepAlive bytes.empty)
    (exchange "POST" payload http.KeepAlive payload)
    (exchange "GET" bytes.empty http.Close payload)
    (check "final EOF" (bytes.is-empty? (unwrap (flow-read source 1))))
    (unwrap (net.close conn))))

(decl cancel-accept : net.Listener -> Clock -> Unit)
(define (cancel-accept idle clock)
  (match (with-switch (fn [scope]
           (let [ready (chan-make 1)
                 waiting (fiber-fork scope (fn [_]
                   (let [_ (chan-send ready ())]
                     (net.accept 30000 idle))))
                 _ (chan-recv ready)]
             ; Let the accept park. Its deadline exceeds the process watchdog.
             (clock-sleep-ms clock 10)
             (fiber-cancel waiting)
             (fiber-await waiting))))
    [(Ok (Err Cancelled)) ()] [_ (panic "cancel accept")]))

(decl network : Net -> Clock -> Env -> Unit)
(define (network grant clock mock)
  (failure "expected listener" (net-local-addr grant))
  (failure "invalid socket address" (net.listen grant "localhost:0"))
  (failure "invalid timeout" (net.connect grant 0 "127.0.0.1:1"))
  (let [bind "127.0.0.1:0"
        idle (unwrap (net.listen grant bind))
        token (net.listener-token idle)]
    (failure "network denied" (net.listen token bind))
    (failure "network denied" (net.connect token 5000 (unwrap (net.local-addr idle))))
    (cancel-accept idle (env-clock mock))
    (cancel-accept idle clock)
    (unwrap (net.close-listener idle))
    (let [listener (unwrap (net.listen grant bind))
          address (unwrap (net.local-addr listener))]
      (failure "invalid timeout" (net.accept 0 listener))
      (failure "timed out" (net.accept 5 listener))
      (match (with-switch (fn [scope]
               (let [server (fiber-fork scope (fn [_]
                               (denied mock)
                               (serve listener)
                               (serve-persistent listener)))]
                 (fetch grant address)
                 (fetch-persistent grant address)
                 (fiber-await server))))
        [(Ok (Ok ())) ()] [_ (panic "server failed")])
      (unwrap (net.close-listener listener))
      (unwrap (net.close-listener listener))
      (failure "listener closed" (net.local-addr listener))
      (failure "listener closed" (net.accept 100 listener)))))

(decl main : [String] -> Int)
(define (main args)
  (with-env (fn [env]
    (files (env-fs env))
    (network (env-net env) (env-clock env)
      (mock-env (mock-clock 0) (mock-source payload) (mock-sink ())))
    (io-print "caps ok")
    0)))
"#;

fn exercise(command: &mut Command, native: bool) {
    let cwd = Temp::new();
    let guard = cwd.write("guard", "original");
    let text = cwd.write("child/text", "must be truncated");
    // Capture diagnostics without risking pipe backpressure while waiting for exit.
    let stdout = cwd.0.join("stdout");
    let stderr = cwd.0.join("stderr");
    command
        .current_dir(&cwd.0)
        .env_remove("GNEISS_FUEL")
        .stdout(fs::File::create(&stdout).unwrap())
        .stderr(fs::File::create(&stderr).unwrap());
    let mut child = Process(command.spawn().unwrap());
    let status = child.wait_for(Duration::from_secs(20));
    let err = fs::read_to_string(stderr).unwrap();
    assert!(
        status.is_some_and(|s| s.success()),
        "{command:?}: {status:?}\n{err}"
    );
    if native {
        assert!(err.ends_with(" live_allocs=0\n"), "{err}");
    }
    assert_eq!(fs::read(stdout).unwrap(), b"caps ok");
    assert_eq!(
        fs::read(cwd.0.join("child/binary")).unwrap(),
        [0, 255, b'x']
    );
    assert_eq!(fs::read_to_string(text).unwrap(), "λ");
    assert_eq!(fs::read_to_string(guard).unwrap(), "original");
}

#[test]
fn directory_and_loopback_capabilities_across_runtimes() {
    const CLI: &str = env!("CARGO_BIN_EXE_gneiss");
    const ROOT: &str = env!("CARGO_MANIFEST_DIR");
    let dir = Temp::new();
    let source = dir.write("caps.gneiss", PROGRAM);
    let binary = dir.0.join("program");
    // Pay for self-hosted compilation and linking just once across worker counts.
    let build = Command::new(CLI)
        .args([
            "build",
            "--frontend",
            "self-hosted",
            "--sysroot",
            ROOT,
            "-o",
        ])
        .arg(&binary)
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    for workers in ["1", "4"] {
        exercise(
            Command::new(&binary)
                .env("GNEISS_WORKERS", workers)
                .env("GNEISS_RT_STATS", "1"),
            true,
        );
    }
    let core = dir.0.join("caps.core");
    let emit = Command::new(CLI)
        .args(["emit-core", "--frontend", "self-hosted", "--sysroot", ROOT])
        .arg(&source)
        .stdout(fs::File::create(&core).unwrap())
        .output()
        .unwrap();
    assert!(
        emit.status.success(),
        "{}",
        String::from_utf8_lossy(&emit.stderr)
    );
    for workers in ["1", "4"] {
        exercise(
            Command::new(CLI)
                .args(["run-core", "--entry", "caps.main", "--workers", workers])
                .arg(&core),
            false,
        );
    }
}
