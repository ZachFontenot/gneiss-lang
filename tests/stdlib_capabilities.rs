#[path = "support/process.rs"]
mod process;
#[path = "support/temp.rs"]
mod temp;

use process::Process;
use std::{fs, process::Command, time::Duration};
use temp::Temp;

#[test]
fn scoped_cleanup_reports_only_the_first_error() {
    use gneiss::{
        core::ir::DefId,
        resolve,
        types::infer,
        vm::{compile, vm::Vm},
    };

    // Socket shutdown is idempotent, so inject a failing release directly
    // inside the module rather than relying on platform-specific TCP errors.
    let dir = Temp::new();
    let source = concat!(
        include_str!("../stdlib/gneiss/net.gneiss"),
        r#"
(decl main : [String] -> Int)
(define (main args)
  (let [release (fn [_] (Err "close"))
        acquire (fn [_] (Ok ()))
        success (scoped release (fn [_] (Ok ())) acquire)
        failure (scoped release (fn [_] (Err "callback")) acquire)]
    (match (Pair success failure)
      [(Pair (Err "close") (Err "callback")) 0]
      [_ 1])))"#
    );
    let entry = dir.write("gneiss/net.gneiss", source);
    let program = resolve::load_with_roots(&entry, std::slice::from_ref(&dir.0)).unwrap();
    let core = infer::infer(&program).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("gneiss.net.main".into()), &[]).unwrap(), 0);
}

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
  (failure "network denied" (net.with-listener (env-net mock) "bad" (fn [_] (panic "listen"))))
  (failure "network denied" (net.with-connection (env-net mock) 1 "bad" (fn [_] (panic "connect"))))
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

(decl receive : Chan a -> a)
(define (receive ch)
  (match (chan-recv ch) [(Ok value) value] [_ (panic "closed channel")]))

(decl send : Chan a -> a -> Unit)
(define (send ch value)
  (match (chan-send ch value) [(Ok ()) ()] [_ (panic "closed channel")]))

; Retain both resources outside the scopes so GC cannot hide missing cleanup.
(decl scoped-network : Net -> String -> Unit)
(define (scoped-network grant mode)
  (let [handles (chan-make 1) parked (chan-make 0)]
    (define (run _)
      (net.with-listener grant "127.0.0.1:0" (fn [listener]
        (net.with-connection grant 5000 (unwrap (net.local-addr listener)) (fn [conn]
          (unwrap (net.close (unwrap (net.accept 5000 listener))))
          (send handles (Pair listener conn))
          (match mode
            ["ok" (Ok 42)]
            ["error" (Err "callback")]
            ["trap" (panic "callback trap")]
            [_ (Ok (receive parked))]))))))
    (define (closed pair)
      (let [(Pair listener conn) pair]
        (failure "listener closed" (net.local-addr listener))
        (failure "flow closed" (flow-read (net.connection-source conn) 1))
        (failure "flow closed" (flow-write (net.connection-sink conn) payload))))
    (if (str= mode "cancel")
      (match (with-switch (fn [scope]
               (let [child (fiber-fork scope run) pair (receive handles)]
                 (fiber-cancel child)
                 (match (fiber-await child)
                   [(Err Cancelled) (closed pair)]
                   [_ (panic "cancelled callback returned")]))))
        [(Ok ()) ()] [_ (panic "cancel cleanup")])
      (let [result (with-switch run)]
        (check "scope outcome" (match result
          [(Ok (Ok 42)) (str= mode "ok")]
          [(Ok (Err "callback")) (str= mode "error")]
          [(Err (Trapped "callback trap")) (str= mode "trap")]
          [_ false]))
        (closed (receive handles))))))

; The peer reads only through the size line until the producer has returned.
; A chunk larger than TCP buffering keeps the external emitter in flight.
(decl escaped-emitter : Net -> net.Listener -> Result String Unit)
(define (escaped-emitter grant listener)
  (define (grow data)
    (if (int= (bytes.len data) 16777216) data (grow (bytes.concat data data))))
  (let [peer (unwrap (net.connect grant 5000 (unwrap (net.local-addr listener))))
        conn (unwrap (net.accept 5000 listener))
        source (net.connection-source peer)
        sink (net.connection-sink conn)
        data (grow (bytes.singleton 120))
        finished (chan-make 1)]
    (match (with-switch (fn [outer]
      (failure "chunk emitter closed" (http.write-response-stream sink http.Http11 200 [] http.Close
        (http.OutChunked (fn [emit]
          (let [_ (fiber-fork outer (fn [_] (send finished (emit data))))
                _ (unwrap (flow.read-until (bytes.from-str "\r\n\r\n") 512 source))
                size (unwrap (flow.read-exact 9 source))]
            (check "in flight" (bytes.eq? size (bytes.from-str "1000000\r\n")))
            (failure "chunk emitter closed" (emit payload))
            (Ok ()))))))
      ; No draining is needed to join the emitter. Only our marker may
      ; follow the partial payload when the borrowed sink is reused.
      (failure "chunk emitter closed" (receive finished))
      (let [reader (fiber-fork outer (fn [_] (unwrap (flow.read-all 16777216 source))))]
        (unwrap (flow-write sink payload))
        (unwrap (net.close conn))
        (match (fiber-await reader)
          [(Ok wire)
            (check "last write" (bytes.ends-with? payload wire))
            (check "partial chunk" (bytes.eq? (bytes.slice 0 (- (bytes.len wire) 3) wire)
              (bytes.slice 0 (- (bytes.len wire) 3) data)))]
          [_ (panic "reader failed")]))
      (net.close peer)))
      [(Ok result) result]
      [(Err (Trapped message)) (panic message)]
      [_ (panic "escaped emitter cancelled")])))

(decl server-loopback : Net -> Clock -> net.Listener -> Result String Unit)
(define (server-loopback grant clock listener)
  (let [address (unwrap (net.local-addr listener))
        ; The request timeout exceeds the watchdog: only drain cancellation
        ; can terminate the parked handler in time.
        config (http.ServerConfig 1024 16 2 5000 30000 250 5)
        stop (chan-make 0)
        entered (chan-make 3)
        release (chan-make 0)
        never (chan-make 0)
        cleaned (chan-make 1)
        finish (chan-make 0)]
    (define (reply data policy done)
      (Ok (http.HandlerResult (http.OutgoingResponse 200 []
        (http.OutChunked (fn [emit] (emit data))) policy) done)))
    (define (handler head)
      (let [path (http.request-head-target head)]
        (match path
          ["/trap" (panic "handler failed")]
          ["/fixed" (Ok (http.HandlerResult
            (http.OutgoingResponse 200 [] (http.OutBytes payload) http.KeepAlive) None))]
          ["/late" (send entered path) (reply payload http.Close None)]
          ["/slow" (send entered path) (receive never) (panic "unexpected wake")]
          ["/stream" (Ok (http.HandlerResult (http.OutgoingResponse 200 []
            (http.OutChunked (fn [emit]
              (let [_ (with-switch (fn [scope]
                (switch-on-release scope (fn [_] (send cleaned ())))
                (unwrap (emit payload))
                (receive never)))]
                (panic "producer resumed")))) http.KeepAlive) None))]
          ["/echo"
            (let [(Pair body proof) (unwrap (http.read-body 3 (http.request-head-body head)))]
              (reply body http.KeepAlive (Some proof)))]
          ["/hold" (send entered path) (receive release) (reply payload http.Close None)]
          ["/stuck"
            (let [_ (with-switch (fn [scope]
                       (switch-on-release scope (fn [_] (send cleaned ())))
                       (send entered path)
                       (receive never)))]
              (panic "unexpected wake"))]
          ["/drain" (send entered path) (receive finish) (reply payload http.KeepAlive None)]
          [_ (panic "bad path")])))
    (define (connect _) (unwrap (net.connect grant 5000 address)))
    (define (request conn path)
      (unwrap (http.write-request (net.connection-sink conn) "GET" "h" path [] http.KeepAlive bytes.empty)))
    (define (expect path) (check path (str= path (receive entered))))
    (define (eof conn)
      (check "server EOF" (bytes.is-empty? (unwrap (flow-read (net.connection-source conn) 1))))
      (unwrap (net.close conn)))
    (define (response conn)
      (let [head (unwrap (http.read-response-head "GET" 512 8 (net.connection-source conn)))
            (Pair body done) (unwrap (http.read-body 3 (http.response-head-body head)))]
        (check "chunked" (match (http.find-header-str "Transfer-Encoding" (http.response-head-headers head))
          [(Some "chunked") true] [_ false]))
        (check "stream" (bytes.eq? body payload))
        (check "boundary" (http.body-reusable? done))))
    (define (echo conn)
      (unwrap (http.write-request-stream (net.connection-sink conn) "POST" "h" "/echo" [] http.KeepAlive
        (http.OutChunked (fn [emit] (emit payload)))))
      (response conn))
    (failure "invalid HTTP server config" (http.serve clock listener stop
      (http.ServerConfig 1024 16 0 5000 5000 250 5) handler))
    (match (with-switch (fn [scope]
      (let [halt (chan-make 0)
            server (fiber-fork scope (fn [_] (http.serve clock listener halt
              (http.ServerConfig 1024 16 1 250 250 30000 5) handler)))
            conn (connect ())
            sink (net.connection-sink conn)
            source (net.connection-source conn)]
        (unwrap (http.write-request sink "HEAD" "h" "/fixed" [] http.KeepAlive bytes.empty))
        (let [head (unwrap (http.read-response-head "HEAD" 512 8 source))]
          (check "automatic HEAD" (match (http.find-header-str "Content-Length" (http.response-head-headers head))
            [(Some "3") true] [_ false])))
        (unwrap (http.write-request sink "POST" "h" "/fixed" [] http.KeepAlive payload))
        (let [head (unwrap (http.read-response-head "POST" 512 8 source))
              (Pair body _) (unwrap (http.read-body 3 (http.response-head-body head)))]
          (check "unconsumed" (match (http.response-head-persistence head) [http.Close true] [_ false]))
          (check "fixed" (bytes.eq? body payload)))
        (eof conn)
        (let [idle (connect ())] (echo idle) (eof idle))
        (let [slow (connect ())] (request slow "/slow") (expect "/slow") (eof slow))
        (let [stream (connect ()) source (net.connection-source stream)]
          (request stream "/stream")
          (check "stream status" (int= 200 (http.response-head-status
            (unwrap (http.read-response-head "GET" 512 8 source)))))
          (check "partial" (bytes.eq? (unwrap (flow.read-exact 8 source))
            (bytes.concat-all [(bytes.from-str "3\r\n") payload (bytes.from-str "\r\n")])))
          (eof stream)
          (check "cancelled producer" (match (chan-try-recv cleaned) [(Some (Ok ())) true] [_ false])))
        (chan-close halt)
        (fiber-await server))))
      [(Ok (Ok (Ok ()))) ()]
      [(Err (Trapped message)) (panic message)]
      [_ (panic "timeout server")])
    ; Both deadlines exceed the watchdog. Shutdown must interrupt an idle
    ; keep-alive read even if another request arrives during the drain.
    (match (with-switch (fn [scope]
      (let [halt (chan-make 0)
            server (fiber-fork scope (fn [_] (http.serve clock listener halt
              (http.ServerConfig 1024 16 2 30000 30000 30000 5) handler)))
            quiet (connect ()) late (connect ())]
        (echo quiet)
        (echo late)
        (send halt ())
        (let [_ (http.write-request (net.connection-sink late) "GET" "h" "/late" [] http.Close bytes.empty)]
          (eof quiet)
          (unwrap (net.close late))
          (fiber-await server)))))
      [(Ok (Ok (Ok ()))) (check "late dispatch" (match (chan-try-recv entered) [None true] [_ false]))]
      [(Err (Trapped message)) (panic message)]
      [_ (panic "idle shutdown")])
    (match (with-switch (fn [scope]
             (let [server (fiber-fork scope (fn [_] (http.serve clock listener stop config handler)))
                   first (connect ())]
               (echo first)
               (let [bad (connect ())]
                 (request bad "/trap")
                 (eof bad))
               (echo first)
               (request first "/hold")
               (expect "/hold")
               (let [stuck (connect ())]
                 (request stuck "/stuck")
                 (expect "/stuck")
                 (let [queued (connect ())]
                   (request queued "/drain")
                   (clock-sleep-ms clock 25)
                   (check "admission bound" (match (chan-try-recv entered) [None true] [_ false]))
                   (send release ())
                   (response first)
                   (eof first)
                   (expect "/drain")
                   ; Rendezvous with the full semaphore's stop alternative.
                   (send stop ())
                   (send finish ())
                   (response queued)
                   (eof queued)
                   (let [result (fiber-await server)]
                     (check "joined survivor" (match (chan-try-recv cleaned) [(Some (Ok ())) true] [_ false]))
                     (eof stuck)
                     result))))))
      [(Ok (Ok (Ok ())))
        (check "listener borrowed" (str= address (unwrap (net.local-addr listener))))
        (chan-close stop)
        (http.serve clock listener stop config handler)]
      [(Err (Trapped message)) (panic message)]
      [_ (panic "server failed to drain")])))

(decl main : [String] -> Int)
(define (main args)
  (with-env (fn [env]
    (files (env-fs env))
    (network (env-net env) (env-clock env)
      (mock-env (mock-clock 0) (mock-source payload) (mock-sink ())))
    (let [grant (env-net env)]
      (scoped-network grant "ok")
      (scoped-network grant "error")
      (scoped-network grant "trap")
      (scoped-network grant "cancel")
      (unwrap (net.with-listener grant "127.0.0.1:0" (escaped-emitter grant)))
      (unwrap (net.with-listener grant "127.0.0.1:0" (server-loopback grant (env-clock env)))))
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
