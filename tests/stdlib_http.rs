#[path = "support/temp.rs"]
mod temp;

use gneiss::{
    core::{ir::DefId, sexp::parse_core},
    vm::{
        bytecode::Program,
        compile,
        host_io::{HostError, HostIo, StdHostIo},
        vm::Vm,
    },
};
use std::{cell::RefCell, process::Command, rc::Rc, sync::OnceLock};
use temp::Temp;

const HELPERS: &str = r#"(module test)
(import gneiss.http as http)
(import gneiss.net as net)
(import gneiss.str as str)
(import gneiss.bytes as bytes)
(decl unwrap : Result String a -> a)
(define (unwrap result) (match result [(Ok x) x] [(Err message) (panic message)]))
(decl check : String -> Bool -> Unit)
(define (check name passed) (if passed () (panic name)))
(decl failure : String -> Result String a -> Unit)
(define (failure expected result)
  (match result [(Ok _) (panic expected)] [(Err message) (check message (str= expected message))]))
(decl read : String -> Result String http.Response)
(define (read text) (http.read-response 1024 (mock-source (bytes.from-str text))))
(decl request : Source -> http.RequestHead)
(define (request source)
  (match (unwrap (http.read-request-head 32768 16 source))
    [None (panic "missing request")] [(Some h) h]))
(decl response : String -> Source -> http.ResponseHead)
(define (response method source) (unwrap (http.read-response-head method 1024 16 source)))
(decl input : String -> Source)
(define (input text) (mock-source (bytes.from-str text)))
(decl chunked : String -> http.Body)
(define (chunked wire)
  (http.response-head-body (response "GET" (input
    (str.concat "HTTP/1.1 200 OK\r\nTransfer-Encoding:\tChUnKeD \r\n\r\n" wire)))))
(decl reusable : http.ResponseHead -> Bool)
(define (reusable head)
  (http.can-reuse? (http.response-head-persistence head)
    (unwrap (http.drain-body 0 (http.response-head-body head)))))
"#;

fn program() -> &'static Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let dir = Temp::new();
        let mut source = HELPERS.to_owned();
        for (name, body) in CASES {
            source.push_str(&format!(
                "(decl {name} : [String] -> Int)\n(define ({name} args)\n{body}\n0)\n"
            ));
        }
        let entry = dir.write("test.gneiss", &source);
        let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
            .args([
                "emit-core",
                "--frontend",
                "self-hosted",
                "--sysroot",
                env!("CARGO_MANIFEST_DIR"),
                "--root",
            ])
            .arg(&dir.0)
            .arg(entry)
            .env_remove("GNEISS_HOME")
            .env_remove("GNEISS_LIB")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let core = parse_core(0, &String::from_utf8(output.stdout).unwrap()).unwrap();
        compile::compile(&core).unwrap()
    })
}

fn run(name: &str, output: Rc<dyn HostIo>) {
    let mut vm = Vm::new(program().clone());
    vm.set_host_io(output);
    assert_eq!(vm.run(&DefId(format!("test.{name}")), &[]).unwrap(), 0);
}

macro_rules! cases {
    ($($name:ident => $body:literal),+ $(,)?) => {
        const CASES: &[(&str, &str)] = &[("writes", WRITES), ("failed", FAILED), ("idle", IDLE), $((stringify!($name), $body)),+];
        $(#[test]
        fn $name() { run(stringify!($name), Rc::new(Output::default())); })+
    };
}

cases! {
    chunked_consumers_and_pipelining => r#"
    (let [wire "1;foo=\"a;b\";b=c\r\na\r\n02\r\nbc\r\n0;end\r\nX-Checksum: xyz\r\n\r\n"
          source (input (str.concat-all ["POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n"
            wire "GET /next HTTP/1.1\r\nHost: h\r\n\r\n"]))
          head (request source)
          body (http.request-head-body head)
          (Pair data proof) (unwrap (http.read-body 3 body))
          sink (mock-sink ())]
      (check "decoded" (bytes.eq? data (bytes.from-str "abc")))
      (check "reuse" (http.can-reuse? (http.request-head-persistence head) proof))
      (check "pipeline" (str= "/next" (http.request-head-target (request source))))
      (failure "HTTP body already consumed" (http.drain-body 3 body))
      (check "copied" (http.body-reusable? (unwrap (http.copy-body sink (chunked wire)))))
      (check "bytes" (bytes.eq? data (mock-contents sink)))
      (check "drained" (http.body-reusable? (unwrap (http.drain-body 3 (chunked wire)))))
      (failure "input too large" (http.drain-body 2 (chunked wire)))
      (failure "input too large" (http.read-body 2 (chunked wire)))
      (check "pending" (not (http.body-empty? (chunked "0\r\n\r\n"))))
      (check "zero" (http.body-reusable? (unwrap (http.drain-body 0 (chunked "0\r\n\r\n"))))))"#,

    split_chunk_lines_and_bounded_payload_slices => r#"
    (let [prefix "POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\nPad: "
          payload (str.repeat 16385 "x")]
      (define (split offset)
        (let [pad (str.repeat (- offset (bytes.len (bytes.from-str prefix))) "p")
              head (request (input (str.concat-all [prefix pad "\r\n\r\n4001\r\n" payload "\r\n0\r\n\r\n"])))
              (Pair total done) (unwrap (http.fold-body (fn [n chunk]
                (check "slice" (int<= (bytes.len chunk) 8192))
                (Ok (+ n (bytes.len chunk)))) 0 (http.request-head-body head)))]
          (check "all" (int= 16385 total))
          (check "complete" (http.body-reusable? done))))
      (split 16375)
      (split 16372))"#,

    chunk_metadata_limits_and_syntax => r#"
    (let [drain (fn [wire] (http.drain-body 9 (chunked wire)))
          bad (fn [line] (failure "invalid chunk size" (drain (str.concat line "\r\n\r\n"))))
          trailers (fn [n] (drain (str.concat-all ["0\r\n" (str.repeat n "X: y\r\n") "\r\n"])))
          pad (fn [n] (drain (str.concat-all ["0\r\nX:" (str.repeat n "a") "\r\n\r\n"])))
          size (fn [n] (drain (str.concat-all ["0;" (str.repeat n "a") "\r\n\r\n"])))]
      (bad "") (bad "+1") (bad "-1") (bad "0xF") (bad "0 ") (bad "G")
      (bad "8000000000000000") (bad "0;") (bad "0;x=a\nb") (bad "0;x=\"bad\r\"")
      (bad "0;x=\"unclosed") (bad "0;x=")
      (check "HTAB" (http.body-reusable? (unwrap
        (drain "1;\tfoo=bar\r\nx\r\n0\t;\tkey\t=\t\"a\tb\"\r\n\r\n"))))
      (failure "input too large" (drain "7fffffffffffffff\r\n"))
      (failure "invalid chunk terminator" (drain "1\r\nabc"))
      (failure "unexpected EOF" (drain "2\r\na"))
      (failure "unexpected EOF" (drain "0\r\nX: a\r\n"))
      (failure "invalid HTTP header" (drain "0\r\nX : y\r\n\r\n"))
      (check "line" (http.body-reusable? (unwrap (size 1020)))) (failure "input too large" (size 1021))
      (check "budget" (http.body-reusable? (unwrap (pad 8186)))) (failure "input too large" (pad 8187))
      (check "count" (http.body-reusable? (unwrap (trailers 32)))) (failure "too many HTTP trailers" (trailers 33))
      (let [body (chunked "0\r\nHoSt: h\r\n\r\n")]
        (failure "forbidden HTTP trailer" (http.drain-body 0 body))
        (failure "HTTP body already consumed" (http.read-body 0 body)))
      (failure "forbidden HTTP trailer" (drain "0\r\nAuthorization: x\r\n\r\n"))
      (failure "forbidden HTTP trailer" (drain "0\r\nContent-Length: 0\r\n\r\n")))"#,

    transfer_encoding_policy => r#"
    (let [bad (fn [line] (failure "unsupported Transfer-Encoding"
            (http.read-request-head 512 8 (input (str.concat-all ["POST / HTTP/1.1\r\nHost: h\r\n" line "\r\n\r\n"])))))
          reply (fn [start] (http.read-response-head "GET" 512 8
            (input (str.concat start "\r\nTransfer-Encoding: chunked\r\n\r\n"))))]
      (bad "Transfer-Encoding: chunked, gzip")
      (bad "Transfer-Encoding: chunked, chunked")
      (bad "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked")
      (bad "Content-Length: 0\r\nTransfer-Encoding: chunked")
      (failure "unsupported Transfer-Encoding" (http.read-request-head 512 8
        (input "POST / HTTP/1.0\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n")))
      (failure "unsupported Transfer-Encoding" (reply "HTTP/1.0 200 OK"))
      (failure "prohibited Transfer-Encoding" (reply "HTTP/1.1 100 Continue"))
      (failure "prohibited Transfer-Encoding" (reply "HTTP/1.1 204 Empty"))
      (failure "unsupported Transfer-Encoding" (read "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")))"#,

    chunked_metadata_does_not_consume_next_response => r#"
    (let [source (input (str.concat-all [
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
            "HTTP/1.1 304 Cached\r\nTransfer-Encoding: chunked\r\n\r\n"
            "HTTP/1.1 204 Empty\r\n\r\n"]))]
      (check "HEAD" (reusable (response "HEAD" source)))
      (check "304" (reusable (response "GET" source)))
      (check "next" (int= 204 (http.response-head-status (response "GET" source)))))"#,

    streaming_emitter_lifetime_and_error_boundary => r#"
    (let [sink (mock-sink ())
          saved (chan-make 1)
          body (http.OutChunked (fn [emit]
            (let [_ (chan-send saved emit)]
              (unwrap (emit bytes.empty))
              (emit (bytes.from-str "0123456789")))))
          send (fn [version status] (http.write-response-stream sink version status [] http.Close body))]
      (failure "chunked encoding requires HTTP/1.1" (send http.Http10 200))
      (failure "unexpected HTTP response body" (send http.Http11 204))
      (failure "unexpected HTTP response body" (send http.Http11 205))
      (failure "unexpected HTTP response body" (send http.Http11 304))
      (failure "unexpected HTTP request body" (http.write-request-stream sink "TRACE" "h" "/" [] http.Close body))
      (check "untouched" (bytes.is-empty? (mock-contents sink)))
      (unwrap (send http.Http11 200))
      (match (chan-recv saved)
        [(Ok emit) (failure "chunk emitter closed" (emit bytes.empty))]
        [_ (panic "missing emitter")])
      (check "wire" (bytes.eq? (mock-contents sink) (bytes.from-str
        "HTTP/1.1 200 \r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\na\r\n0123456789\r\n0\r\n\r\n")))
      (failure "producer" (http.write-request-stream sink "POST" "h" "/" [] http.Close
        (http.OutChunked (fn [emit] (unwrap (emit (bytes.from-str "hi"))) (Err "producer")))))
      (check "unterminated" (bytes.ends-with? (bytes.from-str "1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n2\r\nhi\r\n")
        (mock-contents sink))))"#,

    server_head_stop_and_unfinished_body => r#"
    (let [wire "HEAD / HTTP/1.1\r\nHost: h\r\n\r\nPOST / HTTP/1.1\r\nHost: h\r\nContent-Length: 1\r\n\r\nxjunk"
          stop (chan-make 1)
          sink (mock-sink ())
          handler (fn [_] (Ok (http.HandlerResult
            (http.OutgoingResponse 200 [] (http.OutBytes (bytes.from-str "ok")) http.KeepAlive) None)))
          serve (fn [out] (http.serve-connection (mock-clock 0) stop http.default-server-config handler
            (net.Connection (input wire) out)))]
      (unwrap (serve sink))
      (check "forced close" (bytes.eq? (mock-contents sink) (bytes.from-str
        "HTTP/1.1 200 \r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nHTTP/1.1 200 \r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")))
      (failure "flow closed" (flow-write sink bytes.empty))
      (let [_ (chan-send stop ()) out (mock-sink ())]
        (unwrap (serve out))
        (check "stopped" (bytes.is-empty? (mock-contents out)))))"#,

    request_deadline_cancels_handler_and_producer => r#"
    (let [config (http.ServerConfig 512 8 1 20 10 10 5)]
      (define (slow producer?)
        (let [clock (mock-clock 0) sink (mock-sink ())
              conn (net.Connection (input "GET / HTTP/1.1\r\nHost: h\r\n\r\n") sink)]
          (failure "timed out" (http.serve-connection clock (chan-make 0) config
            (fn [_]
              (if producer? () (clock-sleep-ms clock 99))
              (Ok (http.HandlerResult (http.OutgoingResponse 200 []
                (http.OutChunked (fn [_] (clock-sleep-ms clock 99) (Ok ()))) http.Close) None))) conn))
          (check "deadline" (int= 10 (clock-now-ms clock)))
          (check "cancelled" (if producer?
            (bytes.ends-with? (bytes.from-str "\r\n\r\n") (mock-contents sink))
            (bytes.is-empty? (mock-contents sink))))))
      (slow true)
      (slow false))"#,

    get_validates_before_writing_and_borrows_sink => r##"
    (let [sink (mock-sink ())
          bad-host (fn [s] (failure "invalid HTTP host" (http.write-get sink s "/")))
          bad-target (fn [s] (failure "invalid HTTP target" (http.write-get sink "host" s)))]
      (bad-host "")
      (bad-host "a\r\nX: injected")
      (bad-host "a b")
      (bad-host "x#y")
      (bad-host "a/b")
      (bad-host "u@host")
      (bad-host "λ")
      (bad-host "example.org:abc")
      (bad-host "[::1]:80:90")
      (bad-target "")
      (bad-target "http://example.org/")
      (bad-target "/#fragment")
      (bad-target "/x y")
      (bad-target "/\t")
      (bad-target "/\r\nHost: injected")
      (bad-target "/λ")
      (bad-target "/%2g")
      (bad-target "/%")
      (check "no partial request" (int= 0 (bytes.len (mock-contents sink))))
      (unwrap (http.write-get sink "example.org:80" "/a%20b?q=x&n=1"))
      (check "request" (bytes.eq? (mock-contents sink)
        (bytes.from-str "GET /a%20b?q=x&n=1 HTTP/1.0\r\nHost: example.org:80\r\nConnection: close\r\n\r\n")))
      (unwrap (http.write-get sink "[::1]:80" "/"))
      (unwrap (flow-close sink))
      (failure "flow closed" (http.write-get sink "localhost" "/")))"##,

    binary_body_across_chunks_and_total_wire_limit => r#"
    (let [body (bytes.concat-all [(bytes.singleton 255) (bytes.singleton 0)
                  (bytes.from-str "\r\n\r\n") (bytes.from-str (str.repeat 9000 "x"))])
          head (bytes.from-str "HTTP/1.1 404 Missing\r\nX-Foo: a:b\r\ncOnTeNt-LeNgTh:\t09006 \t\r\n\r\n")
          wire (bytes.concat head body)
          size (bytes.len wire)
          source (mock-source wire)
          response (unwrap (http.read-response size source))]
      (check "status" (int= 404 (http.response-status response)))
      (check "binary" (bytes.eq? body (http.response-body response)))
      (check "borrowed at EOF" (int= 0 (bytes.len (unwrap (flow-read source 1)))))
      (failure "input too large" (http.read-response (- size 1) (mock-source wire)))
      (failure "negative byte count" (http.read-response -1 source))
      (unwrap (flow-close-source source))
      (failure "flow closed" (http.read-response size source)))
    (check "close delimited" (bytes.eq? (bytes.from-str "abc")
      (http.response-body (unwrap (read "HTTP/1.0 599 \r\n\r\nabc")))))
    (check "no content" (int= 204 (http.response-status (unwrap (read "HTTP/1.1 204 OK\r\n\r\n")))))"#,

    rejects_invalid_status_and_header_framing => r#"
    (let [bad (fn [line] (failure "invalid HTTP status line" (read (str.concat line "\r\n\r\n"))))
          header (fn [line] (failure "invalid HTTP header"
            (read (str.concat-all ["HTTP/1.0 200 OK\r\n" line "\r\n\r\n"]))))]
      (bad "")
      (bad "HTTP/2 200 OK")
      (bad "HTTP/1.1 199 Early")
      (bad "HTTP/1.1 600 Error")
      (bad "HTTP/1.1 +20 OK")
      (bad "HTTP/1.1 2000 OK")
      (bad "HTTP/1.1 200")
      (bad "HTTP/1.1 200\tOK")
      (bad "HTTP/1.1 200 OK\nX: value")
      (failure "invalid HTTP status line" (read "HTTP/1.1 200 OK\n\nbody"))
      (failure "missing HTTP header terminator" (read "HTTP/1.1 200 OK\r\nX: 1\r\n"))
      (header "no-colon")
      (header ": blank")
      (header "X : space")
      (header "X(a): bad")
      (header " folded: 1")
      (header "A: x\nB: y")
      (header "A: x\rB: y"))"#,

    rejects_ambiguous_or_inconsistent_body_lengths => r#"
    (let [bad (fn [value] (failure "invalid Content-Length"
            (read (str.concat-all ["HTTP/1.1 200 OK\r\nContent-Length: " value "\r\n\r\n"]))))]
      (bad "")
      (bad "0, 0")
      (bad "+0")
      (bad "-0")
      (bad "0 0")
      (bad "9223372036854775808"))
    (failure "unsupported Transfer-Encoding"
      (read "HTTP/1.1 200 OK\r\nContent-Length: 0\r\ntRaNsFeR-EnCoDiNg: chunked\r\n\r\n"))
    (failure "duplicate Content-Length"
      (read "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nCONTENT-LENGTH: 0\r\n\r\n"))
    (failure "Content-Length mismatch" (read "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nx"))
    (failure "Content-Length mismatch" (read "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\nx"))
    (failure "unexpected HTTP response body" (read "HTTP/1.1 204 Empty\r\n\r\nx"))
    (failure "unexpected HTTP response body" (read "HTTP/1.0 304 Cached\r\nContent-Length: 1\r\n\r\nx"))"#,

    split_crlf_binary_fields_and_pipelined_frames => r#"
    (let [start "POST /echo HTTP/1.1\r\nHost: localhost\r\nX-Pad: "
          pad (str.repeat (- 16383 (bytes.len (bytes.from-str start))) "a")
          wire (bytes.concat-all [
            (bytes.from-str (str.concat-all [start pad "\r\nX-Raw: \t"]))
            (bytes.singleton 255)
            (bytes.from-str "\t \r\nContent-Length:\t3\r\n\r\nabcOPTIONS * HTTP/1.0\r\nConnection: other, KeEp-AlIve\r\n\r\nGET / HTTP/1.1\r\nHost: [::1]:80\r\nConnection: cLoSe\r\nConnection: keep-alive\r\n\r\n")])
          source (mock-source wire)
          first (request source)
          fields (http.request-head-headers first)
          body (http.request-head-body first)
          (Pair data done) (unwrap (http.read-body 3 body))]
      (check "POST" (str= "POST" (http.request-head-method first)))
      (check "target" (str= "/echo" (http.request-head-target first)))
      (check "raw" (match (http.find-header "x-RAW" fields)
        [(Some b) (bytes.eq? b (bytes.singleton 255))] [_ false]))
      (check "binary" (match (http.find-header-str "X-Raw" fields) [None true] [_ false]))
      (check "text" (match (http.find-header-str "HOST" fields) [(Some "localhost") true] [_ false]))
      (check "payload" (bytes.eq? data (bytes.from-str "abc")))
      (check "fixed" (http.can-reuse? (http.request-head-persistence first) done))
      (failure "HTTP body already consumed" (http.drain-body 3 body))
      (let [second (request source)
            drained (unwrap (http.drain-body 0 (http.request-head-body second)))
            third (request source)
            empty (unwrap (http.drain-body 0 (http.request-head-body third)))]
        (check "star" (str= "*" (http.request-head-target second)))
        (check "version" (match (http.request-head-version second) [http.Http10 true] [_ false]))
        (check "explicit keep-alive" (http.can-reuse? (http.request-head-persistence second) drained))
        (check "empty" (http.body-reusable? empty))
        (check "close wins" (not (http.can-reuse? (http.request-head-persistence third) empty)))
        (check "clean EOF" (match (unwrap (http.read-request-head 42 1 source)) [None true] [_ false]))))"#,

    interim_budget_head_and_bodyless_statuses => r#"
    (let [early "HTTP/1.1 103 Early\r\nLink: /a\r\n\r\n"
          final "HTTP/1.1 200 OK\r\nContent-Length: 42\r\n\r\n"
          prefix (str.concat (str.repeat 8 early) final)
          size (bytes.len (bytes.from-str prefix))
          source (input (str.concat prefix "HTTP/1.1 204 \r\n\r\nHTTP/1.1 304 \r\nContent-Length: 8\r\n\r\nHTTP/1.0 200 \r\nContent-Length: 0\r\n\r\n"))
          head (unwrap (http.read-response-head "HEAD" size 1 source))]
      (check "final" (int= 200 (http.response-head-status head)))
      (check "HEAD" (reusable head))
      (check "204" (reusable (response "GET" source)))
      (check "304" (reusable (response "GET" source)))
      (check "1.0 default" (not (reusable (response "GET" source))))
      (failure "input too large" (http.read-response-head "HEAD" (- size 1) 1 (input prefix)))
      (failure "too many interim responses"
        (http.read-response-head "HEAD" 1024 1 (input (str.concat early prefix)))))"#,

    interim_close_survives_until_final_head => r#"
    (let [early "HTTP/1.1 103 Early Hints\r\nConnection: close\r\n\r\n"
          final "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"
          closed (fn [wire]
            (let [head (response "GET" (input wire))]
              (check "final" (int= 200 (http.response-head-status head)))
              (check "close" (match (http.response-head-persistence head) [http.Close true] [_ false]))
              (check "not reusable" (not (reusable head)))))]
      (closed (str.concat early final))
      (closed (str.concat-all [early "HTTP/1.1 100 Continue\r\n\r\n"
        "HTTP/1.1 200 OK\r\nConnection: keep-alive\r\nContent-Length: 0\r\n\r\n"])))"#,

    prohibited_lengths_are_stream_reader_only => r#"
    (let [bad (fn [wire] (failure "prohibited Content-Length"
            (http.read-response-head "GET" 512 8 (input wire))))
          legacy "HTTP/1.1 204 Empty\r\nContent-Length: 0\r\n\r\n"]
      (bad "HTTP/1.1 100 Continue\r\nContent-Length: 0\r\n\r\n")
      (bad "HTTP/1.1 103 Early Hints\r\nContent-Length: 1\r\n\r\n")
      (bad legacy)
      (bad "HTTP/1.1 204 Empty\r\nContent-Length: 1\r\n\r\n")
      (check "legacy 204" (int= 204 (http.response-status (unwrap (read legacy))))))"#,

    fixed_read_and_drain_preserve_next_head => r#"
    (let [payload (str.concat-all [(str.repeat 8192 "a") (str.repeat 8192 "b") "c"])
          source (input (str.concat-all ["HTTP/1.1 200 OK\r\nContent-Length: 16385\r\n\r\n" payload
            "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nxyzHTTP/1.1 204 Empty\r\n\r\n"]))
          first (response "GET" source)
          (Pair data done) (unwrap (http.read-body 16385 (http.response-head-body first)))]
      (check "chunk order" (bytes.eq? data (bytes.from-str payload)))
      (check "read boundary" (http.can-reuse? (http.response-head-persistence first) done))
      (let [second (response "GET" source)
            drained (unwrap (http.drain-body 3 (http.response-head-body second)))]
        (check "drain boundary" (http.can-reuse? (http.response-head-persistence second) drained))
        (check "next head" (int= 204 (http.response-head-status (response "GET" source))))))"#,

    zero_limit_probes_close_delimited_body => r#"
    (let [body (fn [data] (http.response-head-body (response "GET"
            (input (str.concat "HTTP/1.1 200 OK\r\n\r\n" data)))))
          (Pair data done) (unwrap (http.read-body 0 (body "")))]
      (check "empty EOF" (bytes.is-empty? data))
      (check "EOF not reusable" (not (http.body-reusable? done)))
      (failure "input too large" (http.read-body 0 (body "x"))))"#,

    competing_consumer_rejected_during_fold => r#"
    (let [body (http.response-head-body (response "GET"
            (input "HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nx")))
          ready (chan-make 0)
          resume (chan-make 0)
          step (fn [_ chunk]
            (let [_ (chan-send ready ()) _ (chan-recv resume)]
              (Ok chunk)))
          result (with-switch (fn [s]
            (let [reader (fiber-fork s (fn [_] (http.fold-body step bytes.empty body)))
                  _ (chan-recv ready)
                  _ (failure "HTTP body already consumed" (http.drain-body 1 body))
                  _ (chan-send resume ())]
              (fiber-await reader))))]
      (check "original reader completes" (match result
        [(Ok (Ok (Ok (Pair data done)))) (and (bytes.eq? data (bytes.from-str "x")) (http.body-reusable? done))]
        [_ false])))"#,

    completion_requires_full_consumption => r#"
    (let [fixed (fn [data] (http.response-head-body (response "GET"
            (input (str.concat "HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n" data)))))
          partial (fixed "abc")
          oversized (fixed "abcd")
          negative (fixed "abcd")
          failed-copy (fixed "abcd")
          large (input (str.concat "HTTP/1.1 200 OK\r\nContent-Length: 9000\r\n\r\n" (str.repeat 9000 "x")))
          rejected (http.response-head-body (response "GET" large))
          sink (mock-sink ())
          done (unwrap (http.copy-body sink (fixed "abcd")))
          eof (response "GET" (input "HTTP/1.1 200 OK\r\nConnection: keep-alive\r\n\r\nhello"))
          (Pair data end) (unwrap (http.read-body 5 (http.response-head-body eof)))]
      (check "copy" (and (http.body-reusable? done) (bytes.eq? (bytes.from-str "abcd") (mock-contents sink))))
      (check "until EOF" (bytes.eq? data (bytes.from-str "hello")))
      (check "force close" (match (http.response-head-persistence eof) [http.Close true] [_ false]))
      (check "no reuse" (not (http.can-reuse? http.KeepAlive end)))
      (failure "unexpected EOF" (http.read-body 4 partial))
      (failure "HTTP body already consumed" (http.drain-body 4 partial))
      (failure "stop" (http.fold-body (fn [_ _] (Err "stop")) () rejected))
      (failure "HTTP body already consumed" (http.read-body 4 rejected))
      (check "callback stops before next chunk" (not (bytes.is-empty? (unwrap (flow-read large 1)))))
      (failure "input too large" (http.read-body 3 oversized))
      (failure "HTTP body already consumed" (http.read-body 4 oversized))
      (failure "input too large" (http.drain-body 3 (fixed "abcd")))
      (failure "negative byte count" (http.read-body -1 negative))
      (failure "HTTP body already consumed" (http.read-body 4 negative))
      (failure "input too large" (http.drain-body 2
        (http.response-head-body (response "GET" (input "HTTP/1.0 200 \r\n\r\nabc")))))
      (unwrap (flow-close sink))
      (failure "flow closed" (http.copy-body sink failed-copy))
      (failure "HTTP body already consumed" (http.read-body 4 failed-copy)))"#,

    valid_authorities_and_largest_length => r#"
    (let [sink (mock-sink ())]
      (unwrap (http.write-request sink "OPTIONS" "[::ffff:192.0.2.1]:65535" "*" [] http.KeepAlive bytes.empty))
      (unwrap (http.write-request sink "GET" "[1:2:3:4:5:6:7:8]" "/" [] http.Close bytes.empty))
      (let [source (mock-source (mock-contents sink))
            first (request source)
            done (unwrap (http.drain-body 0 (http.request-head-body first)))]
        (check "mapped IPv6" (http.can-reuse? (http.request-head-persistence first) done))
        (check "full IPv6" (str= "GET" (http.request-head-method (request source))))))
    (let [head (response "GET" (input "HTTP/1.1 200 OK\r\nContent-Length: 09223372036854775807\r\n\r\n"))]
      (failure "input too large" (http.read-body 42 (http.response-head-body head))))"#,

    rejects_smuggling_and_bad_start_lines => r#"
    (let [bad (fn [reason wire] (failure reason (http.read-request-head 512 8 (input wire))))
          field (fn [reason line] (bad reason (str.concat-all ["GET / HTTP/1.1\r\nHost: h\r\n" line "\r\n\r\n"])))
          invalid (field "invalid HTTP header")
          reply (fn [reason wire] (failure reason (http.read-response-head "GET" 512 8 (input wire))))]
      (bad "missing Host" "GET / HTTP/1.1\r\n\r\n")
      (bad "invalid HTTP host" "GET / HTTP/1.1\r\nHost: a b\r\n\r\n")
      (bad "invalid HTTP host" "GET / HTTP/1.1\r\nHost: [1:2]\r\n\r\n")
      (bad "invalid HTTP host" "GET / HTTP/1.1\r\nHost: [::1::2]\r\n\r\n")
      (bad "invalid HTTP host" "GET / HTTP/1.1\r\nHost: [::ffff:1.2.3.256]\r\n\r\n")
      (bad "invalid HTTP host" "GET / HTTP/1.1\r\nHost: example:65536\r\n\r\n")
      (bad "unsupported CONNECT" "CONNECT host:80 HTTP/1.1\r\n\r\n")
      (bad "invalid HTTP method" "G(ET / HTTP/1.0\r\n\r\n")
      (bad "invalid HTTP target" "GET * HTTP/1.0\r\n\r\n")
      (bad "invalid HTTP target" "GET http://example/ HTTP/1.0\r\n\r\n")
      (bad "invalid HTTP version" "GET / HTTP/2.0\r\n\r\n")
      (bad "unexpected EOF" "GET / HTTP/1.1\r")
      (bad "unexpected EOF" "GET / HTTP/1.1\r\nHost: h\r\n")
      (bad "unexpected EOF" "GET / HTTP/1.1\nHost: h\n\n")
      (field "duplicate Host" "hOsT: h")
      (field "unsupported Expect" "Expect: 100-continue")
      (field "unsupported Transfer-Encoding" "Transfer-Encoding: gzip, chunked")
      (field "unsupported Transfer-Encoding" "Content-Length: 0\r\nTransfer-Encoding: identity")
      (field "duplicate Content-Length" "Content-Length: 0\r\nContent-Length: 0")
      (field "invalid Content-Length" "Content-Length: 9223372036854775808")
      (field "invalid Content-Length" "Content-Length: 0, 0")
      (field "invalid Content-Length" "Content-Length: 1 ")
      (field "invalid Connection" "Connection: keep alive")
      (field "invalid Connection" "Connection: close, , bad token, keep-alive")
      (invalid "X : hi")
      (invalid "X: a\nY: b")
      (invalid "X: a\rY: b")
      (invalid "X: a\r\n folded")
      (invalid "X: \0")
      (invalid "X@: a")
      (reply "unsupported HTTP upgrade" "HTTP/1.1 101 Switching\r\n\r\n")
      (reply "unsupported Transfer-Encoding" "HTTP/1.1 200 \r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n")
      (reply "unexpected EOF" "")
      (failure "unsupported CONNECT" (http.read-response-head "CONNECT" 256 1 (input "")))
      (failure "too many HTTP headers" (http.read-request-head 256 0 (input "GET / HTTP/1.1\r\nHost: x\r\n\r\n")))
      (failure "input too large" (http.read-request-head 16 1 (input "GET / HTTP/1.0\r\n\r\n"))))"#,

    bodyless_writers_emit_exact_framing => r#"
    (let [sink (mock-sink ())]
      (unwrap (http.write-response sink http.Http11 204 [] http.KeepAlive bytes.empty))
      (unwrap (http.write-response sink http.Http11 304 [] http.KeepAlive bytes.empty))
      (unwrap (http.write-response sink http.Http11 205 [] http.KeepAlive bytes.empty))
      (unwrap (http.write-head-response sink http.Http11 200 [] http.KeepAlive None))
      (unwrap (http.write-head-response sink http.Http11 200 [] http.Close (Some 0)))
      (check "exact wire" (bytes.eq? (mock-contents sink) (bytes.from-str (str.concat-all [
        "HTTP/1.1 204 \r\nConnection: keep-alive\r\n\r\n"
        "HTTP/1.1 304 \r\nConnection: keep-alive\r\n\r\n"
        "HTTP/1.1 205 \r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n"
        "HTTP/1.1 200 \r\nConnection: keep-alive\r\n\r\n"
        "HTTP/1.1 200 \r\nContent-Length: 0\r\nConnection: close\r\n\r\n"])))))"#,

    writers_validate_before_first_byte => r#"
    (let [sink (mock-sink ())
          bad (fn [field]
            (failure "invalid outgoing HTTP header" (http.write-request sink "GET" "h" "/" [field] http.Close bytes.empty))
            (failure "invalid outgoing HTTP header" (http.write-response sink http.Http11 200 [field] http.Close bytes.empty))
            (failure "invalid outgoing HTTP header" (http.write-head-response sink http.Http11 200 [field] http.Close None)))]
      (bad (http.header "Host" "h"))
      (bad (http.header "content-LENGTH" "0"))
      (bad (http.header "Transfer-Encoding" "chunked"))
      (bad (http.header "Connection" "close"))
      (bad (http.header "UpGrAdE" "websocket"))
      (bad (http.header "tE" "trailers"))
      (bad (http.header "Bad " "name"))
      (bad (http.Header "X" (bytes.from-str "a\r\nY: b")))
      (failure "invalid HTTP host" (http.write-request sink "GET" "a\n" "/" [] http.Close bytes.empty))
      (failure "invalid HTTP host" (http.write-request sink "GET" "[1:2]" "/" [] http.Close bytes.empty))
      (failure "invalid HTTP target" (http.write-request sink "GET" "h" "*" [] http.Close bytes.empty))
      (failure "unsupported CONNECT" (http.write-request sink "CONNECT" "h" "/" [] http.Close bytes.empty))
      (failure "unexpected HTTP request body" (http.write-request sink "TRACE" "h" "/" [] http.Close (bytes.singleton 1)))
      (failure "invalid HTTP status" (http.write-response sink http.Http11 101 [] http.Close bytes.empty))
      (failure "invalid Content-Length" (http.write-head-response sink http.Http11 200 [] http.Close (Some -1)))
      (failure "unexpected HTTP response body" (http.write-response sink http.Http11 204 [] http.Close (bytes.singleton 1)))
      (failure "unexpected HTTP response body" (http.write-response sink http.Http11 205 [] http.Close (bytes.singleton 1)))
      (failure "unexpected HTTP response body" (http.write-response sink http.Http11 304 [] http.Close (bytes.singleton 1)))
      (check "no partial writes" (bytes.is-empty? (mock-contents sink)))
      (unwrap (http.write-request sink "TRACE" "h" "/" [] http.Close bytes.empty))
      (unwrap (http.write-request sink "trace" "h" "/" [] http.Close (bytes.singleton 1))))"#,
}

// Finite mock sources cannot park. Keep the loopback peer silent while
// the virtual clock advances to the idle deadline.
const IDLE: &str = r#"
  (with-env (fn [env]
    (let [clock (mock-clock 0) grant (env-net env)
          listener (unwrap (net.listen grant "127.0.0.1:0"))
          peer (unwrap (net.connect grant 5000 (unwrap (net.local-addr listener))))
          conn (unwrap (net.accept 5000 listener))]
      (failure "timed out" (http.serve-connection clock (chan-make 0)
        (http.ServerConfig 512 8 1 17 33 10 5) (fn [_] (panic "unexpected head")) conn))
      (check "idle" (int= 17 (clock-now-ms clock)))
      (unwrap (net.close peer))
      (unwrap (net.close-listener listener)))))"#;

#[test]
fn idle_deadline_cancels_parked_read() {
    run("idle", Rc::new(StdHostIo::default()));
}

const WRITES: &str = r#"
  (with-env (fn [env]
    (let [sink (env-stdout env)
          body (bytes.from-str (str.repeat 65536 "x"))]
      (unwrap (http.write-request sink "POST" "h" "/" [(http.header-bytes "X" (bytes.singleton 255))] http.KeepAlive body))
      (unwrap (http.write-response sink http.Http11 200 [] http.Close body))
      (unwrap (http.write-head-response sink http.Http10 200 [] http.Close (Some 4)))
      (unwrap (http.write-response sink http.Http11 200 [] http.Close (bytes.concat body (bytes.singleton 0))))
      (unwrap (http.write-response-stream sink http.Http11 200 [] http.Close
        (http.OutChunked (fn [emit]
          (unwrap (emit body))
          (emit (bytes.concat body (bytes.singleton 0))))))))))"#;

const FAILED: &str = r#"
  (with-env (fn [env]
    (failure "first write" (http.write-request-stream (env-stdout env) "POST" "h" "/" [] http.Close
      (http.OutChunked (fn [emit]
        (failure "first write" (emit (bytes.from-str "fail")))
        (failure "first write" (emit (bytes.from-str "retry")))
        (Ok ())))))))"#;

// Mock sinks expose only concatenated contents. Observe individual flow-write
// calls at the stdout capability instead.
#[derive(Default)]
struct Output(RefCell<Vec<Vec<u8>>>);

impl HostIo for Output {
    fn write_stdout_bytes(&self, bytes: &[u8]) -> Result<(), String> {
        self.0.borrow_mut().push(bytes.to_vec());
        if bytes == b"4\r\nfail\r\n" {
            return Err("first write".into());
        }
        Ok(())
    }
    fn read_file(&self, _: &str) -> Result<String, HostError> {
        unreachable!()
    }
    fn write_file(&self, _: &str, _: &str) -> Result<(), HostError> {
        unreachable!()
    }
    fn read_bytes(&self, _: &str) -> Result<Vec<u8>, HostError> {
        unreachable!()
    }
    fn write_bytes(&self, _: &str, _: &[u8]) -> Result<(), HostError> {
        unreachable!()
    }
    fn is_file(&self, _: &str) -> Result<bool, HostError> {
        unreachable!()
    }
    fn write_stdout(&self, _: &str) -> Result<(), String> {
        unreachable!()
    }
    fn write_stderr(&self, _: &str) -> Result<(), String> {
        unreachable!()
    }
    fn read_line(&self) -> Result<Option<String>, String> {
        unreachable!()
    }
}

#[test]
fn ignored_chunk_failure_latches_and_suppresses_terminator() {
    let output = Rc::new(Output::default());
    run("failed", output.clone());
    let writes = output.0.borrow();
    assert_eq!(writes.len(), 2);
    assert_eq!(writes[1], b"4\r\nfail\r\n");
}

#[test]
fn coalesces_through_64k_and_borrows_larger_payloads() {
    let output = Rc::new(Output::default());
    run("writes", output.clone());
    let writes = output.0.borrow();
    assert_eq!(writes.len(), 12);
    let payload = vec![b'x'; 65536];
    let request = b"POST / HTTP/1.1\r\nHost: h\r\nX: \xff\r\nContent-Length: 65536\r\nConnection: keep-alive\r\n\r\n";
    let reply = b"HTTP/1.1 200 \r\nContent-Length: 65536\r\nConnection: close\r\n\r\n";
    assert!(writes[0].strip_prefix(request) == Some(payload.as_slice()));
    assert!(writes[1].strip_prefix(reply) == Some(payload.as_slice()));
    assert_eq!(
        writes[2],
        b"HTTP/1.0 200 \r\nContent-Length: 4\r\nConnection: close\r\n\r\n"
    );
    assert_eq!(
        writes[3],
        b"HTTP/1.1 200 \r\nContent-Length: 65537\r\nConnection: close\r\n\r\n"
    );
    assert!(writes[4].strip_suffix(&[0]) == Some(payload.as_slice()));
    assert_eq!(
        writes[5],
        b"HTTP/1.1 200 \r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    assert_eq!(
        writes[6],
        [b"10000\r\n".as_slice(), &payload, b"\r\n"].concat()
    );
    assert_eq!(writes[7], b"10001\r\n");
    assert_eq!(writes[8], payload);
    assert_eq!(writes[9], [0]);
    assert_eq!(writes[10], b"\r\n");
    assert_eq!(writes[11], b"0\r\n\r\n");
}
