#[path = "support/temp.rs"]
mod temp;

use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::path::Path;
use temp::Temp;

fn run(body: &str) {
    let dir = Temp::new();
    let source = format!(
        r#"(module test)
(import gneiss.http as http)
(import gneiss.str as str)
(decl unwrap : Result String a -> a)
(define (unwrap result) (match result [(Ok x) x] [(Err message) (panic message)]))
(decl check : String -> Bool -> Unit)
(define (check name passed) (if passed () (panic name)))
(decl failure : String -> Result String a -> Unit)
(define (failure expected result)
  (match result [(Ok _) (panic expected)] [(Err message) (check message (str= expected message))]))
(decl read : String -> Result String http.Response)
(define (read text) (http.read-response 1024 (mock-source (bytes-from-str text))))
(decl main : [String] -> Int)
(define (main args)
  {body}
  0)"#
    );
    let entry = dir.write("test.gneiss", &source);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("stdlib");
    let program = resolve::load_with_roots(&entry, &[root]).unwrap();
    let core = infer::infer(&program).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("test.main".into()), &[]).unwrap(), 0);
}

#[test]
fn get_validates_before_writing_and_borrows_sink() {
    run(r##"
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
      (check "no partial request" (int= 0 (bytes-len (mock-contents sink))))
      (unwrap (http.write-get sink "example.org:80" "/a%20b?q=x&n=1"))
      (check "request" (bytes-eq (mock-contents sink)
        (bytes-from-str "GET /a%20b?q=x&n=1 HTTP/1.0\r\nHost: example.org:80\r\nConnection: close\r\n\r\n")))
      (unwrap (http.write-get sink "[::1]:80" "/"))
      (unwrap (flow-close sink))
      (failure "flow closed" (http.write-get sink "localhost" "/")))"##);
}

#[test]
fn binary_body_across_chunks_and_total_wire_limit() {
    run(r#"
    (let [body (bytes-concat-many [(bytes-singleton 255) (bytes-singleton 0)
                  (bytes-from-str "\r\n\r\n") (bytes-from-str (str.repeat 9000 "x"))])
          head (bytes-from-str "HTTP/1.1 404 Missing\r\nX-Foo: a:b\r\ncOnTeNt-LeNgTh:\t09006 \t\r\n\r\n")
          wire (bytes-concat head body)
          size (bytes-len wire)
          source (mock-source wire)
          response (unwrap (http.read-response size source))]
      (check "status" (int= 404 (http.response-status response)))
      (check "binary" (bytes-eq body (http.response-body response)))
      (check "borrowed at EOF" (int= 0 (bytes-len (unwrap (flow-read source 1)))))
      (failure "input too large" (http.read-response (- size 1) (mock-source wire)))
      (failure "negative byte count" (http.read-response -1 source))
      (unwrap (flow-close-source source))
      (failure "flow closed" (http.read-response size source)))
    (check "close delimited" (bytes-eq (bytes-from-str "abc")
      (http.response-body (unwrap (read "HTTP/1.0 599 \r\n\r\nabc")))))
    (check "no content" (int= 204 (http.response-status (unwrap (read "HTTP/1.1 204 OK\r\n\r\n")))))"#);
}

#[test]
fn rejects_invalid_status_and_header_framing() {
    run(r#"
    (let [bad (fn [line] (failure "invalid HTTP status line" (read (str-concat line "\r\n\r\n"))))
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
      (header "A: x\rB: y"))"#);
}

#[test]
fn rejects_ambiguous_or_inconsistent_body_lengths() {
    run(r#"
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
    (failure "unexpected HTTP response body" (read "HTTP/1.0 304 Cached\r\nContent-Length: 1\r\n\r\nx"))"#);
}
