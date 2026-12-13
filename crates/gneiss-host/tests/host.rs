#![forbid(unsafe_code)]

use gneiss_host::{CancelHandle, Fs, Job, Net, Reply, Stream};
use std::fs;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn run(job: Job) -> Result<Reply, String> {
    job.run(&AtomicBool::new(false))
}

#[test]
fn denied_before_validation() {
    assert_eq!(
        run(Job::FsRead(Fs::denied(), "/".into(), -1)).unwrap_err(),
        "filesystem denied"
    );
    assert_eq!(
        run(Job::Connect(Net::denied(), "".into(), 0)).unwrap_err(),
        "network denied"
    );
    assert_eq!(
        run(Job::Accept(Net::denied(), 0)).unwrap_err(),
        "network denied"
    );
    assert_eq!(Net::live().close().unwrap_err(), "expected listener");
    for addr in ["localhost:80", "127.0.0.1:0", "::1:80"] {
        assert_eq!(
            run(Job::Connect(Net::live(), addr.into(), 10)).unwrap_err(),
            "invalid socket address"
        );
    }
}

struct Scratch(String);

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn confined_directory_and_byte_limits() {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let path = format!(
        "host-test-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    );
    fs::create_dir(&path).unwrap();
    let root = Scratch(path);
    fs::create_dir(format!("{}/inner", root.0)).unwrap();
    let Reply::Fs(dir) = run(Job::Subdir(Fs::cwd(), format!("{}/inner", root.0))).unwrap() else {
        panic!()
    };
    for path in ["/tmp", "a/../b", "../outside"] {
        assert_eq!(
            run(Job::Subdir(dir.clone(), path.into())).unwrap_err(),
            "invalid relative path"
        );
    }
    #[cfg(unix)]
    {
        let outside = format!("{}/outside", root.0);
        fs::write(&outside, b"original").unwrap();
        std::os::unix::fs::symlink("..", format!("{}/inner/link", root.0)).unwrap();
        for job in [
            Job::FsWrite(dir.clone(), "link/outside".into(), vec![]),
            Job::FsRead(dir.clone(), "link/outside".into(), 100),
            Job::Subdir(dir.clone(), "link".into()),
        ] {
            assert!(run(job).unwrap_err().contains("outside of the filesystem"));
        }
        assert_eq!(fs::read(outside).unwrap(), b"original");
    }
    let read = |limit| run(Job::FsRead(dir.clone(), "data".into(), limit));
    for data in [vec![1; 16385], vec![0, 255], vec![]] {
        run(Job::FsWrite(dir.clone(), "data".into(), data.clone())).unwrap();
        let size = data.len() as i64;
        for limit in [size, i64::MAX] {
            assert!(matches!(read(limit), Ok(Reply::Bytes(bytes)) if bytes == data));
        }
        assert_eq!(
            read(size - 1).unwrap_err(),
            if size == 0 {
                "negative byte count"
            } else {
                "input too large"
            }
        );
    }
}

fn listener() -> Net {
    let Reply::Net(net) = run(Job::Listen(Net::live(), "127.0.0.1:0".into())).unwrap() else {
        panic!()
    };
    net
}

fn pair(net: &Net) -> (Stream, Stream) {
    let Reply::Stream(client) =
        run(Job::Connect(Net::live(), net.local_addr().unwrap(), 1000)).unwrap()
    else {
        panic!()
    };
    let Reply::Stream(server) = run(Job::Accept(net.clone(), 1000)).unwrap() else {
        panic!()
    };
    (client, server)
}

#[test]
fn listener_modes_and_half_close() {
    let net = listener();
    assert_eq!(
        run(Job::Listen(net.clone(), "".into())).unwrap_err(),
        "network denied"
    );
    assert_eq!(
        run(Job::Accept(net.clone(), 0)).unwrap_err(),
        "invalid timeout"
    );
    assert_eq!(run(Job::Accept(net.clone(), 5)).unwrap_err(), "timed out");
    let (a, b) = pair(&net);
    net.clone().close().unwrap();
    net.close().unwrap();
    assert_eq!(net.local_addr().unwrap_err(), "listener closed");
    assert_eq!(run(Job::Accept(net, 1)).unwrap_err(), "listener closed");
    a.clone().close_write().unwrap();
    a.close_write().unwrap();
    assert_eq!(
        run(Job::Write(a.clone(), vec![9])).unwrap_err(),
        "flow closed"
    );
    assert!(matches!(run(Job::Read(b.clone(), 1)), Ok(Reply::Bytes(bytes)) if bytes.is_empty()));
    b.close_read().unwrap();
    assert_eq!(run(Job::Read(b.clone(), 1)).unwrap_err(), "flow closed");
    run(Job::Write(b, vec![42])).unwrap();
    assert!(matches!(run(Job::Read(a, i64::MAX)), Ok(Reply::Bytes(bytes)) if bytes == [42]));
}

#[test]
fn refused_connect_reports_socket_error() {
    // Darwin can silently drop SYNs to a bound but non-listening socket.
    let net = listener();
    let job = Job::Connect(Net::live(), net.local_addr().unwrap(), 1000);
    net.close().unwrap();
    assert_eq!(
        run(job).unwrap_err(),
        std::io::Error::from(rustix::io::Errno::CONNREFUSED).to_string()
    );
}

#[test]
fn cancel_synchronous_write_in_flight() {
    let (a, b) = pair(&listener());
    let cancel = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (tx, rx) = mpsc::channel();
        let flag = &cancel;
        scope.spawn(move || {
            let _ = tx.send(Job::Write(a, vec![0; 32 << 20]).run(flag));
        });
        // The peer has received data, but cannot buffer the entire write.
        assert!(matches!(run(Job::Read(b.clone(), 1)), Ok(Reply::Bytes(v)) if v == [0]));
        cancel.store(true, Ordering::Release);
        let reply = rx.recv_timeout(WAIT);
        drop(b); // Release the writer even if cancellation regresses.
        assert_eq!(reply.unwrap().unwrap_err(), "cancelled");
    });
}

#[test]
fn cancel_pending_sockets() {
    let net = listener();
    let (a, b) = pair(&net);
    let waits = [
        pending(Job::Accept(net, i64::MAX)),
        pending(Job::Read(a.clone(), 1)),
        pending(Job::Write(a, vec![0; 32 << 20])),
    ];
    // A byte on the peer proves the write has started.
    assert!(matches!(run(Job::Read(b.clone(), 1)), Ok(Reply::Bytes(v)) if v == [0]));
    for (cancel, rx) in waits {
        cancel.cancel();
        assert!(matches!(
            rx.recv_timeout(WAIT),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ));
    }
}

const WAIT: Duration = Duration::from_secs(2);

fn pending(job: Job) -> (CancelHandle, mpsc::Receiver<Result<Reply, String>>) {
    let cancel = CancelHandle::default();
    let (tx, rx) = mpsc::channel();
    job.submit(cancel.clone(), move |reply| {
        let _ = tx.send(reply);
    })
    .unwrap();
    (cancel, rx)
}

#[test]
fn writes_to_closed_peers_report_broken_pipe() {
    let net = listener();
    let (client, server) = pair(&net);
    let (other_client, other_server) = pair(&net);
    drop((client, other_server));
    for socket in [server, other_client] {
        assert!(matches!(
            run(Job::Read(socket.clone(), 1)),
            Ok(Reply::Bytes(bytes)) if bytes.is_empty()
        ));
        // The first write after FIN may succeed and provoke a reset. Keep
        // writing through the reset to exercise the write that raises EPIPE.
        let start = Instant::now();
        let broken_pipe = std::io::Error::from(rustix::io::Errno::PIPE).to_string();
        let reset = std::io::Error::from(rustix::io::Errno::CONNRESET).to_string();
        loop {
            match run(Job::Write(socket.clone(), vec![1])) {
                Err(e) if e == broken_pipe => break,
                Err(e) => assert_eq!(e, reset),
                Ok(reply) => assert!(matches!(reply, Reply::Unit)),
            }
            assert!(start.elapsed() < WAIT, "expected broken pipe after FIN");
        }
    }
}

#[test]
fn submitted_writes_are_fifo_and_release_the_socket() {
    let (a, b) = pair(&listener());
    let (tx, rx) = mpsc::channel();
    for byte in 0..8 {
        let tx = tx.clone();
        Job::Write(a.clone(), vec![byte; 65536])
            .submit(CancelHandle::default(), move |result| {
                tx.send((byte, std::thread::current().id(), result))
                    .unwrap();
            })
            .unwrap();
    }
    drop(a);
    let mut worker = None;
    let mut received = Vec::new();
    loop {
        let (send, read) = mpsc::channel();
        Job::Read(b.clone(), 16384)
            .submit(CancelHandle::default(), move |result| {
                send.send(result).unwrap()
            })
            .unwrap();
        let Reply::Bytes(bytes) = read.recv_timeout(WAIT).unwrap().unwrap() else {
            panic!()
        };
        if bytes.is_empty() {
            break;
        }
        received.extend(bytes);
    }
    assert_eq!(received.len(), 8 * 65536);
    for (i, chunk) in received.chunks(65536).enumerate() {
        let (byte, id, result) = rx.recv_timeout(WAIT).unwrap();
        assert!(matches!(result, Ok(Reply::Unit)));
        assert_ne!(id, std::thread::current().id());
        assert_eq!(*worker.get_or_insert(id), id);
        assert_eq!(byte as usize, i);
        assert!(chunk.iter().all(|&b| b == byte));
    }
}

#[test]
fn blocked_read_allows_writes_and_cancel_advances_fifo() {
    let (a, b) = pair(&listener());
    let cancel = CancelHandle::default();
    let (dropped, rx) = mpsc::channel::<()>();
    Job::Read(a.clone(), 1)
        .submit(cancel.clone(), move |_| dropped.send(()).unwrap())
        .unwrap();
    let (tx, replies) = mpsc::channel();
    for i in 0..2 {
        let tx = tx.clone();
        Job::Read(a.clone(), 1)
            .submit(CancelHandle::default(), move |reply| {
                tx.send((i, reply)).unwrap()
            })
            .unwrap();
    }
    Job::Write(a, vec![1])
        .submit(CancelHandle::default(), move |reply| {
            tx.send((2, reply)).unwrap()
        })
        .unwrap();
    assert!(matches!(
        replies.recv_timeout(WAIT),
        Ok((2, Ok(Reply::Unit)))
    ));
    cancel.cancel();
    assert_eq!(
        rx.recv_timeout(WAIT),
        Err(mpsc::RecvTimeoutError::Disconnected)
    );
    run(Job::Write(b.clone(), vec![42, 43])).unwrap();
    for i in 0..2 {
        let (index, result) = replies.recv_timeout(WAIT).unwrap();
        assert_eq!(index, i);
        assert!(matches!(result, Ok(Reply::Bytes(bytes)) if bytes == [42 + i]));
    }
}

#[test]
fn idle_reads_share_one_reactor_and_cancel_without_peer_data() {
    let net = listener();
    let mut idle = Vec::new();
    let (tx, rx) = mpsc::channel();
    for _ in 0..256 {
        let (a, b) = pair(&net);
        let cancel = CancelHandle::default();
        let tx = tx.clone();
        Job::Read(a, 1)
            .submit(cancel.clone(), move |reply| {
                let _ = tx.send((std::thread::current().id(), reply));
            })
            .unwrap();
        idle.push((cancel, b));
    }
    drop(tx);
    for index in [15, 127, 255] {
        run(Job::Write(idle[index].1.clone(), vec![42])).unwrap();
    }
    let mut reactor = None;
    for _ in 0..3 {
        let (id, reply) = rx.recv_timeout(WAIT).unwrap();
        assert_eq!(*reactor.get_or_insert(id), id);
        assert!(matches!(reply, Ok(Reply::Bytes(v)) if v == [42]));
    }
    // Establish a reactor barrier before each cancellation. Serializing
    // these makes the old 20ms polling delay visible without a sub-ms bound.
    let (a, _peer) = pair(&net);
    let start = Instant::now();
    for _ in 0..32 {
        let (cancel, reply) = pending(Job::Read(a.clone(), 1));
        run(Job::Write(a.clone(), vec![1])).unwrap();
        cancel.cancel();
        assert!(matches!(
            reply.recv_timeout(WAIT),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ));
    }
    assert!(start.elapsed() < Duration::from_millis(250));
    for (cancel, _) in &idle {
        cancel.cancel();
    }
    assert!(matches!(
        rx.recv_timeout(WAIT),
        Err(mpsc::RecvTimeoutError::Disconnected)
    ));
    // No reactor table reference survives cancellation of the last owner.
    for (_, peer) in idle {
        assert!(matches!(run(Job::Read(peer, 1)), Ok(Reply::Bytes(v)) if v.is_empty()));
    }
}

// Run alone: process-wide measurements include the test harness threads.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
#[ignore = "isolated scale probe; requires more than 2048 open descriptors"]
fn idle_connection_thread_counts() {
    fn threads() -> usize {
        #[cfg(target_os = "linux")]
        {
            fs::read_dir("/proc/self/task").unwrap().count()
        }
        #[cfg(target_os = "macos")]
        {
            let ps = std::process::Command::new("ps")
                .args(["-M", "-p", &std::process::id().to_string()])
                .output()
                .unwrap();
            assert!(ps.status.success());
            String::from_utf8(ps.stdout).unwrap().lines().count() - 1
        }
    }
    let net = listener();
    let mut idle = Vec::new();
    let mut baseline = None;
    for count in [16, 256, 1024] {
        while idle.len() < count {
            let (a, b) = pair(&net);
            idle.push((pending(Job::Read(a, 1)), b));
        }
        let (a, b) = pair(&net);
        run(Job::Write(a, vec![42])).unwrap();
        assert!(matches!(run(Job::Read(b, 1)), Ok(Reply::Bytes(v)) if v == [42]));
        let current = threads();
        eprintln!("{count} idle connections: {current} OS threads");
        assert_eq!(*baseline.get_or_insert(current), current);
    }
    for ((cancel, rx), _peer) in idle {
        cancel.cancel();
        assert!(matches!(
            rx.recv_timeout(WAIT),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ));
    }
}

#[test]
fn closed_listener_and_read_half_unpark_waiters() {
    let net = listener();
    let (a, b) = pair(&net);
    let (_, accept) = pending(Job::Accept(net.clone(), i64::MAX));
    let (_, read) = pending(Job::Read(a.clone(), 1));
    // A shorter deadline behind the parked head expires independently.
    assert_eq!(run(Job::Accept(net.clone(), 5)).unwrap_err(), "timed out");
    run(Job::Write(a.clone(), vec![1])).unwrap();
    net.close().unwrap();
    a.close_read().unwrap();
    assert_eq!(
        accept.recv_timeout(WAIT).unwrap().unwrap_err(),
        "listener closed"
    );
    assert_eq!(read.recv_timeout(WAIT).unwrap().unwrap_err(), "flow closed");
    run(Job::Write(a, vec![2])).unwrap();
    for byte in [1, 2] {
        assert!(matches!(run(Job::Read(b.clone(), 1)), Ok(Reply::Bytes(v)) if v == [byte]));
    }
}

#[test]
fn close_write_invalidates_partial_and_queued_writes_only() {
    let (a, b) = pair(&listener());
    let (_, partial) = pending(Job::Write(a.clone(), vec![1; 16 << 20]));
    let (_, queued) = pending(Job::Write(a.clone(), vec![2]));
    assert!(matches!(run(Job::Read(b.clone(), 1)), Ok(Reply::Bytes(v)) if v == [1]));
    a.close_write().unwrap();
    for reply in [partial, queued] {
        assert_eq!(
            reply.recv_timeout(WAIT).unwrap().unwrap_err(),
            "flow closed"
        );
    }
    run(Job::Write(b.clone(), vec![3])).unwrap();
    assert!(matches!(run(Job::Read(a, 1)), Ok(Reply::Bytes(v)) if v == [3]));
}

#[test]
fn stale_cancels_and_readiness_cannot_cross_recycled_sockets() {
    let net = listener();
    let mut previous: Option<CancelHandle> = None;
    for byte in 0..64 {
        let (a, b) = pair(&net);
        let (cancel, rx) = pending(Job::Read(a.clone(), 1));
        if let Some(old) = previous.replace(cancel) {
            old.cancel();
        }
        run(Job::Write(b, vec![byte, 255])).unwrap();
        assert!(matches!(rx.recv_timeout(WAIT), Ok(Ok(Reply::Bytes(v))) if v == [byte]));
        // Drop with unread data and FIN still in flight.
        drop(a);
    }
}

#[test]
fn stalled_large_write_yields_and_resumes_at_exact_offset() {
    let net = listener();
    let (a, b) = pair(&net);
    let (fast, peer) = pair(&net);
    let bytes: Vec<u8> = (0..(16 << 20)).map(|i| (i % 251) as u8).collect();
    let (_, written) = pending(Job::Write(a, bytes.clone()));
    let mut received = Vec::new();
    while received.len() < bytes.len() {
        let Reply::Bytes(chunk) = run(Job::Read(b.clone(), 16384)).unwrap() else {
            panic!()
        };
        assert!(!chunk.is_empty());
        if received.is_empty() {
            let (_, reply) = pending(Job::Read(peer.clone(), 1));
            run(Job::Write(fast.clone(), vec![42])).unwrap();
            assert!(matches!(reply.recv_timeout(WAIT), Ok(Ok(Reply::Bytes(v))) if v == [42]));
            assert!(matches!(written.try_recv(), Err(mpsc::TryRecvError::Empty)));
        }
        received.extend(chunk);
    }
    assert!(matches!(written.recv_timeout(WAIT), Ok(Ok(Reply::Unit))));
    assert!(received == bytes);
    assert!(matches!(run(Job::Read(b, 1)), Ok(Reply::Bytes(v)) if v.is_empty()));
}
