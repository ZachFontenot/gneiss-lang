#![forbid(unsafe_code)]

use gneiss_host::{Fs, Job, Net, Reply, Stream};
use std::fs;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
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
fn cancel_pending_sockets() {
    let net = listener();
    let (a, _b) = pair(&net);
    let cancel = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let accept = scope.spawn(|| Job::Accept(net, i64::MAX).run(&cancel));
        let read = scope.spawn(|| Job::Read(a.clone(), 1).run(&cancel));
        let write = scope.spawn(|| loop {
            if let Err(e) = Job::Write(a.clone(), vec![0; 65536]).run(&cancel) {
                break e;
            }
        });
        std::thread::sleep(Duration::from_millis(40));
        cancel.store(true, Ordering::Release);
        assert_eq!(accept.join().unwrap().unwrap_err(), "cancelled");
        assert_eq!(read.join().unwrap().unwrap_err(), "cancelled");
        assert_eq!(write.join().unwrap(), "cancelled");
    });
}

const WAIT: Duration = Duration::from_secs(2);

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
    let cancel = Arc::new(AtomicBool::new(false));
    for byte in 0..8 {
        let tx = tx.clone();
        Job::Write(a.clone(), vec![byte; 65536])
            .submit(cancel.clone(), move |result| {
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
            .submit(cancel.clone(), move |result| send.send(result).unwrap())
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
    let cancel = Arc::new(AtomicBool::new(false));
    let (dropped, rx) = mpsc::channel::<()>();
    Job::Read(a.clone(), 1)
        .submit(cancel.clone(), move |_| dropped.send(()).unwrap())
        .unwrap();
    let (tx, replies) = mpsc::channel();
    for i in 0..2 {
        let tx = tx.clone();
        Job::Read(a.clone(), 1)
            .submit(Arc::default(), move |reply| tx.send((i, reply)).unwrap())
            .unwrap();
    }
    Job::Write(a, vec![1])
        .submit(Arc::default(), move |reply| tx.send((2, reply)).unwrap())
        .unwrap();
    assert!(matches!(
        replies.recv_timeout(WAIT),
        Ok((2, Ok(Reply::Unit)))
    ));
    cancel.store(true, Ordering::Release);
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
