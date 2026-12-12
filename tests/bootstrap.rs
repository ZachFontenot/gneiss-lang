//! S3-P5/P6 fixed-point evidence and S3-N6 rejection of real self-hosted artifacts.
use gneiss::{
    core::{ir::*, sexp},
    span::Span,
};
use std::{
    ffi::OsStr,
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::Instant,
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-bootstrap-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(args: &[&OsStr], label: &str) -> Output {
    let start = Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .env("GNEISS_NO_CACHE", "1")
        .env_remove("GNEISS_CACHE_DIR")
        .env_remove("GNEISS_FRONTEND")
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(args)
        .output()
        .unwrap();
    eprintln!("{label}: {:.3}s", start.elapsed().as_secs_f64());
    output
}
fn success(output: &Output, emits_core: bool) {
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty(), "{:?}", output.stderr);
    assert_eq!(!output.stdout.is_empty(), emits_core);
}

// Static Temp guards would not be dropped at process exit. Cache only bytes;
// the initializer's directory is removed even if a bootstrap assertion panics.
fn artifacts() -> &'static [Vec<u8>; 3] {
    static ARTIFACTS: OnceLock<[Vec<u8>; 3]> = OnceLock::new();
    ARTIFACTS.get_or_init(|| {
        let temp = Temp::new();
        let mut previous = None::<PathBuf>;
        std::array::from_fn(|stage| {
            let mut args: Vec<&OsStr> = Vec::new();
            if let Some(path) = &previous {
                args.extend([OsStr::new("run-core"), path.as_os_str(), OsStr::new("--")]);
            }
            args.extend(
                [
                    "emit-core",
                    "--root",
                    "compiler",
                    "--root",
                    "tools",
                    "--root",
                    "stdlib",
                    "compiler/gneiss/compiler/cli.gneiss",
                ]
                .map(OsStr::new),
            );
            if stage == 0 {
                args.extend([OsStr::new("--frontend"), OsStr::new("seed")]);
            }
            let name = format!("stage{}.core", stage + 1);
            let output = cli(&args, &format!("Stage {stage} -> {name}"));
            success(&output, true);
            let path = temp.write(&name, &output.stdout);
            success(
                &cli(
                    &[OsStr::new("verify-core"), path.as_os_str()],
                    &format!("verify-core {name}"),
                ),
                false,
            );
            previous = Some(path);
            output.stdout
        })
    })
}

fn assert_same_bytes(expected: &[u8], actual: &[u8]) {
    if expected == actual {
        return;
    }
    let expected = std::str::from_utf8(expected).unwrap();
    let actual = std::str::from_utf8(actual).unwrap();
    let mut left = expected.split_inclusive('\n');
    let mut right = actual.split_inclusive('\n');
    for line in 1.. {
        let (a, b) = (left.next(), right.next());
        if a != b {
            panic!("Core differs at line {line}: expected {a:?}, actual {b:?}");
        }
        assert!(a.is_some(), "unequal bytes must have a differing line");
    }
}

#[test]
fn s3_p5_p6_fixed_point_and_stage2_self_check() {
    let [_, stage2, stage3] = artifacts();
    let start = Instant::now();
    assert_same_bytes(stage2, stage3);
    let core = sexp::parse_core(0, std::str::from_utf8(stage2).unwrap()).unwrap();
    assert_same_bytes(stage2, sexp::format_core(&core).as_bytes());
    let temp = Temp::new();
    let path = temp.write("stage2.core", stage2);
    success(
        &cli(
            &[
                OsStr::new("run-core"),
                path.as_os_str(),
                OsStr::new("--"),
                OsStr::new("check"),
                OsStr::new("--root"),
                OsStr::new("compiler"),
                OsStr::new("--root"),
                OsStr::new("tools"),
                OsStr::new("--root"),
                OsStr::new("stdlib"),
                OsStr::new("compiler/gneiss/compiler/cli.gneiss"),
            ],
            "Stage 2 self-check",
        ),
        false,
    );
    eprintln!(
        "S3-P5/P6 after shared bootstrap: {:.3}s",
        start.elapsed().as_secs_f64()
    );
}

fn drop_case_arm(expr: &mut CoreExpr) -> Option<Span> {
    use CoreExpr::*;
    let mut children: Vec<&mut CoreExpr> = Vec::new();
    match expr {
        Case {
            scrutinee,
            arms,
            default,
            span,
            ..
        } => {
            if default.is_none() && arms.len() >= 2 {
                arms.pop();
                return Some(*span);
            }
            children.push(scrutinee);
            children.extend(arms.iter_mut().map(|arm| match arm {
                CoreCaseArm::Ctor { body, .. } | CoreCaseArm::Lit { body, .. } => body,
            }));
            children.extend(default.iter_mut().map(Box::as_mut));
        }
        Lam { body, .. } => children.push(body),
        App { func, arg, .. } => children.extend([func.as_mut(), arg.as_mut()]),
        Let { rhs, body, .. } => children.extend([rhs.as_mut(), body.as_mut()]),
        LetRec { bindings, body, .. } => {
            children.extend(bindings.iter_mut().map(|binding| &mut binding.rhs));
            children.push(body);
        }
        If {
            cond,
            then_br,
            else_br,
            ..
        } => children.extend([cond.as_mut(), then_br.as_mut(), else_br.as_mut()]),
        VecLit { elems, .. } => children.extend(elems),
        Lit { .. } | Local { .. } | Global { .. } | Ctor { .. } | Prim { .. } => {}
    }
    children.into_iter().find_map(drop_case_arm)
}

fn contains_type(ty: &CoreType, target: TypeId) -> bool {
    match ty {
        CoreType::Adt(id, args) => *id == target || args.iter().any(|ty| contains_type(ty, target)),
        CoreType::Fun(a, b) => contains_type(a, target) || contains_type(b, target),
        CoreType::Vec(t)
        | CoreType::Fiber(t)
        | CoreType::Chan(t)
        | CoreType::IntMap(t)
        | CoreType::StrMap(t) => contains_type(t, target),
        CoreType::Var(_) | CoreType::Prim(_) => false,
    }
}

fn rejects(temp: &Temp, name: &str, core: &CoreProgram, reason: &str, span: Span) {
    let path = temp.write(name, sexp::format_core(core).as_bytes());
    for command in ["verify-core", "run-core"] {
        let output = cli(
            &[OsStr::new(command), path.as_os_str()],
            &format!("{command} {name}"),
        );
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains(reason), "{stderr}");
        let location = format!("(file {}:{}..{})", span.file_id, span.start, span.end);
        assert!(stderr.contains(&location), "expected {location}: {stderr}");
    }
}

#[test]
fn s3_n6_tampered_stage2_rejected_before_execution() {
    let [_, stage2, _] = artifacts();
    let start = Instant::now();
    let temp = Temp::new();
    let original = temp.write("stage2.core", stage2);
    let parse = || sexp::parse_core(0, std::str::from_utf8(stage2).unwrap()).unwrap();
    let mut core = parse();
    let span = core
        .defs
        .iter_mut()
        .find_map(|def| drop_case_arm(&mut def.body))
        .expect("real compiler must contain an exhaustive multi-arm Case");
    rejects(
        &temp,
        "tampered_case.core",
        &core,
        "non-exhaustive Core Case",
        span,
    );

    let mut core = parse();
    // A dependency in the definition's scheme guarantees a definition-span
    // diagnostic, independently of which expression first uses that type.
    let (def, index) = core.defs.iter_mut().find_map(|def| {
        def.deps.iter().position(|dep| matches!(dep, DepRef::Type { id } if contains_type(&def.scheme.body, *id)))
            .map(|index| (def, index))
    }).expect("real compiler must have a nominal type in a definition scheme");
    def.deps.remove(index);
    let span = def.span;
    rejects(
        &temp,
        "tampered_dep.core",
        &core,
        "undeclared Core type dependency",
        span,
    );
    assert_same_bytes(stage2, &fs::read(&original).unwrap());
    success(
        &cli(
            &[OsStr::new("verify-core"), original.as_os_str()],
            "verify-core untouched stage2.core",
        ),
        false,
    );
    eprintln!(
        "S3-N6 after shared bootstrap: {:.3}s",
        start.elapsed().as_secs_f64()
    );
}
