use super::*;
use std::io::Write;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RtSpan {
    pub file_id: u32,
    pub start: u32,
    pub end: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtTrap {
    pub message: String,
    pub span: RtSpan,
}
#[repr(C)]
#[derive(Default)]
pub struct RtCtx {
    /// Offset zero: generated entry and tail-call countdown.
    pub slice_remaining: u64,
    pub cancelled: bool,
    pub fiber: Option<FiberPort>,
    /// Saturation site for a primitive entered via either adapter.
    pub call_span: u32,
    /// Scratch storage only: the Tail adapter owns the staged references
    /// and loads them all before allowing another application.
    pub tail_args: Vec<RtVal>,
    pub spans: &'static [RtSpan],
    pub pending_trap: Option<RtTrap>,
    pub args: Vec<String>,
    pub stdout: Option<String>,
    pub stderr: Option<String>,
    /// Indexed by file_id, in source table order (path, original source).
    pub sources: Vec<(String, String)>,
}

/// # Safety
/// Exclusive live context at a primitive adapter entry.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_call_span(ctx: *mut RtCtx) -> u32 {
    context(ctx).call_span
}

/// # Safety
/// C main supplies argc readable, nul-terminated argv entries and a static span table.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_start(
    argc: i32,
    argv: *const *const std::ffi::c_char,
    spans: *const RtSpan,
    n: u32,
) -> *mut RtCtx {
    let args = input(argv, argc as usize)
        .iter()
        .skip(1)
        .map(|&p| {
            // SAFETY: argv entries are valid C strings for the duration of main.
            unsafe { std::ffi::CStr::from_ptr(p) }
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    Box::into_raw(Box::new(RtCtx {
        spans: input(spans, n as usize),
        args,
        ..Default::default()
    }))
}

/// # Safety
/// Exclusive context, borrowed global slot (zero until initialized), UTF-8 name.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_load_global(
    ctx: *mut RtCtx,
    v: RtVal,
    name: *const u8,
    len: usize,
    s: u32,
) -> RtVal {
    if v == 0 {
        trap(
            ctx,
            format!(
                "uninitialized global {}",
                String::from_utf8_lossy(input(name, len))
            ),
            s,
        )
    } else {
        dup(v)
    }
}

/// # Safety
/// Consumes the context from start, every global slot and the Int result or sentinel.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_finish(
    ctx: *mut RtCtx,
    globals: *const RtVal,
    n: u32,
    result: RtVal,
) -> i32 {
    input(globals, n as usize).iter().copied().for_each(dec);
    let span = context(ctx).pending_trap.as_ref().map(|t| t.span);
    // SAFETY: main transfers its final result and unique context here.
    let code = unsafe { gneiss_rt_exit_code(ctx, result) };
    // SAFETY: no callback or subsequent access can occur after main returns.
    unsafe { gneiss_rt_free_ctx(ctx) };
    if std::env::var("GNEISS_RT_STATS").as_deref() == Ok("1") {
        if let Some(s) = span {
            eprintln!("trap_span={}:{}..{}", s.file_id, s.start, s.end);
        }
        eprintln!(
            "reuse_hits={} live_allocs={}",
            gneiss_rt_reuse_hits(),
            gneiss_rt_live_allocs()
        );
    }
    code
}
impl RtCtx {
    pub(crate) fn write(&mut self, err: bool, text: &str) -> std::io::Result<()> {
        if let Some(buf) = if err {
            &mut self.stderr
        } else {
            &mut self.stdout
        } {
            buf.push_str(text);
            return Ok(());
        }
        fn send(mut out: impl Write, text: &str) -> std::io::Result<()> {
            out.write_all(text.as_bytes())?;
            out.flush()
        }
        if err {
            send(std::io::stderr().lock(), text)
        } else {
            send(std::io::stdout().lock(), text)
        }
    }
    fn excerpt(&self, s: RtSpan) -> Option<(String, String)> {
        let (path, src) = self.sources.get(s.file_id as usize)?;
        let before = src.get(..s.start as usize)?;
        let line = before.bytes().filter(|&b| b == b'\n').count() + 1;
        let prefix = before.rsplit('\n').next()?;
        let col = prefix.chars().count() + 1;
        let text = src[before.len() - prefix.len()..]
            .split('\n')
            .next()?
            .trim_end_matches('\r');
        let indent: String = prefix
            .chars()
            .map(|c| if c == '\t' { c } else { ' ' })
            .collect();
        let width = src
            .get(before.len()..s.end.max(s.start) as usize)?
            .split(['\n', '\r'])
            .next()?
            .chars()
            .count()
            .max(1);
        let blank = " ".repeat(line.to_string().len());
        let caret = "^".repeat(width);
        Some((
            format!("{path}:{line}:{col}"),
            format!("\n\n  {line} | {text}\n  {blank} | {indent}{caret}"),
        ))
    }
}
pub(crate) fn context<'a>(ctx: *mut RtCtx) -> &'a mut RtCtx {
    // SAFETY: exclusive ABI context, borrowed only between callback calls.
    unsafe { &mut *ctx }
}
pub(crate) fn trap(ctx: *mut RtCtx, message: impl Into<String>, id: u32) -> RtVal {
    let ctx = context(ctx);
    let span = ctx.spans.get(id as usize).copied().unwrap_or_default();
    ctx.pending_trap = Some(RtTrap {
        message: message.into(),
        span,
    });
    TRAP_SENTINEL
}
pub(crate) fn input<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 {
        return &[];
    }
    // SAFETY: ABI caller supplies readable storage for the borrow duration.
    unsafe { std::slice::from_raw_parts(p, n) }
}
/// # Safety
/// `ctx` must be an exclusive live context.
pub unsafe fn gneiss_rt_take_trap(ctx: *mut RtCtx) -> Option<RtTrap> {
    context(ctx).pending_trap.take()
}

// Option<RtTrap> contains a Rust String. Expose an opaque owner to C.
/// # Safety
/// `ctx` must be exclusive; release non-null results with gneiss_rt_free_trap.
#[export_name = "gneiss_rt_take_trap"]
pub unsafe extern "C" fn take_trap_ptr(ctx: *mut RtCtx) -> *mut RtTrap {
    context(ctx)
        .pending_trap
        .take()
        .map_or(ptr::null_mut(), |t| Box::into_raw(Box::new(t)))
}
/// # Safety
/// `p` is null or an unconsumed result of take_trap_ptr.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_free_trap(p: *mut RtTrap) {
    if !p.is_null() {
        // SAFETY: the C caller returns the unique Box issued above.
        unsafe { drop(Box::from_raw(p)) }
    }
}
/// # Safety
/// `spans` is a static table of `n` entries.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_new_ctx(spans: *const RtSpan, n: u32) -> *mut RtCtx {
    Box::into_raw(Box::new(RtCtx {
        spans: input(spans, n as usize),
        args: std::env::args().skip(1).collect(),
        ..Default::default()
    }))
}
/// # Safety
/// `ctx` is the unique result of new_ctx.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_free_ctx(ctx: *mut RtCtx) {
    // SAFETY: consuming the unique Box issued by new_ctx.
    unsafe { drop(Box::from_raw(ctx)) }
}
/// # Safety
/// Exclusive live context; path and text are readable UTF-8 buffers.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_add_source(
    ctx: *mut RtCtx,
    path: *const u8,
    pn: usize,
    text: *const u8,
    tn: usize,
) {
    context(ctx).sources.push((
        String::from_utf8_lossy(input(path, pn)).into_owned(),
        String::from_utf8_lossy(input(text, tn)).into_owned(),
    ))
}
/// # Safety
/// Live context borrowed for this call.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_args(ctx: *mut RtCtx) -> RtVal {
    alloc(Body::Vector(
        context(ctx)
            .args
            .iter()
            .cloned()
            .map(encode_string)
            .collect(),
    ))
}
/// # Safety
/// Consumes an owned Int or trap sentinel, with an exclusive live context.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_exit_code(ctx: *mut RtCtx, v: RtVal) -> i32 {
    if is_trap(v) {
        // SAFETY: exclusive context forwarded per ABI.
        return unsafe { gneiss_rt_print_trap_and_exit(ctx) };
    }
    let code = int(v);
    dec(v);
    u8::try_from(code).unwrap_or(1).into()
}
/// # Safety
/// Exclusive context and readable message buffer of length `n`.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_trap(ctx: *mut RtCtx, p: *const u8, n: usize, s: u32) -> RtVal {
    trap(ctx, String::from_utf8_lossy(input(p, n)), s)
}
/// # Safety
/// `ctx` must be an exclusive live context.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_print_trap_and_exit(ctx: *mut RtCtx) -> i32 {
    let ctx = context(ctx);
    if let Some(RtTrap { message, span }) = ctx.pending_trap.take() {
        let (location, excerpt) = ctx.excerpt(span).unwrap_or_else(|| {
            (
                format!("file {}:{}..{}", span.file_id, span.start, span.end),
                String::new(),
            )
        });
        let rule = "-".repeat(63usize.saturating_sub(location.len()).max(4));
        let _ = ctx.write(
            true,
            &format!("-- RUNTIME TRAP {rule} {location}{excerpt}\n\n{message}\n"),
        );
    }
    1
}
