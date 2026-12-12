//! Native runtime ABI. Odd values are immediates; nonzero even
//! values point to eight-byte-aligned objects. Zero RC denotes immortality.
//!
//! # ABI safety and ownership
//! All handles must be live and correctly typed. Arrays
//! are readable for the supplied count (null allowed at zero); contexts are
//! exclusive for the duration of a call. Constructors consume their elements,
//! projections borrow except `adt_take_field`, which returns an owner.
//! Reset consumes, reuse consumes a linear reset token.
//! Apply consumes function and arguments; its C trampoline consumes the values
//! in the borrowed argument array, even on trap. Tail entries are opaque
//! to Rust; only generated Tail code can jump to them.
//! Primitives `(ctx, operands..., span_id)` borrow except map insert/remove
//! consume the last (map) operand and concurrent primitives consume all.
//! All non-projection results are owned.
//! Integer low bits 01 carry a signed 62-bit payload; 11 reserves other
//! scalars (a full 63-bit payload would exhaust all odd patterns).
#![deny(unsafe_op_in_unsafe_fn)]

use std::{
    ptr,
    sync::atomic::{
        fence, AtomicI32, AtomicI64, AtomicU64,
        Ordering::{Acquire, Relaxed, Release},
    },
};
mod concurrent;
pub use concurrent::*;
mod context;
mod map;
mod prim;
pub use context::*;
pub use prim::*;

pub type RtVal = u64;
pub const TRAP_SENTINEL: RtVal = 0;

#[repr(C)]
pub struct RtHeader {
    pub rc: AtomicI32,
    pub size_class: u16,
    pub obj_fields: u8,
    pub tag: u8,
}

const _: () = assert!(std::mem::size_of::<RtHeader>() == 8);

pub const TAG_INT64: u8 = 1;
pub const TAG_ADT: u8 = 2;
pub const TAG_ENV: u8 = 3;
pub const TAG_PAP: u8 = 4;
pub const TAG_STRING: u8 = 5;
pub const TAG_BYTES: u8 = 6;
pub const TAG_VEC: u8 = 7;
pub const TAG_INT_MAP: u8 = 8;
pub const TAG_STR_MAP: u8 = 9;
pub const TAG_STATIC_PAP: u8 = 10;
pub const TAG_NATIVE_PAP: u8 = 11;

#[repr(C, align(8))]
pub struct RtInt64 {
    pub hdr: RtHeader,
    pub val: i64,
}

pub const fn is_trap(v: RtVal) -> bool {
    v == 0
}
pub const fn is_heap(v: RtVal) -> bool {
    v != 0 && v & 1 == 0
}
pub const fn encode_bool(b: bool) -> RtVal {
    3 | ((b as u64) << 4)
}
pub const fn encode_char(c: char) -> RtVal {
    7 | ((c as u64) << 4)
}
pub const fn encode_unit() -> RtVal {
    11
}
pub const fn encode_nullary(tag: u16) -> RtVal {
    15 | ((tag as u64) << 4)
}

static LIVE: AtomicI64 = AtomicI64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static STATS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn hit() {
    HITS.fetch_add(1, Relaxed);
}
#[no_mangle]
pub extern "C" fn gneiss_rt_live_allocs() -> i64 {
    LIVE.load(Relaxed)
}
#[no_mangle]
pub extern "C" fn gneiss_rt_reuse_hits() -> u64 {
    HITS.load(Relaxed)
}
#[no_mangle]
pub extern "C" fn gneiss_rt_reset_stats() {
    HITS.store(0, Relaxed)
}

fn header(tag: u8, n: usize) -> RtHeader {
    // Wide collections use their exact buffer length when tracing.
    RtHeader {
        rc: AtomicI32::new(1),
        size_class: u16::try_from(n).unwrap_or(u16::MAX),
        obj_fields: u8::try_from(n).unwrap_or(u8::MAX),
        tag,
    }
}
fn allocate<T>(object: T) -> RtVal {
    LIVE.fetch_add(1, Relaxed);
    Box::into_raw(Box::new(object)).expose_provenance() as u64
}
fn ptr(v: RtVal) -> *mut RtHeader {
    ptr::with_exposed_provenance_mut(v as usize)
}

#[export_name = "gneiss_rt_encode_int"]
pub extern "C" fn encode_int(val: i64) -> RtVal {
    if (-(1 << 61)..1 << 61).contains(&val) {
        (val as u64) << 2 | 1
    } else {
        allocate(RtInt64 {
            hdr: header(TAG_INT64, 0),
            val,
        })
    }
}
fn int(v: RtVal) -> i64 {
    if !is_heap(v) {
        return (v as i64) >> 2;
    }
    // SAFETY: a heap Int is a live boxed RtInt64 by the typed ABI.
    unsafe { (*ptr(v).cast::<RtInt64>()).val }
}
/// # Safety
/// `v` must be a live Int borrowed for this call.
#[export_name = "gneiss_rt_decode_int"]
pub unsafe extern "C" fn decode_int(v: RtVal) -> i64 {
    int(v)
}

pub type Trampoline = unsafe extern "C" fn(*mut RtCtx, *const RtVal, u32) -> RtVal;
/// Relocatable, zero-capture PAP for the emitter's read-only data section.
/// Use `{0, 0, 0, TAG_STATIC_PAP}` for `hdr`, and zero-fill tail padding.
#[repr(C, align(8))]
pub struct RtStaticPap {
    pub hdr: RtHeader,
    pub call: Trampoline,
    pub arity: u16,
}

/// Generated static PAPs extend the C-only layout with a Tail entry.
#[repr(C)]
struct NativePap {
    base: RtStaticPap,
    tail: *const (),
}

struct Pap {
    call: Trampoline,
    tail: *const (),
    arity: u16,
    args: Vec<RtVal>,
}
#[repr(C, align(8))]
struct Object {
    hdr: RtHeader,
    body: Body,
}
enum Body {
    Adt(u16, Vec<RtVal>),
    Env(Vec<RtVal>),
    Pap(Pap),
    String(String),
    Bytes(BytesView),
    Vector(Vec<RtVal>),
    Map(map::Tree),
    Handle(concurrent::Handle),
}
fn alloc(body: Body) -> RtVal {
    let (tag, n) = match &body {
        Body::Adt(_, xs) => (TAG_ADT, xs.len()),
        Body::Env(xs) => (TAG_ENV, xs.len()),
        Body::Pap(p) => (TAG_PAP, p.args.len()),
        Body::String(_) => (TAG_STRING, 0),
        Body::Bytes(_) => (TAG_BYTES, 0),
        Body::Vector(xs) => (TAG_VEC, xs.len()),
        Body::Map(m) => (m.tag(), 0),
        Body::Handle(_) => (12, 0),
    };
    allocate(Object {
        hdr: header(tag, n),
        body,
    })
}
// Internal borrows must not outlive the owner's reference or cross a move.
fn body(v: &RtVal) -> &Body {
    // SAFETY: non-integer object supplied by typed ABI; borrow only the
    // payload so callback RC changes to the disjoint header remain legal.
    unsafe { &(*ptr(*v).cast::<Object>()).body }
}
fn unique(v: RtVal) -> bool {
    // SAFETY: only called on a live heap object.
    unsafe { (*ptr(v)).rc.load(Acquire) == 1 }
}
fn inc(v: RtVal, n: u32) {
    if !is_heap(v) {
        return;
    }
    // SAFETY: a live owner protects the header; immortal storage is read-only.
    unsafe {
        let rc = &(*ptr(v)).rc;
        if rc.load(Relaxed) != 0 {
            assert!(
                rc.fetch_add(n as i32, Relaxed)
                    .checked_add_unsigned(n)
                    .is_some(),
                "RC overflow"
            );
        }
    }
}
fn dup(v: RtVal) -> RtVal {
    inc(v, 1);
    v
}
fn dec(v: RtVal) {
    if !is_heap(v) {
        return;
    }
    let mut work = Vec::new();
    let mut next = Some(v);
    while let Some(v) = next {
        if is_heap(v) {
            // SAFETY: each pending handle owns one reference. A final
            // reference uniquely recovers the original allocation by tag.
            unsafe {
                let p = ptr(v);
                let rc = &(*p).rc;
                if rc.load(Relaxed) != 0 && rc.fetch_sub(1, Release) == 1 {
                    fence(Acquire);
                    LIVE.fetch_sub(1, Relaxed);
                    if (*p).tag == TAG_INT64 {
                        drop(Box::from_raw(p.cast::<RtInt64>()))
                    } else {
                        let Object { body, .. } = *Box::from_raw(p.cast::<Object>());
                        match body {
                            Body::Adt(_, xs)
                            | Body::Env(xs)
                            | Body::Vector(xs)
                            | Body::Pap(Pap { args: xs, .. }) => {
                                work.extend(xs.into_iter().filter(|&v| is_heap(v)))
                            }
                            Body::Map(m) => m.release(&mut work),
                            Body::Bytes(_) | Body::String(_) | Body::Handle(_) => (),
                        }
                    }
                }
            }
        }
        next = work.pop()
    }
}
fn values(p: *const RtVal, n: u32) -> Vec<RtVal> {
    input(p, n as usize).to_vec()
}
fn adt(tag: u16, xs: Vec<RtVal>) -> RtVal {
    if xs.is_empty() {
        encode_nullary(tag)
    } else {
        alloc(Body::Adt(tag, xs))
    }
}
/// Return an owned field, leaving the shell safe to reset or drop on trap.
///
/// # Safety
/// The caller owns a non-nullary ADT with no outstanding loans through
/// this owner. Take each valid index at most once, then only reset or drop.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_adt_take_field(v: RtVal, i: u32) -> RtVal {
    if !unique(v) {
        // SAFETY: the caller keeps the ADT live until the field is retained.
        return dup(unsafe { gneiss_rt_adt_field(v, i) });
    }
    // SAFETY: the only owner has no outstanding loans. Replace the moved
    // edge with an immediate so neither reset nor trap cleanup releases it.
    let Body::Adt(_, xs) = (unsafe { &mut (*ptr(v).cast::<Object>()).body }) else {
        unreachable!()
    };
    std::mem::replace(&mut xs[i as usize], encode_unit())
}

#[test]
fn take_unique_field_preserves_child_uniqueness_across_shell_drop() {
    let _guard = STATS_LOCK.lock().unwrap();
    let child = adt(0, vec![encode_int(i64::MAX)]);
    let parent = adt(0, vec![child]);
    // SAFETY: sole parent owner, taking its only field before a trap drop.
    let moved = unsafe { gneiss_rt_adt_take_field(parent, 0) };
    assert_eq!(moved, child);
    assert!(unique(moved));
    dec(parent);
    assert_eq!(gneiss_rt_live_allocs(), 2);
    dec(moved);
    assert_eq!(gneiss_rt_live_allocs(), 0);
}

#[test]
fn take_shared_or_immortal_field_retains_without_mutating() {
    let _guard = STATS_LOCK.lock().unwrap();
    let child = encode_int(i64::MIN);
    let shared = adt(0, vec![child]);
    let alias = dup(shared);
    let immortal = Object {
        hdr: RtHeader {
            rc: AtomicI32::new(0),
            ..header(TAG_ADT, 1)
        },
        body: Body::Adt(0, vec![encode_int(i64::MAX)]),
    };
    let static_val = ptr::from_ref(&immortal).expose_provenance() as RtVal;
    for (owner, original) in [(shared, alias), (static_val, static_val)] {
        // SAFETY: both layouts have one field; the original remains live
        // independently of the owner consumed by reset.
        unsafe {
            let field = gneiss_rt_adt_take_field(owner, 0);
            assert_eq!(field, gneiss_rt_adt_field(original, 0));
            assert!(!unique(field));
            assert!(reset(owner).is_null());
            dec(field);
            assert!(unique(gneiss_rt_adt_field(original, 0)));
        }
    }
    dec(alias);
    // Release the simulated static's field at the end of its lifetime.
    let Body::Adt(_, fields) = immortal.body else {
        unreachable!()
    };
    dec(fields[0]);
    assert_eq!(gneiss_rt_live_allocs(), 0);
}

fn reset(v: RtVal) -> *mut RtHeader {
    if is_heap(v) && unique(v) {
        // SAFETY: unique ADT, so draining its owned fields is exclusive.
        unsafe {
            let p = ptr(v);
            if (*p).tag == TAG_ADT {
                let Body::Adt(_, xs) = &mut (*p.cast::<Object>()).body else {
                    unreachable!()
                };
                xs.drain(..).for_each(dec);
                (*p).obj_fields = 0;
                hit();
                return p;
            }
        }
    }
    dec(v);
    ptr::null_mut()
}
fn reuse(p: *mut RtHeader, tag: u16, fields: *const RtVal, n: u32) -> RtVal {
    if !p.is_null() {
        // SAFETY: linear reset token owns an empty ADT with retained capacity.
        unsafe {
            if n != 0 && u32::from((*p).size_class) == n {
                let Body::Adt(t, xs) = &mut (*p.cast::<Object>()).body else {
                    unreachable!()
                };
                *t = tag;
                xs.extend_from_slice(std::slice::from_raw_parts(fields, n as usize));
                (*p).obj_fields = n.min(255) as u8;
                return p.expose_provenance() as u64;
            }
        }
        dec(p.expose_provenance() as u64);
    }
    adt(tag, values(fields, n))
}
fn take_pap(f: RtVal) -> Option<Pap> {
    if !is_heap(f) {
        return None;
    }
    // SAFETY: f has a live header. Static PAPs have the fixed repr(C)
    // layout above, while dynamic PAPs have a mutable body only at rc=1.
    unsafe {
        let p = ptr(f);
        match (*p).tag {
            TAG_STATIC_PAP | TAG_NATIVE_PAP => {
                let entry = &*p.cast::<RtStaticPap>();
                Some(Pap {
                    call: entry.call,
                    tail: if (*p).tag == TAG_NATIVE_PAP {
                        (*p.cast::<NativePap>()).tail
                    } else {
                        ptr::null()
                    },
                    arity: entry.arity,
                    args: Vec::new(),
                })
            }
            TAG_PAP if unique(f) => {
                let Body::Pap(pap) = &mut (*p.cast::<Object>()).body else {
                    unreachable!()
                };
                Some(Pap {
                    call: pap.call,
                    tail: pap.tail,
                    arity: pap.arity,
                    args: std::mem::take(&mut pap.args),
                })
            }
            TAG_PAP => {
                let Body::Pap(pap) = body(&f) else {
                    unreachable!()
                };
                Some(Pap {
                    call: pap.call,
                    tail: pap.tail,
                    arity: pap.arity,
                    args: pap.args.iter().copied().map(dup).collect(),
                })
            }
            _ => None,
        }
    }
}

// Borrow the array storage, but consume its elements. Saturated zero-capture
// callbacks can use the caller's argument array without allocating a Vec.
fn apply(ctx: *mut RtCtx, f: RtVal, rest: &[RtVal], span: u32) -> RtVal {
    dispatch(ctx, f, rest, span, None)
}

fn dispatch(
    ctx: *mut RtCtx,
    mut f: RtVal,
    mut rest: &[RtVal],
    span: u32,
    tail: Option<&mut *const ()>,
) -> RtVal {
    loop {
        let Some(mut pap) = take_pap(f) else {
            dec(f);
            rest.iter().copied().for_each(dec);
            return trap(ctx, "calling a non-function", span);
        };
        dec(f);
        let arity = pap.arity as usize;
        let needed = arity - pap.args.len();
        if rest.len() < needed {
            pap.args.extend_from_slice(rest);
            return alloc(Body::Pap(pap));
        }
        let (prefix, remaining) = rest.split_at(needed);
        rest = remaining;
        context(ctx).call_span = span;
        // Earlier saturations must return a function to consume the suffix.
        // Only the final stage can discard the caller's frame.
        if rest.is_empty() && !pap.tail.is_null() {
            if let Some(entry) = tail {
                let scratch = &mut context(ctx).tail_args;
                scratch.clear();
                scratch.extend_from_slice(&pap.args);
                scratch.extend_from_slice(prefix);
                *entry = pap.tail;
                return scratch.as_ptr().expose_provenance() as RtVal;
            }
        }
        let args = if pap.args.is_empty() {
            prefix
        } else {
            pap.args.extend_from_slice(prefix);
            &pap.args
        };
        // SAFETY: exact saturation; trampoline consumes all supplied references.
        f = unsafe { (pap.call)(ctx, args.as_ptr(), arity as u32) };
        if is_trap(f) || rest.is_empty() {
            rest.iter().copied().for_each(dec);
            return f;
        }
    }
}

/// # Safety
/// As for apply, with a separate writable entry slot. A non-null entry
/// requires an immediate Tail jump with `(ctx, returned_argv)`; otherwise
/// the return word is the final owned value or trap sentinel.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_tail_prepare(
    ctx: *mut RtCtx,
    f: RtVal,
    x: *const RtVal,
    n: u32,
    s: u32,
    out: *mut *const (),
) -> RtVal {
    let mut entry = ptr::null();
    let result = dispatch(ctx, f, input(x, n as usize), s, Some(&mut entry));
    // SAFETY: caller supplies a fresh, aligned stack slot.
    unsafe { out.write(entry) };
    result
}

#[test]
fn tail_prepare_transfers_shared_then_unique_captures() {
    let _guard = STATS_LOCK.lock().unwrap();
    unsafe extern "C" fn unexpected(_: *mut RtCtx, _: *const RtVal, _: u32) -> RtVal {
        unreachable!("final saturation must not enter C")
    }
    // An opaque marker stands in for machine code; Rust never invokes it.
    let marker = 0_u8;
    let template = NativePap {
        base: RtStaticPap {
            hdr: RtHeader {
                rc: AtomicI32::new(0),
                ..header(TAG_NATIVE_PAP, 0)
            },
            call: unexpected,
            arity: 2,
        },
        tail: ptr::from_ref(&marker).cast(),
    };
    let mut ctx = RtCtx::default();
    let mut entry = template.tail;
    let capture = encode_int(i64::MAX);
    let f = ptr::from_ref(&template).expose_provenance() as RtVal;
    // SAFETY: template outlives all calls. Transfer the capture into a PAP
    // and consume both owned copies, as the generated adapter would.
    unsafe {
        let partial = gneiss_rt_tail_prepare(&mut ctx, f, &capture, 1, 0, &mut entry);
        assert!(entry.is_null());
        for (site, owner) in [dup(partial), partial].into_iter().enumerate() {
            let arg = encode_int(i64::MIN);
            let argv = gneiss_rt_tail_prepare(&mut ctx, owner, &arg, 1, site as u32, &mut entry);
            assert_eq!(entry, template.tail);
            assert_eq!(ctx.call_span, site as u32);
            assert_eq!(argv, ctx.tail_args.as_ptr() as RtVal);
            assert_eq!(ctx.tail_args, [capture, arg]);
            assert_eq!(int(capture), i64::MAX);
            ctx.tail_args.iter().copied().for_each(dec);
        }
    }
    assert_eq!(gneiss_rt_live_allocs(), 0);
}

macro_rules! abi {
    ($(fn $name:ident($($arg:ident:$ty:ty),*)->$ret:ty $block:block)*)=>{
        $(
            /// # Safety
            /// Follow the crate-level typed handle, pointer and ownership contract.
            #[no_mangle]
            pub unsafe extern "C" fn $name($($arg:$ty),*)->$ret $block
        )*
    }
}
abi! {
    fn gneiss_rt_inc(v:RtVal)->(){inc(v,1)}
    fn gneiss_rt_inc_n(v:RtVal,n:u32)->(){inc(v,n)}
    fn gneiss_rt_dec(v:RtVal)->(){dec(v)}
    fn gneiss_rt_reset(v:RtVal)->*mut RtHeader{reset(v)}
    fn gneiss_rt_reuse_adt(p:*mut RtHeader,tag:u16,x:*const RtVal,n:u32)->RtVal{reuse(p,tag,x,n)}
    fn gneiss_rt_alloc_adt(tag:u16,x:*const RtVal,n:u32)->RtVal{adt(tag,values(x,n))}
    fn gneiss_rt_adt_tag(v:RtVal)->u16{
        if !is_heap(v){return (v>>4) as u16}
        let Body::Adt(t,_)=body(&v) else{unreachable!()};*t
    }
    fn gneiss_rt_adt_field(v:RtVal,i:u32)->RtVal{
        let Body::Adt(_,xs)=body(&v) else{unreachable!()};xs[i as usize]
    }
    fn gneiss_rt_alloc_env(x:*const RtVal,n:u32)->RtVal{alloc(Body::Env(values(x,n)))}
    fn gneiss_rt_env_field(v:RtVal,i:u32)->RtVal{
        let Body::Env(xs)=body(&v) else{unreachable!()};xs[i as usize]
    }
    fn gneiss_rt_alloc_vec(x:*const RtVal,n:u32)->RtVal{alloc(Body::Vector(values(x,n)))}
    fn gneiss_rt_capture(template:RtVal,x:*const RtVal,n:u32)->RtVal{
        let mut pap=take_pap(template).expect("static PAP template");
        pap.args=values(x,n);
        alloc(Body::Pap(pap))
    }
    fn gneiss_rt_alloc_pap(f:*const (),arity:u16,x:*const RtVal,n:u16)->RtVal{
        // SAFETY: ABI requires a C dispatch trampoline, never a Tail entry.
        let call=unsafe{std::mem::transmute::<*const (),Trampoline>(f)};
        alloc(Body::Pap(Pap{call,tail:ptr::null(),arity,args:values(x,n.into())}))
    }
    fn gneiss_rt_apply(ctx:*mut RtCtx,f:RtVal,x:*const RtVal,n:u32,s:u32)->RtVal{
        apply(ctx, f, input(x, n as usize), s)
    }
}
