//! Exercise the actual stack-switching ABI and final-owner races under
//! sanitizers, without linking an uninstrumented generated executable.
#![cfg(not(miri))]
use gneiss_rt::*;

unsafe extern "C" fn child(ctx: *mut RtCtx, args: *const RtVal, _: u32) -> RtVal {
    // SAFETY: the thunk captures one owned map and accepts Unit.
    unsafe {
        let mut map = *args;
        let value = encode_string("worker");
        for i in 0..64 {
            map = gneiss_rt_int_map_insert(ctx, encode_int(i), value, map, 0);
            gneiss_rt_fiber_yield(ctx, encode_unit(), 0);
        }
        gneiss_rt_dec(value);
        map
    }
}
unsafe extern "C" fn body(ctx: *mut RtCtx, args: *const RtVal, _: u32) -> RtVal {
    // SAFETY: body owns the switch. Duplicate each reference transferred
    // into a fork or a capture, then release all handles before scope exit.
    unsafe {
        let scope = *args;
        (*ctx).slice_remaining = 0;
        assert_eq!(gneiss_rt_safepoint(ctx, 0), encode_unit());
        // The root is parked waiting for this switch body.
        assert!(matches!((*ctx).slice_remaining, 1024 | 4096));
        let mut map = gneiss_rt_int_map_empty(ctx, 0);
        let value = encode_string("shared");
        for i in 0..64 {
            map = gneiss_rt_int_map_insert(ctx, encode_int(i), value, map, 0);
        }
        gneiss_rt_dec(value);
        for _ in 0..16 {
            gneiss_rt_inc(scope);
            gneiss_rt_inc(map);
            let thunk = gneiss_rt_alloc_pap(child as *const (), 2, &map, 1);
            gneiss_rt_dec(gneiss_rt_fiber_fork(ctx, scope, thunk, 0));
            assert_eq!((*ctx).slice_remaining, 1024);
        }
        gneiss_rt_dec(scope);
        gneiss_rt_dec(map);
        encode_unit()
    }
}
unsafe extern "C" fn root(ctx: *mut RtCtx) -> RtVal {
    // SAFETY: arity-one trampoline, no captures; switch consumes the PAP.
    unsafe {
        (*ctx).slice_remaining = 0;
        assert_eq!(gneiss_rt_safepoint(ctx, 0), encode_unit());
        assert_eq!((*ctx).slice_remaining, 1 << 20);
        let f = gneiss_rt_alloc_pap(body as *const (), 1, std::ptr::null(), 0);
        let result = gneiss_rt_with_switch(ctx, f, 0);
        assert_eq!((*ctx).slice_remaining, 1024);
        (*ctx).slice_remaining = 0;
        assert_eq!(gneiss_rt_safepoint(ctx, 0), encode_unit());
        assert_eq!((*ctx).slice_remaining, 1 << 20);
        result
    }
}
unsafe extern "C" fn interrupted_root(ctx: *mut RtCtx) -> RtVal {
    // SAFETY: exclusive fiber context and a SIGINT handler installed by run.
    unsafe {
        (*ctx).slice_remaining = 0;
        assert_eq!(gneiss_rt_safepoint(ctx, 0), encode_unit());
        assert_eq!((*ctx).slice_remaining, 1 << 20);
        assert_eq!(libc::raise(libc::SIGINT), 0);
        (*ctx).slice_remaining = 0;
        gneiss_rt_safepoint(ctx, 1)
    }
}
#[test]
fn concurrent_avl_snapshots_and_coroutine_teardown() {
    let mut ctx = RtCtx::default();
    // SAFETY: exclusive context and matching root trampoline. The result
    // remains owned until its tag has been checked.
    unsafe {
        let value = gneiss_rt_run(&mut ctx, root);
        assert_ne!(value, TRAP_SENTINEL, "{:?}", ctx.pending_trap);
        assert_eq!(gneiss_rt_adt_tag(value), 1);
        gneiss_rt_dec(value);
    }
    assert_eq!(gneiss_rt_live_allocs(), 0);

    static SPANS: [RtSpan; 2] = [
        RtSpan {
            file_id: 0,
            start: 1,
            end: 2,
        },
        RtSpan {
            file_id: 0,
            start: 3,
            end: 4,
        },
    ];
    ctx.spans = &SPANS;
    // Keep both runs in one test: the runtime installs a process-wide handler.
    // SAFETY: exclusive context and matching root trampoline.
    assert_eq!(
        unsafe { gneiss_rt_run(&mut ctx, interrupted_root) },
        TRAP_SENTINEL
    );
    let trap = ctx.pending_trap.unwrap();
    assert_eq!(trap.message, "execution interrupted");
    assert_eq!(trap.span, SPANS[1]);
    assert_eq!(gneiss_rt_live_allocs(), 0);
}
