use gneiss_rt::{encode_int as i, encode_string as string, gneiss_rt_dec as dec, *};
use std::ptr;

const SPANS: &[RtSpan] = &[
    RtSpan {
        file_id: 2,
        start: 5,
        end: 9,
    },
    RtSpan {
        file_id: 0,
        start: 3,
        end: 6,
    },
];
fn ctx() -> RtCtx {
    RtCtx {
        spans: SPANS,
        stdout: Some(String::new()),
        stderr: Some(String::new()),
        ..Default::default()
    }
}
fn clean() {
    assert_eq!(gneiss_rt_live_allocs(), 0)
}
fn trapped(c: &mut RtCtx, v: RtVal, s: usize, msg: &str) {
    assert_eq!(v, TRAP_SENTINEL);
    assert_eq!(
        c.pending_trap.take(),
        Some(RtTrap {
            span: SPANS[s],
            message: msg.into()
        })
    )
}
#[test]
fn inventory_matches_every_sequential_vm_id_and_arity() {
    let _guard = STATS_LOCK.lock().unwrap();
    let table = include_str!("../../../src/vm/prims.rs")
        .split_once("primitives! {")
        .unwrap()
        .1
        .split_once("@concurrency")
        .unwrap()
        .0;
    let expected: Vec<_> = table
        .lines()
        .filter_map(|line| {
            let (id, signature) = line.trim().split_once(" => ")?;
            let arity = signature
                .rsplit_once(", ")
                .unwrap()
                .1
                .trim_end_matches("),")
                .parse::<usize>()
                .unwrap();
            Some((id, arity))
        })
        .collect();
    assert_eq!(expected.len(), 84);
    assert_eq!(SEQUENTIAL, expected);
    clean()
}

#[test]
fn encoding_arithmetic_shifts_and_comparisons() {
    let _guard = STATS_LOCK.lock().unwrap();
    let c = &mut ctx();
    // SAFETY: primitives borrow live scalar operands, owned boxes released below.
    unsafe {
        for n in [
            i64::MIN,
            -(1 << 62),
            -(1 << 61) - 1,
            -(1 << 61),
            -1,
            0,
            1,
            (1 << 61) - 1,
            1 << 61,
            1 << 62,
            i64::MAX,
        ] {
            let v = i(n);
            assert_eq!(decode_int(v), n);
            assert_eq!(is_heap(v), !(-(1 << 61)..1 << 61).contains(&n));
            let sum = gneiss_rt_add(c, v, i(0), 0);
            assert_eq!(decode_int(sum), n);
            assert_eq!(gneiss_rt_int_eq(c, v, sum, 0), encode_bool(true));
            dec(sum);
            dec(v)
        }
        for v in [
            encode_bool(false),
            encode_bool(true),
            encode_unit(),
            encode_char('\0'),
            encode_nullary(0),
            encode_nullary(u16::MAX),
        ] {
            assert_eq!(v & 3, 3);
            gneiss_rt_inc_n(v, 10);
            dec(v)
        }
        let min = i(i64::MIN);
        let max = i(i64::MAX);
        let v = gneiss_rt_add(c, max, i(1), 0);
        trapped(c, v, 0, "Int overflow");
        let v = gneiss_rt_sub(c, min, i(1), 1);
        trapped(c, v, 1, "Int overflow");
        let v = gneiss_rt_mul(c, max, i(2), 1);
        trapped(c, v, 1, "Int overflow");
        let v = gneiss_rt_neg(c, min, 1);
        trapped(c, v, 1, "Int overflow");
        for op in [gneiss_rt_div, gneiss_rt_mod] {
            let v = op(c, min, i(-1), 1);
            trapped(c, v, 1, "Int overflow");
            let v = op(c, min, i(0), 0);
            trapped(c, v, 0, "division by zero")
        }
        for op in [gneiss_rt_bit_shl, gneiss_rt_bit_shr, gneiss_rt_bit_ushr] {
            for count in [-1, 64] {
                let v = op(c, i(count), min, 1);
                trapped(c, v, 1, "shift count out of range")
            }
        }
        let high = gneiss_rt_bit_shl(c, i(63), i(1), 0);
        assert_eq!(decode_int(high), i64::MIN);
        assert_eq!(gneiss_rt_bit_shr(c, i(63), high, 0), i(-1));
        assert_eq!(gneiss_rt_bit_ushr(c, i(63), high, 0), i(1));
        assert_eq!(gneiss_rt_bit_and(c, high, max, 0), i(0));
        assert_eq!(gneiss_rt_bit_or(c, high, max, 0), i(-1));
        assert_eq!(gneiss_rt_bit_xor(c, high, min, 0), i(0));
        let inv = gneiss_rt_bit_not(c, min, 0);
        assert_eq!(decode_int(inv), i64::MAX);
        let t = encode_bool(true);
        assert_eq!(gneiss_rt_int_lt(c, min, max, 0), t);
        assert_eq!(gneiss_rt_int_le(c, max, max, 0), t);
        assert_eq!(gneiss_rt_int_gt(c, max, min, 0), t);
        assert_eq!(gneiss_rt_int_ge(c, min, min, 0), t);
        assert_eq!(gneiss_rt_not(c, t, 0), encode_bool(false));
        assert_eq!(gneiss_rt_bool_eq(c, t, t, 0), t);
        for x in [inv, min, max, high] {
            dec(x)
        }
    }
    clean()
}

#[test]
fn reset_reuse_projection_immortal_and_deep_drop() {
    let _guard = STATS_LOCK.lock().unwrap();
    // SAFETY: raw header writes are exclusive; retained fields get a separate
    // reference before reset, each token and owned handle is consumed once.
    unsafe {
        gneiss_rt_reset_stats();
        let x = string("keep");
        let list = gneiss_rt_alloc_adt(3, [x, string("discard")].as_ptr(), 2);
        let p = ptr::with_exposed_provenance_mut::<RtHeader>(list as usize);
        assert_eq!(list & 7, 0);
        assert_eq!((*p).obj_fields, 2);
        (*p).rc.store(0, std::sync::atomic::Ordering::Relaxed);
        gneiss_rt_inc(list);
        dec(list);
        assert!(gneiss_rt_reset(list).is_null());
        assert_eq!((*p).rc.load(std::sync::atomic::Ordering::Relaxed), 0);
        (*p).rc.store(1, std::sync::atomic::Ordering::Relaxed);
        gneiss_rt_inc_n(list, 2);
        assert!(gneiss_rt_reset(list).is_null());
        dec(list);
        assert_eq!(gneiss_rt_reuse_hits(), 0);
        gneiss_rt_inc(x);
        let token = gneiss_rt_reset(list);
        assert_eq!(token, p);
        assert_eq!(gneiss_rt_live_allocs(), 2);
        let y = gneiss_rt_reuse_adt(token, 4, [i(1), x].as_ptr(), 2);
        assert_eq!(list, y);
        assert_eq!(gneiss_rt_adt_tag(y), 4);
        assert_eq!(gneiss_rt_adt_field(y, 1), x);
        assert_eq!(gneiss_rt_reuse_hits(), 1);
        let z = gneiss_rt_reuse_adt(gneiss_rt_reset(y), 1, [string("new")].as_ptr(), 1);
        let env = gneiss_rt_alloc_env([z].as_ptr(), 1);
        assert_eq!(gneiss_rt_env_field(env, 0), z);
        dec(env);
        let mut tail = gneiss_rt_alloc_adt(0, ptr::null(), 0);
        assert_eq!(tail, encode_nullary(0));
        assert!(gneiss_rt_reset(tail).is_null());
        for n in 0..100_000 {
            tail = gneiss_rt_alloc_adt(1, [i(n), tail].as_ptr(), 2)
        }
        assert_eq!(gneiss_rt_live_allocs(), 100_000);
        dec(tail);
        gneiss_rt_inc(0);
        dec(0)
    }
    clean()
}

unsafe extern "C" fn second(_: *mut RtCtx, p: *const RtVal, _: u32) -> RtVal {
    // SAFETY: saturated binary trampoline, consumes first and moves second.
    unsafe {
        dec(*p);
        *p.add(1)
    }
}
unsafe extern "C" fn identity(_: *mut RtCtx, p: *const RtVal, _: u32) -> RtVal {
    // SAFETY: unary call transfers its only argument.
    unsafe { *p }
}
unsafe extern "C" fn fail(c: *mut RtCtx, p: *const RtVal, _: u32) -> RtVal {
    // SAFETY: unary trampoline owns the message for this call.
    unsafe {
        let r = gneiss_rt_panic(c, *p, 1);
        dec(*p);
        r
    }
}
fn pap(call: Trampoline, n: u16) -> RtVal {
    // SAFETY: all fixtures pass a C trampoline of the declared arity.
    unsafe { gneiss_rt_alloc_pap(call as *const (), n, ptr::null(), 0) }
}
#[test]
fn saturation_moves_or_duplicates_and_drops_unused_arguments() {
    let _guard = STATS_LOCK.lock().unwrap();
    static ENTRY: RtStaticPap = RtStaticPap {
        hdr: RtHeader {
            rc: std::sync::atomic::AtomicI32::new(0),
            size_class: 0,
            obj_fields: 0,
            tag: TAG_STATIC_PAP,
        },
        call: second,
        arity: 2,
    };
    let c = &mut ctx();
    // SAFETY: applications consume their arrays; shared PAP explicitly retained.
    unsafe {
        let entry = ptr::from_ref(&ENTRY).expose_provenance() as u64;
        let f = gneiss_rt_apply(c, entry, [string("captured")].as_ptr(), 1, 0);
        assert_eq!(
            gneiss_rt_apply(c, entry, [string("drop"), i(7)].as_ptr(), 2, 0),
            i(7)
        );
        gneiss_rt_inc(f);
        for n in [1, 2] {
            assert_eq!(gneiss_rt_apply(c, f, [i(n)].as_ptr(), 1, 0), i(n))
        }
        let x = string("result");
        let r = gneiss_rt_apply(c, pap(identity, 1), [pap(identity, 1), x].as_ptr(), 2, 0);
        assert_eq!(x, r);
        dec(r);
        let v = gneiss_rt_apply(
            c,
            pap(fail, 1),
            [string("inside"), string("unused")].as_ptr(),
            2,
            0,
        );
        trapped(c, v, 1, "inside");
        let v = gneiss_rt_apply(
            c,
            pap(identity, 1),
            [string("x"), string("unused")].as_ptr(),
            2,
            0,
        );
        trapped(c, v, 0, "calling a non-function")
    }
    clean()
}

#[test]
fn utf8_char_string_and_numeric_round_trips() {
    let _guard = STATS_LOCK.lock().unwrap();
    let c = &mut ctx();
    // SAFETY: projections stay within the lifetime of their owning wrappers.
    unsafe {
        let t = encode_bool(true);
        let ch = encode_char('é');
        assert_eq!(gneiss_rt_char_to_int(c, ch, 0), i(233));
        let some = gneiss_rt_int_to_char(c, i(233), 0);
        assert_eq!(gneiss_rt_adt_tag(some), 1);
        assert_eq!(gneiss_rt_char_eq(c, ch, gneiss_rt_adt_field(some, 0), 0), t);
        assert_eq!(gneiss_rt_char_lt(c, encode_char('a'), ch, 0), t);
        for n in [-1, 0xd800, 0x110000] {
            assert_eq!(gneiss_rt_int_to_char(c, i(n), 0), encode_nullary(0))
        }
        let x = string("a");
        let y = string("é");
        let s = gneiss_rt_str_concat(c, x, y, 0);
        assert_eq!(gneiss_rt_str_byte_len(c, s, 0), i(3));
        assert_eq!(gneiss_rt_str_byte_at(c, i(1), s, 0), i(195));
        let index = gneiss_rt_str_index_of_byte(c, i(169), i(0), s, 0);
        assert_eq!(gneiss_rt_adt_field(index, 0), i(2));
        let part = gneiss_rt_str_slice_bytes(c, i(1), i(3), s, 0);
        assert_eq!(gneiss_rt_str_eq(c, part, y, 0), t);
        assert_eq!(gneiss_rt_str_lt(c, x, y, 0), t);
        let chars = gneiss_rt_str_to_chars(c, s, 0);
        let back = gneiss_rt_chars_to_str(c, chars, 0);
        assert_eq!(gneiss_rt_str_eq(c, back, s, 0), t);
        let r = gneiss_rt_str_slice_bytes(c, i(0), i(2), s, 1);
        trapped(c, r, 1, "slice boundary is not a UTF-8 character boundary");
        let r = gneiss_rt_str_byte_at(c, i(-1), s, 0);
        trapped(c, r, 0, "string byte index out of bounds");
        let r = gneiss_rt_str_slice_bytes(c, i(3), i(2), s, 1);
        trapped(c, r, 1, "slice bounds out of range");
        assert_eq!(gneiss_rt_str_to_int(c, s, 0), encode_nullary(0));
        let n = i(i64::MIN);
        let digits = gneiss_rt_int_to_str(c, n, 0);
        let parsed = gneiss_rt_str_to_int(c, digits, 0);
        assert_eq!(decode_int(gneiss_rt_adt_field(parsed, 0)), i64::MIN);
        for v in [some, x, y, s, index, part, chars, back, n, digits, parsed] {
            dec(v)
        }
    }
    clean()
}

#[test]
fn byte_views_search_bounds_and_results() {
    let _guard = STATS_LOCK.lock().unwrap();
    let c = &mut ctx();
    // SAFETY: all views retain their backing buffers and compact returns owned.
    unsafe {
        for (size, len, share) in [
            (4096, 0, false),
            (4096, 256, false),
            (4096, 257, true),
            (4097, 512, false),
            (8192, 1023, false),
            (8192, 1024, true),
        ] {
            let b = encode_bytes(vec![7; size]);
            let part = gneiss_rt_bytes_slice(c, i(5), i(5 + len), b, 0);
            assert_eq!(bytes_ptr_eq(b, part), share);
            let tight = gneiss_rt_bytes_compact(c, part, 0);
            assert_eq!(part == tight, !share);
            assert!(!bytes_ptr_eq(b, tight));
            assert_eq!(gneiss_rt_bytes_len(c, tight, 0), i(len));
            dec(tight);
            dec(part);
            dec(b)
        }
        let s = string("aaaaaaaaaaaaaaaaaaaaab");
        let needle = gneiss_rt_bytes_from_str(c, s, 0);
        let prefix = encode_bytes(vec![b'a'; 1000]);
        let b = gneiss_rt_bytes_concat(c, prefix, needle, 0);
        let idx = gneiss_rt_bytes_index_of(c, needle, i(7), b, 0);
        assert_eq!(gneiss_rt_adt_field(idx, 0), i(1000));
        let end = gneiss_rt_bytes_index_of_byte(c, i(98), i(1), b, 0);
        assert_eq!(gneiss_rt_adt_field(end, 0), i(1021));
        assert_eq!(gneiss_rt_bytes_get(c, i(1021), b, 0), i(98));
        let bad = gneiss_rt_bytes_singleton(c, i(255), 0);
        let err = gneiss_rt_bytes_to_str(c, bad, 0);
        assert_eq!(gneiss_rt_adt_tag(err), 0);
        let msg = string("invalid UTF-8");
        assert_eq!(
            gneiss_rt_str_eq(c, gneiss_rt_adt_field(err, 0), msg, 0),
            encode_bool(true)
        );
        let v = gneiss_rt_bytes_singleton(c, i(256), 1);
        trapped(c, v, 1, "byte out of range");
        let v = gneiss_rt_bytes_slice(c, i(1), i(0), b, 1);
        trapped(c, v, 1, "bytes index out of bounds");
        let v = gneiss_rt_bytes_get(c, i(1), bad, 1);
        trapped(c, v, 1, "bytes index out of bounds");
        let chunks = gneiss_rt_alloc_vec([prefix, needle].as_ptr(), 2);
        let flat = gneiss_rt_bytes_concat_many(c, chunks, 0);
        assert_eq!(gneiss_rt_bytes_eq(c, flat, b, 0), encode_bool(true));
        for x in [chunks, s, b, idx, end, bad, err, msg, flat] {
            dec(x)
        }
    }
    clean()
}

unsafe extern "C" fn even(_: *mut RtCtx, p: *const RtVal, _: u32) -> RtVal {
    // SAFETY: test inputs are immediate small integers.
    unsafe { encode_bool(decode_int(*p) % 2 == 0) }
}
unsafe extern "C" fn some_even(c: *mut RtCtx, p: *const RtVal, n: u32) -> RtVal {
    // SAFETY: unary immediate fixture, retained even values become Some.
    unsafe {
        if even(c, p, n) == encode_bool(true) {
            gneiss_rt_alloc_adt(1, p, 1)
        } else {
            encode_nullary(0)
        }
    }
}
unsafe extern "C" fn sum(c: *mut RtCtx, p: *const RtVal, _: u32) -> RtVal {
    // SAFETY: two owned integer arguments borrowed during addition.
    unsafe {
        let v = gneiss_rt_add(c, *p, *p.add(1), 1);
        dec(*p);
        dec(*p.add(1));
        v
    }
}
unsafe extern "C" fn stop_at_two(c: *mut RtCtx, p: *const RtVal, n: u32) -> RtVal {
    // SAFETY: last arg is a small Int; optional first arg is owned accumulator.
    unsafe {
        let x = *p.add(n as usize - 1);
        if n == 2 {
            dec(*p)
        }
        if x == i(2) {
            gneiss_rt_trap(c, b"stop".as_ptr(), 4, 1)
        } else {
            string("partial")
        }
    }
}
#[test]
fn callbacks_sequences_and_trap_cleanup() {
    let _guard = STATS_LOCK.lock().unwrap();
    let c = &mut ctx();
    // SAFETY: each callback receives its declared arity; borrowed vectors
    // and functions remain owned until the final release loop.
    unsafe {
        let id = pap(identity, 1);
        let xs = gneiss_rt_vec_from_fn(c, i(5), id, 0);
        let ys = gneiss_rt_vec_map(c, id, xs, 0);
        let pred = pap(even, 1);
        let opt = pap(some_even, 1);
        let plus = pap(sum, 2);
        let a = gneiss_rt_vec_filter(c, pred, ys, 0);
        let b = gneiss_rt_vec_filter_map(c, opt, xs, 0);
        for v in [a, b] {
            assert_eq!(gneiss_rt_vec_len(c, v, 0), i(3));
            assert_eq!(gneiss_rt_vec_get(c, i(1), v, 0), i(2));
            assert_eq!(gneiss_rt_vec_fold(c, plus, i(1), v, 0), i(7))
        }
        assert_eq!(gneiss_rt_vec_any(c, pred, xs, 0), encode_bool(true));
        assert_eq!(gneiss_rt_vec_all(c, pred, xs, 0), encode_bool(false));
        let found = gneiss_rt_vec_find(c, pred, xs, 0);
        assert_eq!(gneiss_rt_adt_field(found, 0), i(0));
        let pushed = gneiss_rt_vec_push(c, i(8), b, 0);
        let both = gneiss_rt_vec_concat(c, a, pushed, 0);
        let chunks = gneiss_rt_alloc_vec([a, pushed].as_ptr(), 2);
        let flat = gneiss_rt_vec_concat_all(c, chunks, 0);
        for v in [flat, both] {
            assert_eq!(gneiss_rt_vec_len(c, v, 0), i(7));
            assert_eq!(gneiss_rt_vec_get(c, i(6), v, 0), i(8))
        }
        let empty = gneiss_rt_vec_slice(c, i(2), i(2), xs, 0);
        assert_eq!(gneiss_rt_vec_all(c, pred, empty, 0), encode_bool(true));
        assert_eq!(gneiss_rt_vec_any(c, pred, empty, 0), encode_bool(false));
        assert_eq!(gneiss_rt_vec_get_opt(c, i(-1), xs, 0), encode_nullary(0));
        let v = gneiss_rt_vec_from_fn(c, i(-1), id, 0);
        trapped(c, v, 0, "negative vec-from-fn length");
        let v = gneiss_rt_vec_get(c, i(5), xs, 0);
        trapped(c, v, 0, "vector index out of bounds");
        let stop = pap(stop_at_two, 1);
        let stop_fold = pap(stop_at_two, 2);
        let init = string("init");
        let before = gneiss_rt_live_allocs();
        let r = gneiss_rt_vec_map(c, stop, xs, 0);
        trapped(c, r, 1, "stop");
        assert_eq!(gneiss_rt_live_allocs(), before);
        let r = gneiss_rt_vec_fold(c, stop_fold, init, xs, 0);
        trapped(c, r, 1, "stop");
        assert_eq!(gneiss_rt_live_allocs(), before);
        for v in [
            id, xs, ys, pred, opt, plus, b, found, both, chunks, flat, empty, stop, stop_fold, init,
        ] {
            dec(v)
        }
    }
    clean()
}

#[test]
fn branching_avl_snapshots_sorted_entries_and_unique_edits() {
    let _guard = STATS_LOCK.lock().unwrap();
    let c = &mut ctx();
    // SAFETY: map updates consume only the root; snapshot references retained
    // before branching. Pair projections are borrowed from live entries.
    unsafe {
        gneiss_rt_reset_stats();
        let mut m = gneiss_rt_int_map_empty(c, 0);
        for n in 0..512 {
            let v = string(n.to_string());
            m = gneiss_rt_int_map_insert(c, i((n * 73) % 512), v, m, 0);
            dec(v)
        }
        assert!(gneiss_rt_reuse_hits() > 0);
        let snapshot = m;
        gneiss_rt_inc(m);
        for n in (0..512).step_by(2) {
            m = gneiss_rt_int_map_remove(c, i(n), m, 0)
        }
        assert_eq!(gneiss_rt_int_map_len(c, m, 0), i(256));
        assert_eq!(gneiss_rt_int_map_len(c, snapshot, 0), i(512));
        assert_eq!(gneiss_rt_int_map_get(c, i(0), m, 0), encode_nullary(0));
        let old = gneiss_rt_int_map_get(c, i(0), snapshot, 0);
        assert_eq!(gneiss_rt_adt_tag(old), 1);
        let entries = gneiss_rt_int_map_entries(c, m, 0);
        dec(m);
        dec(snapshot);
        for n in 0..256 {
            let pair = gneiss_rt_vec_get(c, i(n), entries, 0);
            assert_eq!(gneiss_rt_adt_tag(pair), 0);
            assert_eq!(gneiss_rt_adt_field(pair, 0), i(2 * n + 1));
            dec(pair)
        }
        dec(entries);
        dec(old);
        gneiss_rt_reset_stats();
        let a = string("a");
        let b = string("β");
        let mut m = gneiss_rt_str_map_empty(c, 0);
        m = gneiss_rt_str_map_insert(c, b, b, m, 0);
        m = gneiss_rt_str_map_insert(c, a, b, m, 0);
        assert!(gneiss_rt_reuse_hits() > 0);
        let old = m;
        gneiss_rt_inc(m);
        m = gneiss_rt_str_map_insert(c, a, a, m, 0);
        m = gneiss_rt_str_map_remove(c, b, m, 0);
        assert_eq!(gneiss_rt_str_map_len(c, m, 0), i(1));
        let prev = gneiss_rt_str_map_get(c, a, old, 0);
        let now = gneiss_rt_str_map_get(c, a, m, 0);
        assert_eq!(gneiss_rt_adt_field(prev, 0), b);
        assert_eq!(gneiss_rt_adt_field(now, 0), a);
        let entries = gneiss_rt_str_map_entries(c, old, 0);
        let pair = gneiss_rt_vec_get(c, i(0), entries, 0);
        assert_eq!(
            gneiss_rt_str_eq(c, gneiss_rt_adt_field(pair, 0), a, 0),
            encode_bool(true)
        );
        for v in [a, b, m, old, prev, now, entries, pair] {
            dec(v)
        }
    }
    clean()
}

#[test]
fn captured_stdio_args_exit_and_trap_rendering() {
    let _guard = STATS_LOCK.lock().unwrap();
    let c = &mut ctx();
    c.args.push("one".into());
    c.sources.push(("input.gneiss".into(), "é abc".into()));
    // SAFETY: exclusive test context; all strings borrowed for each call.
    unsafe {
        let args = gneiss_rt_args(c);
        let one = gneiss_rt_vec_get(c, i(0), args, 0);
        gneiss_rt_io_print(c, one, 0);
        gneiss_rt_io_println(c, one, 0);
        gneiss_rt_io_eprintln(c, one, 0);
        assert_eq!(c.stdout.as_deref(), Some("oneone\n"));
        assert_eq!(c.stderr.as_deref(), Some("one\n"));
        let v = gneiss_rt_panic(c, one, 1);
        assert_eq!(v, 0);
        assert_eq!(
            gneiss_rt_take_trap(c),
            Some(RtTrap {
                message: "one".into(),
                span: SPANS[1]
            })
        );
        let v = gneiss_rt_panic(c, one, 1);
        assert_eq!(gneiss_rt_exit_code(c, v), 1);
        assert_eq!(
            c.stderr.as_deref(),
            Some(
                format!(
                    "one\n-- RUNTIME TRAP {} input.gneiss:1:3\n\n  1 | é abc\n    |   ^^^\n\none\n",
                    "-".repeat(47)
                )
                .as_str()
            )
        );
        for (n, code) in [(0, 0), (1, 1), (255, 255), (256, 1), (-1, 1), (i64::MAX, 1)] {
            assert_eq!(gneiss_rt_exit_code(c, i(n)), code)
        }
        dec(args);
        dec(one)
    }
    clean()
}

#[cfg(not(miri))]
#[test]
fn legacy_files() {
    let _guard = STATS_LOCK.lock().unwrap();
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };
    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "gneiss-rt-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&path).unwrap();
    let dir = Temp(path);
    let c = &mut ctx();
    // SAFETY: borrowed path/data outlive each operation; results own fields.
    unsafe {
        let path = string(dir.0.join("file").to_str().unwrap());
        let missing = gneiss_rt_io_read_file(c, path, 0);
        assert_eq!(gneiss_rt_adt_tag(missing), 0);
        let s = string("content");
        let w = gneiss_rt_io_write_file(c, path, s, 0);
        assert_eq!(gneiss_rt_adt_tag(w), 1);
        assert_eq!(gneiss_rt_adt_field(w, 0), encode_unit());
        assert_eq!(gneiss_rt_io_is_file(c, path, 0), encode_bool(true));
        let r = gneiss_rt_io_read_file(c, path, 0);
        assert_eq!(
            gneiss_rt_str_eq(c, gneiss_rt_adt_field(r, 0), s, 0),
            encode_bool(true)
        );
        let bytes = encode_bytes([0, 255, 7]);
        let wb = gneiss_rt_io_write_bytes(c, path, bytes, 0);
        assert_eq!(gneiss_rt_adt_tag(wb), 1);
        let rb = gneiss_rt_io_read_bytes(c, path, 0);
        assert_eq!(gneiss_rt_adt_tag(rb), 1);
        assert_eq!(
            gneiss_rt_bytes_eq(c, gneiss_rt_adt_field(rb, 0), bytes, 0),
            encode_bool(true)
        );
        for v in [path, missing, s, w, r, bytes, wb, rb] {
            dec(v)
        }
    }
    clean()
}

#[cfg(not(miri))]
#[test]
fn read_line_strips_crlf_and_reports_eof() {
    let _guard = STATS_LOCK.lock().unwrap();
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    if std::env::var_os("GNEISS_RT_TEST_STDIN").is_some() {
        let c = &mut ctx();
        // SAFETY: the child has controlled stdin and a live exclusive context.
        unsafe {
            let line = gneiss_rt_io_read_line(c, encode_unit(), 0);
            assert_eq!(gneiss_rt_adt_tag(line), 1);
            let abc = string("abc");
            assert_eq!(
                gneiss_rt_str_eq(c, abc, gneiss_rt_adt_field(line, 0), 0),
                encode_bool(true)
            );
            assert_eq!(
                gneiss_rt_io_read_line(c, encode_unit(), 0),
                encode_nullary(0)
            );
            dec(abc);
            dec(line)
        }
    } else {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "read_line_strips_crlf_and_reports_eof"])
            .env("GNEISS_RT_TEST_STDIN", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"abc\r\n").unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        )
    }
    clean()
}

static STATS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
