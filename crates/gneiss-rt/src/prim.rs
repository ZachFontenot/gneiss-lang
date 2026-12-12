use super::*;
use map::{change, tree, Key, Tree};
use std::{
    fs, io,
    ops::Range,
    sync::{Arc, LazyLock},
};

type Eval = Result<RtVal, &'static str>;
const OVERFLOW: &str = "Int overflow";
const BOUNDS: &str = "bytes index out of bounds";
const LARGE: &str = "vector too large";

pub fn encode_string(s: impl Into<String>) -> RtVal {
    alloc(Body::String(s.into()))
}
pub fn encode_bytes(b: impl Into<Arc<[u8]>>) -> RtVal {
    let buf = b.into();
    static EMPTY: LazyLock<Arc<[u8]>> = LazyLock::new(Arc::default);
    let buf = if buf.is_empty() { EMPTY.clone() } else { buf };
    alloc(Body::Bytes(BytesView {
        range: 0..buf.len(),
        buf,
    }))
}
/// # Safety
/// `p` is a readable UTF-8 string of length n.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_alloc_string(p: *const u8, n: usize) -> RtVal {
    encode_string(std::str::from_utf8(input(p, n)).unwrap())
}
/// # Safety
/// `p` is readable for n bytes.
#[no_mangle]
pub unsafe extern "C" fn gneiss_rt_alloc_bytes(p: *const u8, n: usize) -> RtVal {
    encode_bytes(input(p, n))
}
fn text(v: &RtVal) -> &str {
    let Body::String(s) = body(v) else {
        unreachable!()
    };
    s
}
fn vector(xs: Vec<RtVal>) -> RtVal {
    alloc(Body::Vector(xs))
}
pub(super) fn items(v: &RtVal) -> &[RtVal] {
    let Body::Vector(xs) = body(v) else {
        unreachable!()
    };
    xs
}
fn character(v: RtVal) -> char {
    char::from_u32((v >> 4) as u32).unwrap()
}
pub(super) fn option(v: Option<RtVal>) -> RtVal {
    v.map_or(encode_nullary(0), |x| adt(1, vec![x]))
}
pub(super) fn result(v: Result<RtVal, String>) -> RtVal {
    match v {
        Ok(x) => adt(1, vec![x]),
        Err(e) => adt(0, vec![encode_string(e)]),
    }
}
fn bounds(a: RtVal, b: RtVal, len: usize, msg: &'static str) -> Result<Range<usize>, &'static str> {
    let (i, j) = (int(a) as usize, int(b) as usize);
    if i > j || j > len {
        Err(msg)
    } else {
        Ok(i..j)
    }
}
fn slice(a: RtVal, b: RtVal, len: usize) -> Result<Range<usize>, &'static str> {
    bounds(a, b, len, "slice bounds out of range")
}
fn shift(n: RtVal) -> Result<i64, &'static str> {
    let n = int(n);
    if (0..64).contains(&n) {
        Ok(n)
    } else {
        Err("shift count out of range")
    }
}
fn divide(x: i64, y: i64, rem: bool) -> Eval {
    if y == 0 {
        return Err("division by zero");
    }
    if rem {
        x.checked_rem(y)
    } else {
        x.checked_div(y)
    }
    .map(encode_int)
    .ok_or(OVERFLOW)
}
pub(super) struct BytesView {
    buf: Arc<[u8]>,
    range: Range<usize>,
}
fn view(v: &RtVal) -> &BytesView {
    let Body::Bytes(b) = body(v) else {
        unreachable!()
    };
    b
}
pub(super) fn bytes(v: &RtVal) -> &[u8] {
    let b = view(v);
    &b.buf[b.range.clone()]
}
/// # Safety
/// Both arguments are live borrowed Bytes.
pub unsafe fn bytes_ptr_eq(a: RtVal, b: RtVal) -> bool {
    Arc::ptr_eq(&view(&a).buf, &view(&b).buf)
}
fn byte(v: RtVal) -> Result<u8, &'static str> {
    u8::try_from(int(v)).map_err(|_| "byte out of range")
}
fn bytes_slice(a: RtVal, b: RtVal, v: RtVal) -> Eval {
    let BytesView { buf, range } = view(&v);
    let r = bounds(a, b, range.len(), BOUNDS)?;
    let len = r.len();
    if len == 0 || len <= 256 || (buf.len() > 4096 && len.saturating_mul(8) < buf.len()) {
        Ok(encode_bytes(&bytes(&v)[r]))
    } else {
        Ok(alloc(Body::Bytes(BytesView {
            buf: buf.clone(),
            range: range.start + r.start..range.start + r.end,
        })))
    }
}
fn concat_bytes(parts: &[RtVal]) -> Eval {
    let len = parts.iter().try_fold(0usize, |n, x| {
        n.checked_add(bytes(x).len())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or("byte buffer too large")
    })?;
    let mut buf: Arc<[u8]> = std::iter::repeat_n(0, len).collect();
    let mut dst = Arc::get_mut(&mut buf).unwrap();
    for x in parts {
        let src = bytes(x);
        let (head, tail) = dst.split_at_mut(src.len());
        head.copy_from_slice(src);
        dst = tail
    }
    Ok(encode_bytes(buf))
}
fn index(needle: &[u8], offset: RtVal, haystack: &[u8]) -> Eval {
    let start = int(offset) as usize;
    let rest = haystack.get(start..).ok_or(BOUNDS)?;
    let found = if needle.is_empty() {
        Some(0)
    } else if needle.len() > rest.len() {
        None
    } else if needle.len() <= 16 {
        rest.windows(needle.len()).position(|s| s == needle)
    } else {
        find_bytes(rest, needle)
    };
    Ok(option(found.map(|i| encode_int((start + i) as i64))))
}
// KMP bounds repeated-prefix searches to linear time, as in the VM.
fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let mut prefix = vec![0; needle.len()];
    let advance = |mut n: usize, b: u8, table: &[usize]| {
        while n != 0 && needle[n] != b {
            n = table[n - 1]
        }
        n + usize::from(needle[n] == b)
    };
    for i in 1..needle.len() {
        prefix[i] = advance(prefix[i - 1], needle[i], &prefix)
    }
    let mut n = 0;
    for (i, &b) in haystack.iter().enumerate() {
        n = advance(n, b, &prefix);
        if n == needle.len() {
            return Some(i + 1 - n);
        }
    }
    None
}
fn concat_vec(parts: &[RtVal]) -> Eval {
    let len = parts
        .iter()
        .try_fold(0usize, |n, x| n.checked_add(items(x).len()).ok_or(LARGE))?;
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| LARGE)?;
    for x in parts {
        out.extend(items(x).iter().copied().map(dup))
    }
    Ok(vector(out))
}
#[derive(PartialEq, Eq, Clone, Copy)]
enum Callback {
    Map,
    Filter,
    FilterMap,
    Any,
    All,
    Find,
    Fold,
    FromFn,
}
use Callback::*;
fn higher(ctx: *mut RtCtx, s: u32, op: Callback, f: RtVal, initial: RtVal, source: RtVal) -> Eval {
    let len = if op == FromFn {
        usize::try_from(int(source)).map_err(|_| "negative vec-from-fn length")?
    } else {
        items(&source).len()
    };
    let mut out = Vec::new();
    let mut acc = dup(initial);
    for i in 0..len {
        let x = if op == FromFn {
            encode_int(i as i64)
        } else {
            dup(items(&source)[i])
        };
        let y = if op == Fold {
            apply(ctx, dup(f), &[acc, x], s)
        } else {
            apply(ctx, dup(f), &[x], s)
        };
        if is_trap(y) {
            out.into_iter().for_each(dec);
            return Ok(TRAP_SENTINEL);
        }
        match op {
            Map | FromFn => out.push(y),
            Fold => acc = y,
            FilterMap => {
                if is_heap(y) {
                    let Body::Adt(1, fields) = body(&y) else {
                        unreachable!()
                    };
                    out.push(dup(fields[0]));
                    dec(y)
                }
            }
            Filter | Any | All | Find => {
                let yes = y == encode_bool(true);
                match op {
                    Filter if yes => out.push(dup(items(&source)[i])),
                    Find if yes => return Ok(option(Some(dup(items(&source)[i])))),
                    Any if yes => return Ok(y),
                    All if !yes => return Ok(y),
                    _ => (),
                }
            }
        }
    }
    Ok(match op {
        Fold => acc,
        Any | All => encode_bool(op == All),
        Find => option(None),
        _ => vector(out),
    })
}
fn write(ctx: *mut RtCtx, s: u32, v: RtVal, newline: bool, err: bool) -> Eval {
    let mut t = text(&v).to_owned();
    if newline {
        t.push('\n')
    }
    io_value(ctx, s, context(ctx).write(err, &t).map(|_| encode_unit()))
}
fn io_value(ctx: *mut RtCtx, s: u32, r: io::Result<RtVal>) -> Eval {
    Ok(r.unwrap_or_else(|e| trap(ctx, e.to_string(), s)))
}
fn line() -> io::Result<RtVal> {
    let mut line = String::new();
    if io::stdin().read_line(&mut line)? == 0 {
        return Ok(option(None));
    }
    if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
    Ok(option(Some(encode_string(line))))
}
fn file(r: io::Result<RtVal>) -> Eval {
    Ok(result(r.map_err(|e| e.to_string())))
}

// A single inventory generates both linker symbols and the VM parity table.
macro_rules! primitives{
    ($ctx:ident,$s:ident; $($id:ident $name:ident($($arg:ident),*) => $expr:expr;)*)=>{
        pub const SEQUENTIAL:&[(&str,usize)]=&[$((stringify!($id), <[&str]>::len(&[$(stringify!($arg)),*]))),*];
        $(
            /// # Safety
            /// Follow the typed primitive ownership contract in the crate docs.
            #[no_mangle]
            pub unsafe extern "C" fn $name($ctx:*mut RtCtx,$($arg:RtVal,)*$s:u32)->RtVal{
                let eval=||->Eval{$expr};
                eval().unwrap_or_else(|e|trap($ctx,e,$s))
            }
        )*
    }
}
primitives! {ctx,s;
    Add gneiss_rt_add(a,b) => int(a).checked_add(int(b)).map(encode_int).ok_or(OVERFLOW);
    Sub gneiss_rt_sub(a,b) => int(a).checked_sub(int(b)).map(encode_int).ok_or(OVERFLOW);
    Mul gneiss_rt_mul(a,b) => int(a).checked_mul(int(b)).map(encode_int).ok_or(OVERFLOW);
    Div gneiss_rt_div(a,b) => divide(int(a),int(b),false);
    Mod gneiss_rt_mod(a,b) => divide(int(a),int(b),true);
    Neg gneiss_rt_neg(a) => int(a).checked_neg().map(encode_int).ok_or(OVERFLOW);
    IntEq gneiss_rt_int_eq(a,b) => Ok(encode_bool(int(a)==int(b)));
    IntLt gneiss_rt_int_lt(a,b) => Ok(encode_bool(int(a)<int(b)));
    IntLe gneiss_rt_int_le(a,b) => Ok(encode_bool(int(a)<=int(b)));
    IntGt gneiss_rt_int_gt(a,b) => Ok(encode_bool(int(a)>int(b)));
    IntGe gneiss_rt_int_ge(a,b) => Ok(encode_bool(int(a)>=int(b)));
    IntToStr gneiss_rt_int_to_str(a) => Ok(encode_string(int(a).to_string()));
    StrToInt gneiss_rt_str_to_int(a) => Ok(option(text(&a).parse().ok().map(encode_int)));
    Not gneiss_rt_not(a) => Ok(encode_bool(a==encode_bool(false)));
    BoolEq gneiss_rt_bool_eq(a,b) => Ok(encode_bool(a==b));
    CharEq gneiss_rt_char_eq(a,b) => Ok(encode_bool(a==b));
    CharLt gneiss_rt_char_lt(a,b) => Ok(encode_bool(a<b));
    CharToInt gneiss_rt_char_to_int(a) => Ok(encode_int(character(a) as i64));
    IntToChar gneiss_rt_int_to_char(a) => Ok(option(u32::try_from(int(a)).ok().and_then(char::from_u32).map(encode_char)));
    StrEq gneiss_rt_str_eq(a,b) => Ok(encode_bool(text(&a)==text(&b)));
    StrLt gneiss_rt_str_lt(a,b) => Ok(encode_bool(text(&a)<text(&b)));
    StrConcat gneiss_rt_str_concat(a,b) => Ok(encode_string([text(&a),text(&b)].concat()));
    StrByteLen gneiss_rt_str_byte_len(a) => Ok(encode_int(text(&a).len() as i64));
    StrByteAt gneiss_rt_str_byte_at(a,b) => text(&b).as_bytes().get(int(a) as usize).map(|&x|encode_int(x.into())).ok_or("string byte index out of bounds");
    StrSliceBytes gneiss_rt_str_slice_bytes(a,b,c) => text(&c).get(slice(a,b,text(&c).len())?).map(encode_string).ok_or("slice boundary is not a UTF-8 character boundary");
    StrToChars gneiss_rt_str_to_chars(a) => Ok(vector(text(&a).chars().map(encode_char).collect()));
    CharsToStr gneiss_rt_chars_to_str(a) => Ok(encode_string(items(&a).iter().copied().map(character).collect::<String>()));
    VecLen gneiss_rt_vec_len(a) => Ok(encode_int(items(&a).len() as i64));
    VecGet gneiss_rt_vec_get(a,b) => items(&b).get(int(a) as usize).copied().map(dup).ok_or("vector index out of bounds");
    VecGetOpt gneiss_rt_vec_get_opt(a,b) => Ok(option(items(&b).get(int(a) as usize).copied().map(dup)));
    VecPush gneiss_rt_vec_push(a,b) => Ok(vector(items(&b).iter().copied().chain([a]).map(dup).collect()));
    VecConcat gneiss_rt_vec_concat(a,b) => concat_vec(&[a,b]);
    VecConcatAll gneiss_rt_vec_concat_all(a) => concat_vec(items(&a));
    VecSlice gneiss_rt_vec_slice(a,b,c) => Ok(vector(items(&c)[slice(a,b,items(&c).len())?].iter().copied().map(dup).collect()));
    VecMap gneiss_rt_vec_map(a,b) => higher(ctx,s,Map,a,encode_unit(),b);
    VecFilter gneiss_rt_vec_filter(a,b) => higher(ctx,s,Filter,a,encode_unit(),b);
    VecFilterMap gneiss_rt_vec_filter_map(a,b) => higher(ctx,s,FilterMap,a,encode_unit(),b);
    VecAny gneiss_rt_vec_any(a,b) => higher(ctx,s,Any,a,encode_unit(),b);
    VecAll gneiss_rt_vec_all(a,b) => higher(ctx,s,All,a,encode_unit(),b);
    VecFind gneiss_rt_vec_find(a,b) => higher(ctx,s,Find,a,encode_unit(),b);
    VecFold gneiss_rt_vec_fold(a,b,c) => higher(ctx,s,Fold,a,b,c);
    VecFromFn gneiss_rt_vec_from_fn(a,b) => higher(ctx,s,FromFn,b,encode_unit(),a);
    IntMapEmpty gneiss_rt_int_map_empty() => Ok(Tree::empty(TAG_INT_MAP));
    IntMapGet gneiss_rt_int_map_get(a,b) => Ok(option(tree(&b).get(&Key::Int(int(a))).map(dup)));
    IntMapInsert gneiss_rt_int_map_insert(a,b,c) => Ok(change(c,Key::Int(int(a)),Some(b)));
    IntMapRemove gneiss_rt_int_map_remove(a,b) => Ok(change(b,Key::Int(int(a)),None));
    IntMapEntries gneiss_rt_int_map_entries(a) => Ok(tree(&a).entries());
    StrMapEmpty gneiss_rt_str_map_empty() => Ok(Tree::empty(TAG_STR_MAP));
    StrMapGet gneiss_rt_str_map_get(a,b) => Ok(option(tree(&b).get(&Key::Str(text(&a))).map(dup)));
    StrMapInsert gneiss_rt_str_map_insert(a,b,c) => Ok(change(c,Key::Str(text(&a)),Some(b)));
    StrMapRemove gneiss_rt_str_map_remove(a,b) => Ok(change(b,Key::Str(text(&a)),None));
    StrMapEntries gneiss_rt_str_map_entries(a) => Ok(tree(&a).entries());
    Panic gneiss_rt_panic(a) => Ok(trap(ctx,text(&a),s));
    IoReadFile gneiss_rt_io_read_file(a) => file(fs::read_to_string(text(&a)).map(encode_string));
    IoWriteFile gneiss_rt_io_write_file(a,b) => file(fs::write(text(&a),text(&b)).map(|_|encode_unit()));
    IoIsFile gneiss_rt_io_is_file(a) => Ok(encode_bool(std::path::Path::new(text(&a)).is_file()));
    IoPrint gneiss_rt_io_print(a) => write(ctx,s,a,false,false);
    IoPrintln gneiss_rt_io_println(a) => write(ctx,s,a,true,false);
    IoEprintln gneiss_rt_io_eprintln(a) => write(ctx,s,a,true,true);
    IoReadLine gneiss_rt_io_read_line(_unit) => io_value(ctx,s,line());
    BitAnd gneiss_rt_bit_and(a,b) => Ok(encode_int(int(a)&int(b)));
    BitOr gneiss_rt_bit_or(a,b) => Ok(encode_int(int(a)|int(b)));
    BitXor gneiss_rt_bit_xor(a,b) => Ok(encode_int(int(a)^int(b)));
    BitNot gneiss_rt_bit_not(a) => Ok(encode_int(!int(a)));
    BitShl gneiss_rt_bit_shl(a,b) => Ok(encode_int(int(b)<<shift(a)?));
    BitShr gneiss_rt_bit_shr(a,b) => Ok(encode_int(int(b)>>shift(a)?));
    BitUshr gneiss_rt_bit_ushr(a,b) => Ok(encode_int(((int(b) as u64)>>shift(a)?) as i64));
    IntMapLen gneiss_rt_int_map_len(a) => Ok(encode_int(tree(&a).len() as i64));
    StrMapLen gneiss_rt_str_map_len(a) => Ok(encode_int(tree(&a).len() as i64));
    BytesSingleton gneiss_rt_bytes_singleton(a) => Ok(encode_bytes([byte(a)?]));
    BytesFromStr gneiss_rt_bytes_from_str(a) => Ok(encode_bytes(text(&a).as_bytes()));
    BytesToStr gneiss_rt_bytes_to_str(a) => Ok(result(std::str::from_utf8(bytes(&a)).map(encode_string).map_err(|_|"invalid UTF-8".into())));
    BytesLen gneiss_rt_bytes_len(a) => Ok(encode_int(bytes(&a).len() as i64));
    BytesGet gneiss_rt_bytes_get(a,b) => bytes(&b).get(int(a) as usize).map(|&x|encode_int(x.into())).ok_or(BOUNDS);
    BytesSlice gneiss_rt_bytes_slice(a,b,c) => bytes_slice(a,b,c);
    BytesConcat gneiss_rt_bytes_concat(a,b) => concat_bytes(&[a,b]);
    BytesConcatMany gneiss_rt_bytes_concat_many(a) => concat_bytes(items(&a));
    BytesEq gneiss_rt_bytes_eq(a,b) => Ok(encode_bool(bytes(&a)==bytes(&b)));
    BytesIndexOfByte gneiss_rt_bytes_index_of_byte(a,b,c) => index(&[byte(a)?],b,bytes(&c));
    BytesIndexOf gneiss_rt_bytes_index_of(a,b,c) => index(bytes(&a),b,bytes(&c));
    BytesCompact gneiss_rt_bytes_compact(a) => Ok(if view(&a).range.len()==view(&a).buf.len(){dup(a)}else{encode_bytes(bytes(&a))});
    StrIndexOfByte gneiss_rt_str_index_of_byte(a,b,c) => index(&[byte(a)?],b,text(&c).as_bytes());
    IoReadBytes gneiss_rt_io_read_bytes(a) => file(fs::read(text(&a)).map(encode_bytes));
    IoWriteBytes gneiss_rt_io_write_bytes(a,b) => file(fs::write(text(&a),bytes(&b)).map(|_|encode_unit()));
}
