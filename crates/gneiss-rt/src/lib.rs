//! Sequential native runtime ABI. Odd values are immediates; nonzero even
//! values point to eight-byte-aligned objects. Zero RC denotes immortality.
pub type RtVal = u64;
pub const TRAP_SENTINEL: RtVal = 0;

#[repr(C)]
pub struct RtHeader {
    pub rc: i32,
    pub size_class: u16,
    pub obj_fields: u8,
    pub tag: u8,
}

const _: () = assert!(std::mem::size_of::<RtHeader>() == 8);
