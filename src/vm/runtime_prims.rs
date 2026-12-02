//! Primitive execution. Higher-order vector operations use VM continuation frames.
use super::{
    heap::{Object, Value},
    pmap::PersistentMap,
    prims::{PrimId, OPTION, PAIR, RESULT},
    vm::{RuntimeResult, Vm},
};
use crate::core::ir::CtorId;
use std::io::{self, Write};
impl Vm {
    pub(crate) fn int_value(&self, v: &Value) -> RuntimeResult<i64> {
        if let Value::Int(n) = v {
            Ok(*n)
        } else {
            Err(self.trap("expected Int"))
        }
    }
    fn bool_value(&self, v: &Value) -> RuntimeResult<bool> {
        if let Value::Bool(n) = v {
            Ok(*n)
        } else {
            Err(self.trap("expected Bool"))
        }
    }
    fn char_value(&self, v: &Value) -> RuntimeResult<char> {
        if let Value::Char(n) = v {
            Ok(*n)
        } else {
            Err(self.trap("expected Char"))
        }
    }
    fn vec_ref(&self, v: &Value) -> RuntimeResult<&Vec<Value>> {
        if let Value::Heap(id) = v {
            if let Object::Vector(xs) = self.heap.get(*id) {
                return Ok(xs);
            }
        }
        Err(self.trap("expected Vec"))
    }
    pub(crate) fn vec_value(&self, v: &Value) -> RuntimeResult<Vec<Value>> {
        Ok(self.vec_ref(v)?.clone())
    }
    pub fn string_value(&self, v: &Value) -> RuntimeResult<String> {
        Ok(self.str_ref(v)?.to_owned())
    }
    fn str_ref(&self, v: &Value) -> RuntimeResult<&str> {
        if let Value::Heap(id) = v {
            if let Object::String(s) = self.heap.get(*id) {
                return Ok(s);
            }
        }
        Err(self.trap("expected String"))
    }
    fn int_map_ref(&self, v: &Value) -> RuntimeResult<&PersistentMap<i64, Value>> {
        if let Value::Heap(id) = v {
            if let Object::IntMap(m) = self.heap.get(*id) {
                return Ok(m);
            }
        }
        Err(self.trap("expected IntMap"))
    }
    fn str_map_ref(&self, v: &Value) -> RuntimeResult<&PersistentMap<String, Value>> {
        if let Value::Heap(id) = v {
            if let Object::StrMap(m) = self.heap.get(*id) {
                return Ok(m);
            }
        }
        Err(self.trap("expected StrMap"))
    }
    fn option(&mut self, v: Option<Value>) -> Value {
        self.heap.alloc(Object::Adt(
            CtorId {
                ty: OPTION,
                tag: if v.is_some() { 1 } else { 0 },
            },
            v.into_iter().collect(),
        ))
    }
    fn result(&mut self, v: std::result::Result<Value, String>) -> Value {
        let (tag, v) = match v {
            Ok(v) => (1, v),
            Err(s) => (0, self.string(s)),
        };
        self.heap
            .alloc(Object::Adt(CtorId { ty: RESULT, tag }, vec![v]))
    }
    fn bounds(&self, a: i64, b: i64, len: usize) -> RuntimeResult<(usize, usize)> {
        if a < 0 || b < a || b as u128 > len as u128 {
            Err(self.trap("slice bounds out of range"))
        } else {
            Ok((a as usize, b as usize))
        }
    }
    pub(crate) fn primitive(&mut self, op: PrimId, a: &[Value]) -> RuntimeResult<Value> {
        use PrimId::*;
        use Value as V;
        Ok(match op {
            Add | Sub | Mul | Div | Mod => {
                let x = self.int_value(&a[0])?;
                let y = self.int_value(&a[1])?;
                let n = match op {
                    Add => x.checked_add(y),
                    Sub => x.checked_sub(y),
                    Mul => x.checked_mul(y),
                    Div => x.checked_div(y),
                    _ => x.checked_rem(y),
                };
                V::Int(n.ok_or_else(|| {
                    self.trap(if y == 0 && matches!(op, Div | Mod) {
                        "division by zero"
                    } else {
                        "Int overflow"
                    })
                })?)
            }
            BitAnd => V::Int(self.int_value(&a[0])? & self.int_value(&a[1])?),
            BitOr => V::Int(self.int_value(&a[0])? | self.int_value(&a[1])?),
            BitXor => V::Int(self.int_value(&a[0])? ^ self.int_value(&a[1])?),
            BitNot => V::Int(!self.int_value(&a[0])?),
            BitShl | BitShr | BitUshr => {
                let count = self.int_value(&a[0])?;
                let value = self.int_value(&a[1])?;
                if !(0..64).contains(&count) {
                    return Err(self.trap("shift count out of range"));
                }
                V::Int(match op {
                    BitShl => value << count,
                    BitShr => value >> count,
                    BitUshr => ((value as u64) >> count) as i64,
                    _ => unreachable!(),
                })
            }
            IntMapLen => V::Int(self.int_map_ref(&a[0])?.len() as i64),
            StrMapLen => V::Int(self.str_map_ref(&a[0])?.len() as i64),
            Neg => V::Int(
                self.int_value(&a[0])?
                    .checked_neg()
                    .ok_or_else(|| self.trap("Int overflow"))?,
            ),
            IntEq | IntLt | IntLe | IntGt | IntGe => {
                let x = self.int_value(&a[0])?;
                let y = self.int_value(&a[1])?;
                V::Bool(match op {
                    IntEq => x == y,
                    IntLt => x < y,
                    IntLe => x <= y,
                    IntGt => x > y,
                    _ => x >= y,
                })
            }
            IntToStr => {
                let s = self.int_value(&a[0])?.to_string();
                self.string(s)
            }
            StrToInt => {
                let n = self.str_ref(&a[0])?.parse::<i64>().ok().map(V::Int);
                self.option(n)
            }
            Not => V::Bool(!self.bool_value(&a[0])?),
            BoolEq => V::Bool(self.bool_value(&a[0])? == self.bool_value(&a[1])?),
            CharEq => V::Bool(self.char_value(&a[0])? == self.char_value(&a[1])?),
            CharLt => V::Bool(self.char_value(&a[0])? < self.char_value(&a[1])?),
            CharToInt => V::Int(self.char_value(&a[0])? as i64),
            IntToChar => {
                let c = u32::try_from(self.int_value(&a[0])?)
                    .ok()
                    .and_then(char::from_u32)
                    .map(V::Char);
                self.option(c)
            }
            StrEq => V::Bool(self.str_ref(&a[0])? == self.str_ref(&a[1])?),
            StrLt => V::Bool(self.str_ref(&a[0])? < self.str_ref(&a[1])?),
            StrConcat => {
                let left = self.str_ref(&a[0])?;
                let right = self.str_ref(&a[1])?;
                let mut s = String::with_capacity(left.len() + right.len());
                s.push_str(left);
                s.push_str(right);
                self.string(s)
            }
            StrByteLen => V::Int(self.str_ref(&a[0])?.len() as i64),
            StrByteAt => {
                let i = self.int_value(&a[0])?;
                let s = self.str_ref(&a[1])?;
                V::Int(
                    *s.as_bytes()
                        .get(usize::try_from(i).unwrap_or(usize::MAX))
                        .ok_or_else(|| self.trap("string byte index out of bounds"))?
                        as i64,
                )
            }
            StrSliceBytes => {
                let s = self.str_ref(&a[2])?;
                let (i, j) =
                    self.bounds(self.int_value(&a[0])?, self.int_value(&a[1])?, s.len())?;
                let s = s
                    .get(i..j)
                    .ok_or_else(|| self.trap("slice boundary is not a UTF-8 character boundary"))?
                    .to_string();
                self.string(s)
            }
            StrToChars => {
                let xs = self.str_ref(&a[0])?.chars().map(V::Char).collect();
                self.vector(xs)
            }
            CharsToStr => {
                let xs = self.vec_ref(&a[0])?;
                let s = xs
                    .iter()
                    .map(|v| self.char_value(v))
                    .collect::<RuntimeResult<String>>()?;
                self.string(s)
            }
            VecLen => V::Int(self.vec_ref(&a[0])?.len() as i64),
            VecGet | VecGetOpt => {
                let i = usize::try_from(self.int_value(&a[0])?).unwrap_or(usize::MAX);
                let v = self.vec_ref(&a[1])?.get(i).copied();
                if op == VecGetOpt {
                    self.option(v)
                } else {
                    v.ok_or_else(|| self.trap("vector index out of bounds"))?
                }
            }
            VecPush => {
                let source = self.vec_ref(&a[1])?;
                let mut xs = Vec::with_capacity(source.len() + 1);
                xs.extend_from_slice(source);
                xs.push(a[0]);
                self.vector(xs)
            }
            VecConcat => {
                let left = self.vec_ref(&a[0])?;
                let right = self.vec_ref(&a[1])?;
                let mut xs = Vec::with_capacity(left.len() + right.len());
                xs.extend_from_slice(left);
                xs.extend_from_slice(right);
                self.vector(xs)
            }
            VecSlice => {
                let xs = self.vec_ref(&a[2])?;
                let (i, j) =
                    self.bounds(self.int_value(&a[0])?, self.int_value(&a[1])?, xs.len())?;
                self.vector(xs[i..j].to_vec())
            }
            IntMapGet | IntMapInsert | IntMapRemove | IntMapEntries => {
                let maparg = match op {
                    IntMapGet | IntMapRemove => 1,
                    IntMapInsert => 2,
                    _ => 0,
                };
                let m = self.int_map_ref(&a[maparg])?;
                match op {
                    IntMapGet => {
                        let v = m.get(&self.int_value(&a[0])?).copied();
                        self.option(v)
                    }
                    IntMapInsert => {
                        let m = m.insert(self.int_value(&a[0])?, a[1]);
                        self.heap.alloc(Object::IntMap(m))
                    }
                    IntMapRemove => {
                        let m = m.remove(&self.int_value(&a[0])?);
                        self.heap.alloc(Object::IntMap(m))
                    }
                    IntMapEntries => {
                        // A root clone releases the heap borrow without copying entries.
                        let m = m.clone();
                        let mut xs = Vec::with_capacity(m.len());
                        m.for_each(&mut |k, v| {
                            xs.push(self.heap.alloc(Object::Adt(
                                CtorId { ty: PAIR, tag: 0 },
                                vec![V::Int(*k), *v],
                            )))
                        });
                        self.vector(xs)
                    }
                    _ => return Err(self.trap("unknown IntMap primitive")),
                }
            }
            StrMapGet | StrMapInsert | StrMapRemove | StrMapEntries => {
                let maparg = match op {
                    StrMapGet | StrMapRemove => 1,
                    StrMapInsert => 2,
                    _ => 0,
                };
                let m = self.str_map_ref(&a[maparg])?;
                match op {
                    StrMapGet => {
                        let v = m.get(self.str_ref(&a[0])?).copied();
                        self.option(v)
                    }
                    StrMapInsert => {
                        let m = m.insert(self.str_ref(&a[0])?.to_owned(), a[1]);
                        self.heap.alloc(Object::StrMap(m))
                    }
                    StrMapRemove => {
                        let m = m.remove(self.str_ref(&a[0])?);
                        self.heap.alloc(Object::StrMap(m))
                    }
                    StrMapEntries => {
                        let m = m.clone();
                        let mut xs = Vec::with_capacity(m.len());
                        m.for_each(&mut |k, v| {
                            let k = self.string(k.clone());
                            xs.push(
                                self.heap
                                    .alloc(Object::Adt(CtorId { ty: PAIR, tag: 0 }, vec![k, *v])),
                            )
                        });
                        self.vector(xs)
                    }
                    _ => return Err(self.trap("unknown StrMap primitive")),
                }
            }
            Panic => return Err(self.trap(self.string_value(&a[0])?)),
            IoReadFile => {
                let path = self.string_value(&a[0])?;
                let result = std::fs::read_to_string(path)
                    .map(|s| self.string(s))
                    .map_err(|e| e.to_string());
                self.result(result)
            }
            IoWriteFile => {
                let path = self.string_value(&a[0])?;
                let contents = self.string_value(&a[1])?;
                self.result(
                    std::fs::write(path, contents)
                        .map(|_| V::Unit)
                        .map_err(|e| e.to_string()),
                )
            }
            IoIsFile => V::Bool(std::path::Path::new(self.str_ref(&a[0])?).is_file()),
            IoPrint => {
                let s = self.string_value(&a[0])?;
                self.stdout.push_str(&s);
                if self.live_io {
                    let mut out = io::stdout().lock();
                    write!(out, "{s}")
                        .and_then(|()| out.flush())
                        .map_err(|e| self.trap(e.to_string()))?;
                }
                V::Unit
            }
            IoPrintln | IoEprintln => {
                let s = self.string_value(&a[0])?;
                if op == IoPrintln {
                    self.stdout.push_str(&s);
                    self.stdout.push('\n');
                    if self.live_io {
                        writeln!(io::stdout().lock(), "{s}")
                            .map_err(|e| self.trap(e.to_string()))?;
                    }
                } else {
                    self.stderr.push_str(&s);
                    self.stderr.push('\n');
                    if self.live_io {
                        writeln!(io::stderr().lock(), "{s}")
                            .map_err(|e| self.trap(e.to_string()))?;
                    }
                }
                V::Unit
            }
            IoReadLine => {
                let mut line = String::new();
                let n = io::stdin()
                    .read_line(&mut line)
                    .map_err(|e| self.trap(e.to_string()))?;
                let v = if n == 0 {
                    None
                } else {
                    if line.ends_with('\n') {
                        line.pop();
                        if line.ends_with('\r') {
                            line.pop();
                        }
                    }
                    Some(self.string(line))
                };
                self.option(v)
            }
            IntMapEmpty | StrMapEmpty | VecMap | VecFold | VecFromFn => {
                unreachable!("primitive handled by VM dispatch")
            }
        })
    }
}
