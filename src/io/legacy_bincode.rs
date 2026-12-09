//! A reader and writer for the value layout of `bincode`'s legacy
//! configuration, which the native binary format uses for weights.
//!
//! The layout, as `bincode::config::legacy()` writes it: little-endian
//! integers of fixed width (`u8` to `u128`, `i8` to `i128`), `bool` as one
//! byte (0 or 1), `f32`/`f64` as their IEEE 754 bits in little-endian order,
//! `char` as its UTF-8 bytes, strings and byte strings as a `u64` length
//! followed by the bytes, sequences and maps as a `u64` length followed by
//! the elements (maps: key then value), `Option` as one tag byte (0 for
//! `None`, 1 for `Some`) followed by the value, unit and unit structs as
//! nothing, newtype structs as their content, tuples and structs as their
//! fields in order, and enum variants as a `u32` variant index followed by
//! the variant's content. The format is not self-describing, so reading
//! needs the type.

use serde::de::{self, DeserializeSeed, IntoDeserializer, Visitor};
use serde::ser::{self, Serialize};
use std::fmt;

/// An error of the legacy layout.
#[derive(Debug)]
pub(crate) struct LayoutError(String);

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LayoutError {}

impl ser::Error for LayoutError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        LayoutError(msg.to_string())
    }
}

impl de::Error for LayoutError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        LayoutError(msg.to_string())
    }
}

type R<T> = std::result::Result<T, LayoutError>;

/// Encodes `value` in the legacy layout.
pub(crate) fn encode<T: Serialize + ?Sized>(value: &T) -> R<Vec<u8>> {
    let mut s = Writer { out: Vec::new() };
    value.serialize(&mut s)?;
    Ok(s.out)
}

/// Decodes a value of type `T` from the start of `bytes` and returns it with
/// the number of bytes read.
pub(crate) fn decode<T: de::DeserializeOwned>(bytes: &[u8]) -> R<(T, usize)> {
    let mut d = Reader {
        input: bytes,
        pos: 0,
    };
    let v = T::deserialize(&mut d)?;
    Ok((v, d.pos))
}

struct Writer {
    out: Vec<u8>,
}

impl Writer {
    fn len(&mut self, n: usize) {
        self.out.extend_from_slice(&(n as u64).to_le_bytes());
    }
}

macro_rules! ser_le {
    ($($f:ident: $t:ty),*) => {$(
        fn $f(self, v: $t) -> R<()> {
            self.out.extend_from_slice(&v.to_le_bytes());
            Ok(())
        }
    )*};
}

impl ser::Serializer for &mut Writer {
    type Ok = ();
    type Error = LayoutError;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    ser_le!(serialize_i8: i8, serialize_i16: i16, serialize_i32: i32, serialize_i64: i64,
        serialize_i128: i128, serialize_u8: u8, serialize_u16: u16, serialize_u32: u32,
        serialize_u64: u64, serialize_u128: u128, serialize_f32: f32, serialize_f64: f64);

    fn serialize_bool(self, v: bool) -> R<()> {
        self.out.push(u8::from(v));
        Ok(())
    }
    fn serialize_char(self, v: char) -> R<()> {
        let mut b = [0u8; 4];
        self.out.extend_from_slice(v.encode_utf8(&mut b).as_bytes());
        Ok(())
    }
    fn serialize_str(self, v: &str) -> R<()> {
        self.serialize_bytes(v.as_bytes())
    }
    fn serialize_bytes(self, v: &[u8]) -> R<()> {
        self.len(v.len());
        self.out.extend_from_slice(v);
        Ok(())
    }
    fn serialize_none(self) -> R<()> {
        self.out.push(0);
        Ok(())
    }
    fn serialize_some<T: Serialize + ?Sized>(self, v: &T) -> R<()> {
        self.out.push(1);
        v.serialize(self)
    }
    fn serialize_unit(self) -> R<()> {
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> R<()> {
        Ok(())
    }
    fn serialize_unit_variant(self, _: &'static str, i: u32, _: &'static str) -> R<()> {
        self.serialize_u32(i)
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(self, _: &'static str, v: &T) -> R<()> {
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        i: u32,
        _: &'static str,
        v: &T,
    ) -> R<()> {
        self.serialize_u32(i)?;
        v.serialize(self)
    }
    fn serialize_seq(self, len: Option<usize>) -> R<Self> {
        let n = len.ok_or_else(|| LayoutError("a sequence needs a known length".into()))?;
        self.len(n);
        Ok(self)
    }
    fn serialize_tuple(self, _: usize) -> R<Self> {
        Ok(self)
    }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> R<Self> {
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        i: u32,
        _: &'static str,
        _: usize,
    ) -> R<Self> {
        self.serialize_u32(i)?;
        Ok(self)
    }
    fn serialize_map(self, len: Option<usize>) -> R<Self> {
        let n = len.ok_or_else(|| LayoutError("a map needs a known length".into()))?;
        self.len(n);
        Ok(self)
    }
    fn serialize_struct(self, _: &'static str, _: usize) -> R<Self> {
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        i: u32,
        _: &'static str,
        _: usize,
    ) -> R<Self> {
        self.serialize_u32(i)?;
        Ok(self)
    }
    fn is_human_readable(&self) -> bool {
        false
    }
}

macro_rules! compound {
    ($($tr:ident :: $f:ident),*) => {$(
        impl ser::$tr for &mut Writer {
            type Ok = ();
            type Error = LayoutError;
            fn $f<T: Serialize + ?Sized>(&mut self, v: &T) -> R<()> {
                v.serialize(&mut **self)
            }
            fn end(self) -> R<()> {
                Ok(())
            }
        }
    )*};
}
compound!(
    SerializeSeq::serialize_element,
    SerializeTuple::serialize_element,
    SerializeTupleStruct::serialize_field,
    SerializeTupleVariant::serialize_field
);

impl ser::SerializeMap for &mut Writer {
    type Ok = ();
    type Error = LayoutError;
    fn serialize_key<T: Serialize + ?Sized>(&mut self, k: &T) -> R<()> {
        k.serialize(&mut **self)
    }
    fn serialize_value<T: Serialize + ?Sized>(&mut self, v: &T) -> R<()> {
        v.serialize(&mut **self)
    }
    fn end(self) -> R<()> {
        Ok(())
    }
}

impl ser::SerializeStruct for &mut Writer {
    type Ok = ();
    type Error = LayoutError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, _: &'static str, v: &T) -> R<()> {
        v.serialize(&mut **self)
    }
    fn end(self) -> R<()> {
        Ok(())
    }
}

impl ser::SerializeStructVariant for &mut Writer {
    type Ok = ();
    type Error = LayoutError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, _: &'static str, v: &T) -> R<()> {
        v.serialize(&mut **self)
    }
    fn end(self) -> R<()> {
        Ok(())
    }
}

struct Reader<'a> {
    input: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.input.len())
            .ok_or_else(|| LayoutError(format!("unexpected end of data: need {n} more bytes")))?;
        let b = &self.input[self.pos..end];
        self.pos = end;
        Ok(b)
    }
    fn array<const N: usize>(&mut self) -> R<[u8; N]> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }
    fn len(&mut self) -> R<usize> {
        let n = u64::from_le_bytes(self.array()?);
        let n = usize::try_from(n).map_err(|_| LayoutError(format!("length {n} too large")))?;
        // a length cannot exceed the bytes left (every element takes at
        // least one byte, except zero-sized ones, which serde never lets
        // grow without bound here); this bounds allocation on corrupt input.
        if n > self.input.len() - self.pos && n > 1 << 20 {
            return Err(LayoutError(format!("length {n} exceeds the data")));
        }
        Ok(n)
    }
}

macro_rules! de_le {
    ($($f:ident: $t:ty => $visit:ident),*) => {$(
        fn $f<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
            v.$visit(<$t>::from_le_bytes(self.array()?))
        }
    )*};
}

impl<'de> de::Deserializer<'de> for &mut Reader<'de> {
    type Error = LayoutError;

    fn deserialize_any<V: Visitor<'de>>(self, _: V) -> R<V::Value> {
        Err(LayoutError(
            "the legacy layout is not self-describing; the type must be known".into(),
        ))
    }

    de_le!(deserialize_i8: i8 => visit_i8, deserialize_i16: i16 => visit_i16,
        deserialize_i32: i32 => visit_i32, deserialize_i64: i64 => visit_i64,
        deserialize_i128: i128 => visit_i128, deserialize_u8: u8 => visit_u8,
        deserialize_u16: u16 => visit_u16, deserialize_u32: u32 => visit_u32,
        deserialize_u64: u64 => visit_u64, deserialize_u128: u128 => visit_u128,
        deserialize_f32: f32 => visit_f32, deserialize_f64: f64 => visit_f64);

    fn deserialize_bool<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
        match self.take(1)?[0] {
            0 => v.visit_bool(false),
            1 => v.visit_bool(true),
            b => Err(LayoutError(format!("invalid bool byte {b}"))),
        }
    }
    fn deserialize_char<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
        let first = self.take(1)?[0];
        let width = match first {
            0x00..=0x7F => 1,
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF7 => 4,
            _ => return Err(LayoutError("invalid UTF-8 in a char".into())),
        };
        let start = self.pos - 1;
        self.take(width - 1)?;
        let s = std::str::from_utf8(&self.input[start..self.pos])
            .map_err(|e| LayoutError(e.to_string()))?;
        v.visit_char(s.chars().next().expect("one char"))
    }
    fn deserialize_str<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
        let n = self.len()?;
        let b = self.take(n)?;
        v.visit_borrowed_str(std::str::from_utf8(b).map_err(|e| LayoutError(e.to_string()))?)
    }
    fn deserialize_string<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
        self.deserialize_str(v)
    }
    fn deserialize_bytes<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
        let n = self.len()?;
        v.visit_borrowed_bytes(self.take(n)?)
    }
    fn deserialize_byte_buf<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
        self.deserialize_bytes(v)
    }
    fn deserialize_option<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
        match self.take(1)?[0] {
            0 => v.visit_none(),
            1 => v.visit_some(self),
            b => Err(LayoutError(format!("invalid Option tag {b}"))),
        }
    }
    fn deserialize_unit<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
        v.visit_unit()
    }
    fn deserialize_unit_struct<V: Visitor<'de>>(self, _: &'static str, v: V) -> R<V::Value> {
        v.visit_unit()
    }
    fn deserialize_newtype_struct<V: Visitor<'de>>(self, _: &'static str, v: V) -> R<V::Value> {
        v.visit_newtype_struct(self)
    }
    fn deserialize_seq<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
        let n = self.len()?;
        v.visit_seq(Counted { r: self, left: n })
    }
    fn deserialize_tuple<V: Visitor<'de>>(self, n: usize, v: V) -> R<V::Value> {
        v.visit_seq(Counted { r: self, left: n })
    }
    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        n: usize,
        v: V,
    ) -> R<V::Value> {
        v.visit_seq(Counted { r: self, left: n })
    }
    fn deserialize_map<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
        let n = self.len()?;
        v.visit_map(Counted { r: self, left: n })
    }
    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        fields: &'static [&'static str],
        v: V,
    ) -> R<V::Value> {
        v.visit_seq(Counted {
            r: self,
            left: fields.len(),
        })
    }
    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: &'static [&'static str],
        v: V,
    ) -> R<V::Value> {
        v.visit_enum(self)
    }
    fn deserialize_identifier<V: Visitor<'de>>(self, v: V) -> R<V::Value> {
        self.deserialize_u32(v)
    }
    fn deserialize_ignored_any<V: Visitor<'de>>(self, _: V) -> R<V::Value> {
        Err(LayoutError(
            "the legacy layout cannot skip a value of unknown type".into(),
        ))
    }
    fn is_human_readable(&self) -> bool {
        false
    }
}

struct Counted<'r, 'de> {
    r: &'r mut Reader<'de>,
    left: usize,
}

impl<'de> de::SeqAccess<'de> for Counted<'_, 'de> {
    type Error = LayoutError;
    fn next_element_seed<T: DeserializeSeed<'de>>(&mut self, seed: T) -> R<Option<T::Value>> {
        if self.left == 0 {
            return Ok(None);
        }
        self.left -= 1;
        seed.deserialize(&mut *self.r).map(Some)
    }
    fn size_hint(&self) -> Option<usize> {
        Some(self.left.min(4096))
    }
}

impl<'de> de::MapAccess<'de> for Counted<'_, 'de> {
    type Error = LayoutError;
    fn next_key_seed<K: DeserializeSeed<'de>>(&mut self, seed: K) -> R<Option<K::Value>> {
        if self.left == 0 {
            return Ok(None);
        }
        self.left -= 1;
        seed.deserialize(&mut *self.r).map(Some)
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> R<V::Value> {
        seed.deserialize(&mut *self.r)
    }
}

impl<'de> de::EnumAccess<'de> for &mut Reader<'de> {
    type Error = LayoutError;
    type Variant = Self;
    fn variant_seed<V: DeserializeSeed<'de>>(self, seed: V) -> R<(V::Value, Self)> {
        let i = u32::from_le_bytes(self.array()?);
        let v = seed.deserialize(i.into_deserializer())?;
        Ok((v, self))
    }
}

impl<'de> de::VariantAccess<'de> for &mut Reader<'de> {
    type Error = LayoutError;
    fn unit_variant(self) -> R<()> {
        Ok(())
    }
    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, seed: T) -> R<T::Value> {
        seed.deserialize(self)
    }
    fn tuple_variant<V: Visitor<'de>>(self, n: usize, v: V) -> R<V::Value> {
        v.visit_seq(Counted { r: self, left: n })
    }
    fn struct_variant<V: Visitor<'de>>(self, fields: &'static [&'static str], v: V) -> R<V::Value> {
        v.visit_seq(Counted {
            r: self,
            left: fields.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semiring::*;

    // the expected bytes were produced by `bincode` 2.0 with
    // `config::legacy()` (the encoder 0.3.0 used), compared byte for byte
    // with this module before the dependency was removed.
    fn golden<T>(v: T, hex: &str)
    where
        T: Serialize + de::DeserializeOwned + PartialEq + fmt::Debug,
    {
        let ours = encode(&v).unwrap();
        let text: String = ours.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(text, hex, "{v:?}");
        let (back, n): (T, usize) = decode(&ours).unwrap();
        assert_eq!(back, v);
        assert_eq!(n, ours.len());
    }

    #[test]
    fn matches_the_bincode_legacy_layout() {
        golden(TropicalWeight::new(1.5), "0000c03f");
        golden(TropicalWeight::new(f32::INFINITY), "0000807f");
        golden(LogWeight::new(-0.25), "000000000000d0bf");
        golden(ProbabilityWeight::new(0.125), "000000000000c03f");
        golden(RealWeight::new(-3.0), "00000000000008c0");
        golden(BooleanWeight::new(true), "01");
        golden(IntegerWeight::new(-7), "f9ffffffffffffff");
        golden(MinWeight::new(2.0), "00000040");
        golden(MaxWeight::new(-2.0), "000000c0");
        golden(
            StringWeight::from_bytes(vec![1, 2, 255]),
            "0103000000000000000102ff",
        );
        golden(<StringWeight as num_traits::Zero>::zero(), "00");
        golden(
            ProductWeight::new(TropicalWeight::new(1.0), LogWeight::new(2.0)),
            "0000803f0000000000000040",
        );
        golden(
            Some(vec![(1u32, "ab".to_string(), 'é', -1i128, 7u16)]),
            "010100000000000000010000000200000000000000\
             6162c3a9ffffffffffffffffffffffffffffffff0700",
        );
        golden(
            std::collections::BTreeMap::from([(1u8, false), (2, true)]),
            "020000000000000001000201",
        );
        #[derive(serde::Serialize, serde::Deserialize, PartialEq, Debug)]
        enum E {
            A,
            B(u8),
            C { x: i16, y: f64 },
            D(u8, u8),
        }
        golden(
            vec![E::A, E::B(3), E::C { x: -2, y: 0.5 }, E::D(1, 2)],
            "04000000000000000000000001000000030200\
             0000feff000000000000e03f030000000102",
        );
    }

    #[test]
    fn refuses_truncated_and_invalid_input() {
        assert!(decode::<f64>(&[0, 0, 0]).is_err());
        assert!(decode::<bool>(&[2]).is_err());
        assert!(decode::<Option<u8>>(&[3, 0]).is_err());
        assert!(decode::<Vec<u8>>(&[0xff; 8]).is_err());
        assert!(decode::<String>(&[1, 0, 0, 0, 0, 0, 0, 0, 0xff]).is_err());
    }

    #[test]
    fn reads_a_native_file_written_by_0_3_0() {
        // a log machine written by the 0.3.0 writer (`write_binary` is
        // unchanged since; its weights went through bincode's legacy layout):
        // states 0 (start) and 1 (final 0.5), arcs 0 -1:2/0.25-> 1 and
        // 0 -0:3/1.0-> 0.
        use crate::prelude::*;
        let hex = "425453460100000002000000000000000002000000010000000200000008000000\
                   000000000000d03f01000000000000000300000008000000000000000000f03f00\
                   0000000108000000000000000000e03f00000000";
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let f: VectorFst<LogWeight> = crate::io::read_binary(&mut &bytes[..]).unwrap();
        assert_eq!(f.start(), Some(0));
        assert_eq!(f.num_states(), 2);
        assert_eq!(f.final_weight(1), Some(&LogWeight::new(0.5)));
        let arcs: Vec<_> = f.arcs(0).collect();
        assert_eq!(arcs.len(), 2);
        assert_eq!(
            (arcs[0].ilabel, arcs[0].olabel, arcs[0].nextstate),
            (1, 2, 1)
        );
        assert_eq!(arcs[0].weight, LogWeight::new(0.25));
        assert_eq!(
            (arcs[1].ilabel, arcs[1].olabel, arcs[1].nextstate),
            (0, 3, 0)
        );
        let mut out = Vec::new();
        crate::io::write_binary(&f, &mut out).unwrap();
        assert_eq!(out, bytes);
    }
}
