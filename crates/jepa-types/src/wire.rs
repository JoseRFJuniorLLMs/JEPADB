//! Codificação binária dos eventos: little-endian, campo a campo, sem serde nem
//! cópia de struct. O leitor confere cada tamanho contra o que resta **antes** de
//! alocar, e recusa sobra no fim.

use crate::error::{Error, Result};

#[derive(Debug, Default, Clone)]
pub struct Enc(Vec<u8>);

impl Enc {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.0.push(v);
        self
    }
    pub fn bool(&mut self, v: bool) -> &mut Self {
        self.u8(v as u8)
    }
    pub fn u16(&mut self, v: u16) -> &mut Self {
        self.raw(&v.to_le_bytes())
    }
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.raw(&v.to_le_bytes())
    }
    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.raw(&v.to_le_bytes())
    }
    pub fn i64(&mut self, v: i64) -> &mut Self {
        self.raw(&v.to_le_bytes())
    }
    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.raw(&v.to_le_bytes())
    }
    pub fn f64(&mut self, v: f64) -> &mut Self {
        self.raw(&v.to_le_bytes())
    }
    /// Bytes de tamanho fixo, sem prefixo.
    pub fn raw(&mut self, v: &[u8]) -> &mut Self {
        self.0.extend_from_slice(v);
        self
    }
    /// Bytes com o tamanho em `u32` na frente.
    pub fn bytes(&mut self, v: &[u8]) -> &mut Self {
        self.u32(u32::try_from(v.len()).expect("campo maior que 4 GiB"))
            .raw(v)
    }
    pub fn str(&mut self, v: &str) -> &mut Self {
        self.bytes(v.as_bytes())
    }
    pub fn opt<T>(&mut self, v: Option<T>, f: impl FnOnce(&mut Self, T)) -> &mut Self {
        self.bool(v.is_some());
        if let Some(v) = v {
            f(self, v);
        }
        self
    }
    pub fn list<T>(&mut self, v: &[T], mut f: impl FnMut(&mut Self, &T)) -> &mut Self {
        self.u32(u32::try_from(v.len()).expect("lista com mais de 4 bilhões de itens"));
        v.iter().for_each(|x| f(self, x));
        self
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
    pub fn into_vec(self) -> Vec<u8> {
        self.0
    }
}

#[derive(Debug, Clone)]
pub struct Dec<'a> {
    resto: &'a [u8],
    que: &'static str,
}

impl<'a> Dec<'a> {
    /// `que` entra na mensagem de erro: o nome do que se está lendo.
    pub fn new(bytes: &'a [u8], que: &'static str) -> Self {
        Self { resto: bytes, que }
    }

    fn curto(&self, falta: usize) -> Error {
        Error::Format(format!(
            "{}: faltam dados (pede {falta} bytes, restam {})",
            self.que,
            self.resto.len()
        ))
    }

    pub fn raw(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.resto.len() {
            return Err(self.curto(n));
        }
        let (a, b) = self.resto.split_at(n);
        self.resto = b;
        Ok(a)
    }
    pub fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.raw(N)?);
        Ok(a)
    }
    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    pub fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            n => Err(self.erro(format!("esperava sim ou não, veio {n}"))),
        }
    }
    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    pub fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.array()?))
    }
    pub fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.array()?))
    }
    pub fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.array()?))
    }
    pub fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.u32()? as usize;
        self.raw(n)
    }
    pub fn str(&mut self) -> Result<&'a str> {
        let b = self.bytes()?;
        std::str::from_utf8(b).map_err(|_| self.erro("texto que não é UTF-8".into()))
    }
    pub fn opt<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<Option<T>> {
        self.bool()?.then(|| f(self)).transpose()
    }
    /// `min` é o menor tamanho de um item, em bytes: com ele uma contagem
    /// mentirosa é recusada antes de reservar memória.
    pub fn list<T>(
        &mut self,
        min: usize,
        mut f: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<T>> {
        let n = self.u32()? as usize;
        if n.checked_mul(min.max(1))
            .is_none_or(|t| t > self.resto.len())
        {
            return Err(self.erro(format!("lista de {n} itens não cabe no que resta")));
        }
        (0..n).map(|_| f(self)).collect()
    }

    pub fn remaining(&self) -> usize {
        self.resto.len()
    }
    pub fn erro(&self, s: String) -> Error {
        Error::Format(format!("{}: {s}", self.que))
    }
    /// Recusa bytes que sobraram: um campo a mais é uma versão desconhecida.
    pub fn finish(self) -> Result<()> {
        if self.resto.is_empty() {
            Ok(())
        } else {
            let n = self.resto.len();
            Err(self.erro(format!("sobraram {n} bytes")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vai_e_volta() {
        let mut e = Enc::new();
        e.u8(1).u16(2).u32(3).u64(4).i64(-5).f32(6.5).f64(-7.25);
        e.str("época").opt(Some(9u32), |e, v| {
            e.u32(v);
        });
        e.opt(None::<u32>, |_, _| {});
        e.list(&[1u16, 2, 3], |e, v| {
            e.u16(*v);
        });
        let v = e.into_vec();
        let mut d = Dec::new(&v, "teste");
        assert_eq!(d.u8().unwrap(), 1);
        assert_eq!(d.u16().unwrap(), 2);
        assert_eq!(d.u32().unwrap(), 3);
        assert_eq!(d.u64().unwrap(), 4);
        assert_eq!(d.i64().unwrap(), -5);
        assert_eq!(d.f32().unwrap(), 6.5);
        assert_eq!(d.f64().unwrap(), -7.25);
        assert_eq!(d.str().unwrap(), "época");
        assert_eq!(d.opt(|d| d.u32()).unwrap(), Some(9));
        assert_eq!(d.opt(|d| d.u32()).unwrap(), None);
        assert_eq!(d.list(2, |d| d.u16()).unwrap(), [1, 2, 3]);
        d.finish().unwrap();
        // Cortado em qualquer ponto dá erro, nunca pânico.
        for n in 0..v.len() {
            let mut d = Dec::new(&v[..n], "teste");
            let _ = (|| -> Result<()> {
                d.raw(1 + 2 + 4 + 8 + 8 + 4 + 8)?;
                d.str()?;
                d.opt(|d| d.u32())?;
                d.opt(|d| d.u32())?;
                d.list(2, |d| d.u16())?;
                panic!("leu um registro cortado em {n}")
            })()
            .unwrap_err();
        }
    }

    #[test]
    fn contagem_mentirosa_nao_aloca() {
        let mut e = Enc::new();
        e.u32(u32::MAX);
        let v = e.into_vec();
        assert!(Dec::new(&v, "t").list(1, |d| d.u8()).is_err());
        assert!(Dec::new(&v, "t").bytes().is_err());
        assert!(Dec::new(&v, "t").finish().is_err());
    }
}
