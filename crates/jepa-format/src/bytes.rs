//! Leitura e escrita por deslocamento, sempre little-endian (JEPA-0003-R1).
//!
//! Nada aqui entra em pânico com entrada curta: quem lê confere o tamanho da
//! parte fixa uma vez, e estas funções devolvem zero fora dela.

macro_rules! le {
    ($get:ident, $put:ident, $t:ty) => {
        #[inline]
        pub fn $get(b: &[u8], at: usize) -> $t {
            const N: usize = size_of::<$t>();
            let mut v = [0u8; N];
            if let Some(s) = b.get(at..at + N) {
                v.copy_from_slice(s);
            }
            <$t>::from_le_bytes(v)
        }
        #[inline]
        pub fn $put(b: &mut [u8], at: usize, v: $t) {
            b[at..at + size_of::<$t>()].copy_from_slice(&v.to_le_bytes());
        }
    };
}

le!(u16_at, put_u16, u16);
le!(u32_at, put_u32, u32);
le!(u64_at, put_u64, u64);
le!(i64_at, put_i64, i64);
le!(f32_at, put_f32, f32);

pub fn arr<const N: usize>(b: &[u8], at: usize) -> [u8; N] {
    let mut v = [0u8; N];
    if let Some(s) = b.get(at..at + N) {
        v.copy_from_slice(s);
    }
    v
}

pub fn all_zero(b: &[u8]) -> bool {
    b.iter().all(|&x| x == 0)
}

/// Todo começo de parte dentro do corpo é múltiplo disto.
pub const PART_ALIGN: u64 = 64;

pub const fn align_up(v: u64, to: u64) -> u64 {
    v.next_multiple_of(to)
}
