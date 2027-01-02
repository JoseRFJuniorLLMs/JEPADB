//! Conversão entre `f32` e o tipo numérico da época.

use half::slice::HalfFloatSliceExt;
use half::{bf16, f16};
use jepa_types::{Dtype, Error, Result};

/// Acrescenta `v` em `out` no tipo `dtype`, arredondando ao par mais próximo.
///
/// Recusa o que não fica finito **depois** de convertido: 70.000 é um `f32` comum
/// e vira infinito em binary16. Em caso de erro `out` volta a como estava.
pub fn push_f32(out: &mut Vec<u8>, v: &[f32], dtype: Dtype, what: &str) -> Result<()> {
    let start = out.len();
    out.reserve(v.len() * dtype.size());
    match dtype {
        Dtype::F32 => out.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        Dtype::Bf16 => {
            let mut b = [bf16::ZERO; 256];
            for v in v.chunks(b.len()) {
                let b = &mut b[..v.len()];
                b.convert_from_f32_slice(v);
                out.extend(b.iter().flat_map(|x| x.to_le_bytes()));
            }
        }
        Dtype::F16 => {
            let mut b = [f16::ZERO; 256];
            for v in v.chunks(b.len()) {
                let b = &mut b[..v.len()];
                b.convert_from_f32_slice(v);
                out.extend(b.iter().flat_map(|x| x.to_le_bytes()));
            }
        }
    }
    check_finite(&out[start..], dtype, what).inspect_err(|_| out.truncate(start))
}

/// A posição do primeiro NaN ou infinito.
pub fn first_non_finite(b: &[u8], dtype: Dtype) -> Option<usize> {
    // Nos três tipos, o expoente todo em um é NaN ou infinito. Somar um ao expoente
    // sozinho só chega ao bit do sinal nesse caso.
    let (mask, one) = match dtype {
        Dtype::Bf16 => (0x7f80, 0x0080),
        Dtype::F16 => (0x7c00, 0x0400),
        Dtype::F32 => {
            let bad = |c: &[u8; 4]| (u32::from_le_bytes(*c) & 0x7f80_0000) + 0x0080_0000;
            let (v, _) = b.as_chunks();
            return first_with_sign(
                v,
                |c| bad(c) >> 31 != 0,
                |v| v.iter().fold(0, |a, c| a | bad(c)) >> 31 != 0,
            );
        }
    };
    let bad = |c: &[u8; 2]| (u16::from_le_bytes(*c) & mask) + one;
    let (v, _) = b.as_chunks();
    first_with_sign(
        v,
        |c| bad(c) >> 15 != 0,
        |v| v.iter().fold(0, |a, c| a | bad(c)) >> 15 != 0,
    )
}

/// Primeiro um pedaço inteiro, sem desvio, que o compilador vetoriza; a posição só
/// se precisar.
fn first_with_sign<T>(
    v: &[T],
    one: impl Fn(&T) -> bool,
    any: impl Fn(&[T]) -> bool,
) -> Option<usize> {
    any(v).then(|| v.iter().position(one)).flatten()
}

pub fn check_finite(b: &[u8], dtype: Dtype, what: &str) -> Result<()> {
    match first_non_finite(b, dtype) {
        None => Ok(()),
        Some(i) => Err(Error::NonFinite(format!(
            "{what}: NaN ou infinito na posição {i}"
        ))),
    }
}

/// Converte números no tipo `dtype` para `f32`. `out` diz quantos.
pub fn to_f32(b: &[u8], dtype: Dtype, out: &mut [f32]) {
    debug_assert_eq!(b.len(), out.len() * dtype.size());
    match dtype {
        Dtype::F32 => {
            for (c, o) in b.chunks_exact(4).zip(out) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        Dtype::Bf16 => {
            for (c, o) in b.chunks_exact(2).zip(out) {
                *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            }
        }
        Dtype::F16 => {
            let mut t = [f16::ZERO; 256];
            for (c, o) in b.chunks(512).zip(out.chunks_mut(256)) {
                let t = &mut t[..o.len()];
                for (t, c) in t.iter_mut().zip(c.chunks_exact(2)) {
                    *t = f16::from_le_bytes([c[0], c[1]]);
                }
                t.convert_to_f32_slice(o);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ida(v: f32, d: Dtype) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        push_f32(&mut out, &[v], d, "t")?;
        Ok(out)
    }

    /// Valores conferidos à mão contra a definição de cada tipo.
    #[test]
    fn jepa_0003_r6_bf16_nao_e_binary16() {
        assert_eq!(ida(1.0, Dtype::Bf16).unwrap(), [0x80, 0x3f]);
        assert_eq!(ida(1.0, Dtype::F16).unwrap(), [0x00, 0x3c]);
        assert_eq!(ida(1.0, Dtype::F32).unwrap(), [0, 0, 0x80, 0x3f]);
        // Empates vão ao par: 1 + 2^-8 fica entre 1 e 1 + 2^-7 em BF16.
        let (b, f) = (2f32.powi(-8), 2f32.powi(-11));
        assert_eq!(ida(1.0 + b, Dtype::Bf16).unwrap(), [0x80, 0x3f]);
        assert_eq!(ida(1.0 + 3.0 * b, Dtype::Bf16).unwrap(), [0x82, 0x3f]);
        assert_eq!(ida(1.0 + f, Dtype::F16).unwrap(), [0x00, 0x3c]);
        assert_eq!(ida(1.0 + 3.0 * f, Dtype::F16).unwrap(), [0x02, 0x3c]);
    }

    #[test]
    fn jepa_0003_r7_infinito_que_nasce_na_conversao_e_recusado() {
        for d in Dtype::ALL {
            for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert_eq!(ida(v, *d).unwrap_err().code(), "JEPA_E_NON_FINITE");
            }
        }
        assert!(ida(65_504.0, Dtype::F16).is_ok());
        assert!(ida(65_520.0, Dtype::F16).is_err());
        assert!(ida(f32::MAX, Dtype::Bf16).is_err());
        assert!(ida(f32::MAX, Dtype::F32).is_ok());
    }

    /// Em qualquer posição de uma lista comprida, com os dois sinais, e sem acusar o
    /// maior número finito, que é o vizinho do infinito.
    #[test]
    fn jepa_0003_r7_acha_o_nao_finito_onde_ele_estiver() {
        for d in Dtype::ALL {
            let cases: [&[u8]; 4] = match d {
                Dtype::F32 => [
                    &[0xff, 0xff, 0x7f, 0x7f],
                    &[0xff, 0xff, 0x7f, 0xff],
                    &[0, 0, 0x80, 0xff],
                    &[1, 0, 0x80, 0x7f],
                ],
                Dtype::F16 => [&[0xff, 0x7b], &[0xff, 0xfb], &[0, 0xfc], &[1, 0x7c]],
                Dtype::Bf16 => [&[0x7f, 0x7f], &[0x7f, 0xff], &[0x80, 0xff], &[0x81, 0x7f]],
            };
            for n in [1, 7, 64, 100] {
                let good = [cases[0], cases[1]].concat().repeat(n);
                assert_eq!(first_non_finite(&good, *d), None, "{d}");
                for (at, bad) in (0..2 * n).flat_map(|i| [(i, cases[2]), (i, cases[3])]) {
                    let mut b = good.clone();
                    b[at * bad.len()..][..bad.len()].copy_from_slice(bad);
                    assert_eq!(first_non_finite(&b, *d), Some(at), "{d}");
                }
            }
        }
    }

    /// Todo padrão de 16 bits finito volta igual, nos dois tipos, também em
    /// tamanhos que não enchem o pedaço de 256.
    #[test]
    fn os_65536_padroes_vao_e_voltam() {
        for d in [Dtype::Bf16, Dtype::F16] {
            let todos: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
            let mut f = vec![0f32; 65_536];
            to_f32(&todos, d, &mut f);
            for (i, c) in todos.chunks_exact(2).enumerate() {
                assert_eq!(first_non_finite(c, d).is_some(), !f[i].is_finite());
            }
            let finitos: Vec<usize> = (0..65_536).filter(|i| f[*i].is_finite()).collect();
            let de: Vec<u8> = finitos
                .iter()
                .flat_map(|i| (*i as u16).to_le_bytes())
                .collect();
            let v: Vec<f32> = finitos.iter().map(|i| f[*i]).collect();
            let mut volta = Vec::new();
            push_f32(&mut volta, &v, d, "t").unwrap();
            assert!(volta == de, "{d:?}");
        }
    }
}
