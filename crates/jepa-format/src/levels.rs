//! O mapa de níveis de um passo: 2 bits por *patch*.
//!
//! O *patch* de posição `j` fica no byte `j / 4`, bits `2 * (j % 4)` e seguinte.

/// O que está guardado de um *patch*.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Level {
    /// Só a referência. Não aparece em bloco `ABS`.
    Elided = 0b00,
    /// Resíduo quantizado. Não aparece em bloco `ABS`.
    Residual = 0b01,
    /// O vetor inteiro, no tipo da época.
    Absolute = 0b10,
    /// Ausente ou inválido na captura. Não é máscara de treino.
    Absent = 0b11,
}

pub const fn levels_len(patches: u16) -> usize {
    (patches as usize).div_ceil(4)
}

pub const fn ref_mode_len(patches: u16) -> usize {
    (patches as usize).div_ceil(8)
}

pub fn get(map: &[u8], j: usize) -> Level {
    match map.get(j / 4).map_or(0b11, |b| (b >> (2 * (j % 4))) & 0b11) {
        0b00 => Level::Elided,
        0b01 => Level::Residual,
        0b10 => Level::Absolute,
        _ => Level::Absent,
    }
}

pub(crate) fn set(map: &mut [u8], j: usize, l: Level) {
    let desl = 2 * (j % 4);
    map[j / 4] = (map[j / 4] & !(0b11 << desl)) | ((l as u8) << desl);
}

/// Quantos *patches* de cada nível, nos primeiros `n`: `[00, 01, 10, 11]`.
pub fn count(map: &[u8], n: usize) -> [u32; 4] {
    let mut c = [0u32; 4];
    let inteiros = n / 4;
    let (cheios, _) = map.split_at(inteiros.min(map.len()));
    for p in cheios.chunks(8) {
        let mut b = [0u8; 8];
        b[..p.len()].copy_from_slice(p);
        let w = u64::from_le_bytes(b);
        const BAIXOS: u64 = 0x5555_5555_5555_5555;
        let (lo, hi) = (w & BAIXOS, (w >> 1) & BAIXOS);
        let (n3, n1, n2) = (
            (lo & hi).count_ones(),
            (lo & !hi).count_ones(),
            (hi & !lo).count_ones(),
        );
        c[1] += n1;
        c[2] += n2;
        c[3] += n3;
        c[0] += p.len() as u32 * 4 - n1 - n2 - n3;
    }
    for j in inteiros * 4..n {
        c[get(map, j) as usize] += 1;
    }
    c
}

/// Os bits que sobram no último byte são zero?
pub fn tail_is_zero(map: &[u8], n: usize) -> bool {
    n.is_multiple_of(4) || map.get(n / 4).is_some_and(|b| b >> (2 * (n % 4)) == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contagem_bate_com_a_lenta_em_todo_corte() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for n in 0..200usize {
            let mut map = vec![0u8; n.div_ceil(4)];
            let mut esperado = [0u32; 4];
            for j in 0..n {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let l = [
                    Level::Elided,
                    Level::Residual,
                    Level::Absolute,
                    Level::Absent,
                ][(x >> 60) as usize & 3];
                set(&mut map, j, l);
                esperado[l as usize] += 1;
                assert_eq!(get(&map, j), l);
            }
            assert_eq!(count(&map, n), esperado);
            assert!(tail_is_zero(&map, n));
            if n % 4 != 0 {
                map[n / 4] |= 0x80;
                assert!(!tail_is_zero(&map, n));
            }
        }
    }
}
