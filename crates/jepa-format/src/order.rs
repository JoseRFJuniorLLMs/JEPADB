//! Ordem dos *patches* dentro do bloco.
//!
//! Vizinhos na imagem ficam perto no arquivo: a posição segue o código de
//! Morton, com os bits da coluna nos lugares pares. Em grade que não é potência
//! de dois, ordena-se pelo código e numera-se em sequência.

/// A troca entre linha-a-linha (como os *encoders* devolvem) e a ordem do bloco.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchOrder {
    rows: u16,
    cols: u16,
    /// `to_raster[posição no bloco] = índice linha-a-linha`.
    to_raster: Box<[u16]>,
    /// A inversa.
    to_position: Box<[u16]>,
}

impl PatchOrder {
    /// `None` se a grade não cabe em 65.535 *patches* ou é vazia.
    pub fn morton(rows: u16, cols: u16) -> Option<Self> {
        let n = u16::try_from(rows as u32 * cols as u32).ok()?;
        if n == 0 {
            return None;
        }
        let mut to_raster: Box<[u16]> = (0..n).collect();
        to_raster.sort_by_key(|&i| morton_code(i / cols, i % cols));
        let mut to_position = vec![0u16; n as usize].into_boxed_slice();
        for (pos, &r) in to_raster.iter().enumerate() {
            to_position[r as usize] = pos as u16;
        }
        Some(Self {
            rows,
            cols,
            to_raster,
            to_position,
        })
    }

    pub fn grid(&self) -> (u16, u16) {
        (self.rows, self.cols)
    }

    pub fn patches(&self) -> u16 {
        self.to_raster.len() as u16
    }

    /// Índice linha-a-linha do *patch* na posição `pos` do bloco.
    pub fn to_raster(&self, pos: usize) -> usize {
        self.to_raster[pos] as usize
    }

    /// Posição no bloco do *patch* da linha `row` e coluna `col`.
    pub fn position(&self, row: u16, col: u16) -> Option<usize> {
        (row < self.rows && col < self.cols)
            .then(|| self.to_position[row as usize * self.cols as usize + col as usize] as usize)
    }
}

fn morton_code(row: u16, col: u16) -> u32 {
    espalhar(col) | (espalhar(row) << 1)
}

/// Põe um zero entre cada dois bits.
fn espalhar(v: u16) -> u32 {
    let mut v = v as u32;
    v = (v | (v << 8)) & 0x00ff_00ff;
    v = (v | (v << 4)) & 0x0f0f_0f0f;
    v = (v | (v << 2)) & 0x3333_3333;
    (v | (v << 1)) & 0x5555_5555
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grade_2x2_e_3x3_conferidas_a_mao() {
        let o = PatchOrder::morton(2, 2).unwrap();
        assert_eq!(&*o.to_raster, [0, 1, 2, 3]);
        // Linha 0: códigos 0, 1, 4. Linha 1: 2, 3, 6. Linha 2: 8, 9, 12.
        let o = PatchOrder::morton(3, 3).unwrap();
        assert_eq!(&*o.to_raster, [0, 1, 3, 4, 2, 5, 6, 7, 8]);
        assert_eq!(o.position(0, 2), Some(4));
        assert_eq!(o.position(2, 2), Some(8));
        assert_eq!(o.position(3, 0), None);
    }

    #[test]
    fn e_sempre_uma_permutacao() {
        for (r, c) in [
            (1, 1),
            (1, 7),
            (16, 16),
            (14, 14),
            (24, 32),
            (5, 100),
            (255, 257),
        ] {
            let o = PatchOrder::morton(r, c).unwrap();
            for row in 0..r {
                for col in 0..c {
                    let p = o.position(row, col).unwrap();
                    assert_eq!(o.to_raster(p), row as usize * c as usize + col as usize);
                }
            }
        }
        assert!(PatchOrder::morton(0, 4).is_none());
        assert!(PatchOrder::morton(256, 256).is_none());
    }
}
