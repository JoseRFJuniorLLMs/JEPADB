//! Sorteio de lotes. Cada lote é função só da tabela, da semente e do número dele.

use crate::input::SourceId;
use crate::policy::{Delivery, SHARE_TOTAL};
use crate::table::{Component, ReplayTable, WindowRef};
use jepa_types::{Error, Result, TrajectoryId};
use std::ops::Range;

/// Maior lote aceito.
pub const MAX_BATCH: u32 = 1 << 20;

/// Semente do treino.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Seed(pub [u8; 32]);

impl From<u64> for Seed {
    fn from(v: u64) -> Self {
        let mut s = [0; 32];
        s[..8].copy_from_slice(&v.to_le_bytes());
        Self(s)
    }
}

/// Uma janela sorteada, com tudo o que o treinador precisa para corrigir o viés.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw {
    pub window: WindowRef,
    pub source: SourceId,
    /// Parte da mistura que a escolheu. É só informação: a chance já soma todas.
    pub component: Component,
    /// Chance de ela sair em uma posição do lote.
    pub probability: f64,
    /// Peso para multiplicar a perda.
    pub weight: f64,
}

/// Lote pronto para entregar.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    pub table: [u8; 32],
    pub index: u64,
    /// Passos por janela.
    pub window_len: u32,
    /// Janelas que podiam sair.
    pub population: u64,
    pub delivery: Delivery,
    pub draws: Vec<Draw>,
    /// Quantos pesos foram cortados por `max_weight`. Acima de zero, há viés.
    pub clipped: u32,
}

impl ReplayTable {
    /// Sorteia o lote de número `index`.
    ///
    /// Os lotes são independentes: dá para pedir o 1.000 sem passar pelos
    /// anteriores, retomar um treino ou repartir os números entre processos.
    pub fn draw(&self, seed: Seed, index: u64, size: u32) -> Result<Batch> {
        let picks = self.pick(seed, index, size)?;
        let mut clipped = 0;
        let draws = picks
            .into_iter()
            .map(|(i, component)| {
                let (weight, cut) = self.weight(i);
                clipped += u32::from(cut);
                Draw {
                    window: self.window(i).expect("janela sorteada existe"),
                    source: self.source(i),
                    component,
                    probability: self.probability(i),
                    weight,
                }
            })
            .collect();
        Ok(Batch {
            table: self.id(),
            index,
            window_len: self.policy().window_len,
            population: self.windows(),
            delivery: self.policy().delivery,
            draws,
            clipped,
        })
    }

    /// Quais lotes desta tabela usaram algum passo de `steps`.
    ///
    /// Serve para achar o que já foi entregue quando um trecho entra em
    /// quarentena. Refaz o sorteio, então não é preciso ter guardado os lotes.
    pub fn batches_using(
        &self,
        seed: Seed,
        batches: Range<u64>,
        size: u32,
        trajectory: TrajectoryId,
        steps: Range<u32>,
    ) -> Result<Vec<u64>> {
        let len = u64::from(self.policy().window_len);
        let mut out = Vec::new();
        for b in batches {
            let hit = self.pick(seed, b, size)?.into_iter().any(|(i, _)| {
                let w = self.window(i).expect("janela sorteada existe");
                w.trajectory == trajectory
                    && w.first_step < steps.end
                    && u64::from(w.first_step) + len > u64::from(steps.start)
            });
            if hit {
                out.push(b);
            }
        }
        Ok(out)
    }

    fn pick(&self, seed: Seed, index: u64, size: u32) -> Result<Vec<(u64, Component)>> {
        if size == 0 {
            return Err(Error::Invalid(
                "o lote precisa de ao menos uma janela".into(),
            ));
        }
        if size > MAX_BATCH {
            return Err(Error::too_large(
                "janelas no lote",
                size.into(),
                MAX_BATCH.into(),
            ));
        }
        let mut rng = Stream::new(seed, &self.id(), index, size);
        let mut picks = Vec::with_capacity(size as usize);
        for (c, n) in Component::ALL
            .into_iter()
            .zip(allocate(&mut rng, self.shares(), size))
        {
            let mass = self.mass(c);
            for j in 0..n {
                let x = rng.stratum(mass, j, n);
                let mut i = self.locate(c, x);
                if c == Component::Trajectory {
                    i += rng.below(self.group_windows(x));
                }
                picks.push((i, c));
            }
        }
        // Embaralha, para um pedaço do lote ter a mesma mistura que o todo.
        for i in (1..picks.len()).rev() {
            picks.swap(i, rng.below(i as u64 + 1) as usize);
        }
        Ok(picks)
    }
}

/// Quantas posições do lote cabem a cada parte da mistura.
///
/// Um só sorteio desloca uma régua de `size` marcas iguais sobre as fatias. Cada
/// parte recebe a sua fatia arredondada para cima ou para baixo, e a **média**
/// é exatamente a fatia, mesmo em lote de uma janela. Por isso a probabilidade
/// não depende do tamanho do lote.
fn allocate(rng: &mut Stream, shares: [u32; 5], size: u32) -> [u32; 5] {
    let total = u64::from(SHARE_TOTAL);
    let shift = rng.below(total);
    let mut counts = [0; 5];
    for j in 0..u64::from(size) {
        let mut x = (j * total + shift) / u64::from(size);
        for (count, share) in counts.iter_mut().zip(shares) {
            if x < u64::from(share) {
                *count += 1;
                break;
            }
            x -= u64::from(share);
        }
    }
    counts
}

/// Números sorteados, tirados da saída estendida do BLAKE3 com a semente como chave.
struct Stream {
    reader: blake3::OutputReader,
    buf: [u8; 1024],
    at: usize,
}

impl Stream {
    fn new(seed: Seed, table: &[u8; 32], index: u64, size: u32) -> Self {
        let mut h = blake3::Hasher::new_keyed(&seed.0);
        h.update(b"jepa-replay/draw/1");
        h.update(table);
        h.update(&index.to_le_bytes());
        h.update(&size.to_le_bytes());
        Self {
            reader: h.finalize_xof(),
            buf: [0; 1024],
            at: 1024,
        }
    }

    fn next(&mut self) -> u64 {
        if self.at == self.buf.len() {
            self.reader.fill(&mut self.buf);
            self.at = 0;
        }
        let mut b = [0; 8];
        b.copy_from_slice(&self.buf[self.at..self.at + 8]);
        self.at += 8;
        u64::from_le_bytes(b)
    }

    /// Inteiro entre 0 e `n - 1`, todos com a mesma chance. `n` maior que zero.
    fn below(&mut self, n: u64) -> u64 {
        // Descarta a sobra de 2^64 que não divide por `n`.
        let reject = n.wrapping_neg() % n;
        loop {
            let m = u128::from(self.next()) * u128::from(n);
            if m as u64 >= reject {
                return (m >> 64) as u64;
            }
        }
    }

    /// Posição em `0..mass`, sorteada dentro da parte `j` de `n` partes iguais.
    fn stratum(&mut self, mass: u64, j: u32, n: u32) -> u64 {
        let r = self.below(mass);
        ((u128::from(j) * u128::from(mass) + u128::from(r)) / u128::from(n)) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(seed: u64) -> Stream {
        Stream::new(Seed::from(seed), &[0; 32], 0, 1)
    }

    #[test]
    fn cada_parte_recebe_a_fatia_exata_na_media() {
        // Percorre todos os deslocamentos possíveis, em vez de sortear.
        for size in [1u32, 3, 7, 64] {
            let shares = [500_000, 300_000, 200_000, 0, 0];
            let mut sum = [0u64; 5];
            let total = u64::from(SHARE_TOTAL);
            for shift in 0..total {
                // Só a contagem por diferença de piso, equivalente a `allocate`.
                let mut before = 0u64;
                for (k, s) in shares.iter().enumerate() {
                    let count = |upto: u64| {
                        // Quantos j têm (j*total + shift)/size < upto.
                        (upto * u64::from(size))
                            .saturating_sub(shift)
                            .div_ceil(total)
                    };
                    sum[k] += count(before + s) - count(before);
                    before += s;
                }
            }
            for (k, s) in shares.iter().enumerate() {
                assert_eq!(sum[k], s * u64::from(size), "parte {k}, lote de {size}");
            }
        }
    }

    #[test]
    fn a_divisao_do_lote_bate_com_a_conta_por_piso() {
        let shares = [500_000u32, 300_000, 200_000, 0, 0];
        for s in 0..2000 {
            let counts = allocate(&mut stream(s), shares, 64);
            assert_eq!(counts.iter().sum::<u32>(), 64);
            assert_eq!(counts[0], 32);
            assert!((19..=20).contains(&counts[1]));
            assert!((12..=13).contains(&counts[2]));
        }
    }

    #[test]
    fn os_estratos_cobrem_tudo_sem_sobrepor() {
        let mut rng = stream(1);
        for mass in [1u64, 2, 5, 100, u64::from(u32::MAX) * 7] {
            for n in [1u32, 3, 8] {
                for j in 0..n {
                    for _ in 0..50 {
                        let x = rng.stratum(mass, j, n);
                        assert!(x < mass);
                        let (x, n, j) = (u128::from(x), u128::from(n), u128::from(j));
                        assert!((x + 1) * n > j * u128::from(mass));
                        assert!(x * n < (j + 1) * u128::from(mass));
                    }
                }
            }
        }
    }

    #[test]
    fn inteiros_pequenos_saem_com_a_mesma_chance() {
        let mut rng = stream(9);
        let mut seen = [0u32; 6];
        for _ in 0..60_000 {
            seen[rng.below(6) as usize] += 1;
        }
        // Qui-quadrado com 5 graus; 25,7 tem chance de 1 em 10 mil.
        let chi: f64 = seen
            .iter()
            .map(|&n| (f64::from(n) - 1e4).powi(2) / 1e4)
            .sum();
        assert!(chi < 25.7, "{seen:?}");
    }
}
