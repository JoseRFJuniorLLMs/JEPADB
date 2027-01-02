//! Distâncias. Uma rápida em `f32`, com erro conhecido, para varrer tudo; e uma
//! lenta em `f64`, que dá a palavra final sobre os poucos que sobram.

use half::slice::HalfFloatSliceExt;
use jepa_types::Metric;
use std::hint::black_box;

/// Somas parciais independentes. O compilador põe várias em uma instrução só,
/// e a ordem das contas é sempre a mesma.
const LANES: usize = 16;

/// Vetores de uma página, lado a lado, no tipo em que foram gravados.
#[derive(Debug, Clone)]
pub(crate) enum Data {
    Bf16(Vec<u16>),
    F16(Vec<half::f16>),
    F32(Vec<f32>),
}

/// O que a consulta prepara uma vez só.
pub(crate) struct Prepared<'a> {
    metric: Metric,
    /// Com cosseno, a consulta já dividida pela norma.
    fast: Vec<f32>,
    raw: &'a [f32],
    norm: f64,
    /// Erro da conta rápida: absoluto no cosseno, relativo em L2.
    error: f32,
}

impl<'a> Prepared<'a> {
    pub(crate) fn new(metric: Metric, query: &'a [f32]) -> Self {
        let norm = norm(query.iter().map(|&x| f64::from(x)));
        let fast = match metric {
            Metric::Cosine => query
                .iter()
                .map(|&x| (f64::from(x) / norm) as f32)
                .collect(),
            Metric::L2 => query.to_vec(),
        };
        // Cada soma parcial acumula `dim / LANES` arredondamentos; os outros 16
        // cobrem o produto, a redução e as divisões. Uma folga de duas vezes.
        let steps = query.len().div_ceil(LANES) + 16;
        Self {
            metric,
            fast,
            raw: query,
            norm,
            error: steps as f32 * f32::EPSILON,
        }
    }

    /// Menor e maior valor que a distância verdadeira pode ter, dada a rápida.
    pub(crate) fn bounds(&self, fast: f32) -> (f32, f32) {
        match self.metric {
            Metric::Cosine => (fast - self.error, fast + self.error),
            // O termo absoluto cobre números pequenos demais para `f32`.
            Metric::L2 => (
                fast * (1.0 - self.error) - f32::MIN_POSITIVE * 1e6,
                fast * (1.0 + self.error) + f32::MIN_POSITIVE * 1e6,
            ),
        }
    }

    /// Distância rápida do vetor `row`. NaN quer dizer "não deu para saber".
    pub(crate) fn fast(&self, data: &Data, row: usize, inverse: f32, scratch: &mut [f32]) -> f32 {
        let d = self.fast.len();
        let at = row * d..(row + 1) * d;
        let q = &self.fast[..];
        let value = match (self.metric, data) {
            (Metric::Cosine, Data::Bf16(v)) => {
                1.0 - sum(q, &v[at], from_bf16, |a, b| a * b) * inverse
            }
            (Metric::L2, Data::Bf16(v)) => sum(q, &v[at], from_bf16, square),
            (Metric::Cosine, Data::F32(v)) => 1.0 - sum(q, &v[at], |x| x, |a, b| a * b) * inverse,
            (Metric::L2, Data::F32(v)) => sum(q, &v[at], |x| x, square),
            (metric, Data::F16(v)) => {
                v[at].convert_to_f32_slice(scratch);
                match metric {
                    Metric::Cosine => 1.0 - sum(q, scratch, |x| x, |a, b| a * b) * inverse,
                    Metric::L2 => sum(q, scratch, |x| x, square),
                }
            }
        };
        if value.is_finite() {
            value
        } else {
            f32::NAN
        }
    }

    /// A distância que ordena a resposta: `1 - cosseno`, ou L2 ao quadrado.
    pub(crate) fn exact(&self, data: &Data, row: usize) -> f64 {
        let d = self.raw.len();
        let pairs = || {
            self.raw
                .iter()
                .enumerate()
                .map(move |(i, &q)| (f64::from(q), data.get(row * d + i)))
        };
        match self.metric {
            Metric::L2 => pairs().map(|(a, b)| (a - b) * (a - b)).sum(),
            Metric::Cosine => {
                let other = norm(pairs().map(|p| p.1));
                if other == 0.0 {
                    return 1.0;
                }
                let dot: f64 = pairs().map(|(a, b)| a * b).sum();
                1.0 - dot / (self.norm * other)
            }
        }
    }
}

impl Data {
    /// Pede à memória o vetor `row`, lendo um número de cada linha de cache: os
    /// pedidos saem juntos, e ele já chegou quando a conta for usá-lo. Em `f32` a
    /// conta é curta, e a memória não dá mais que ela pede: aí só atrapalharia.
    pub(crate) fn ask(&self, row: usize, dim: usize) {
        const LINE: usize = 64 / 2;
        let at = (row * dim..).step_by(LINE).take(dim.div_ceil(LINE));
        black_box(match self {
            Self::Bf16(v) => at.map_while(|i| v.get(i)).fold(0, |a, x| a ^ x),
            Self::F16(v) => at.map_while(|i| v.get(i)).fold(0, |a, x| a ^ x.to_bits()),
            Self::F32(_) => 0,
        });
    }

    fn get(&self, i: usize) -> f64 {
        match self {
            Self::Bf16(v) => f64::from(from_bf16(v[i])),
            Self::F16(v) => v[i].to_f64(),
            Self::F32(v) => f64::from(v[i]),
        }
    }

    /// Inverso da norma do vetor `row`, para a conta rápida do cosseno.
    pub(crate) fn inverse_norm(&self, row: usize, dim: usize) -> f32 {
        let n = norm((row * dim..(row + 1) * dim).map(|i| self.get(i)));
        if n == 0.0 {
            // Vetor nulo não aponta para lado nenhum: cosseno zero.
            0.0
        } else if (1e-30..1e37).contains(&n) {
            (1.0 / n) as f32
        } else {
            // Perto dos limites de `f32` a conta rápida perde precisão ou estoura:
            // quem decide é a lenta.
            f32::NAN
        }
    }
}

fn norm(v: impl Iterator<Item = f64>) -> f64 {
    v.map(|x| x * x).sum::<f64>().sqrt()
}

fn from_bf16(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

fn square(a: f32, b: f32) -> f32 {
    (a - b) * (a - b)
}

/// Uma função para cada tipo e medida: dentro de uma grande, o compilador junta só
/// dois números por instrução, e a varredura leva o dobro.
#[inline(never)]
fn sum<T: Copy>(
    q: &[f32],
    v: &[T],
    load: impl Fn(T) -> f32 + Copy,
    term: impl Fn(f32, f32) -> f32 + Copy,
) -> f32 {
    let mut lanes = [0f32; LANES];
    let (qs, q_rest) = q.as_chunks::<LANES>();
    let (vs, v_rest) = v.as_chunks::<LANES>();
    for (a, b) in qs.iter().zip(vs) {
        for i in 0..LANES {
            lanes[i] += term(a[i], load(b[i]));
        }
    }
    for (lane, (&a, &b)) in lanes.iter_mut().zip(q_rest.iter().zip(v_rest)) {
        *lane += term(a, load(b));
    }
    let mut width = LANES / 2;
    while width > 0 {
        for i in 0..width {
            lanes[i] += lanes[i + width];
        }
        width /= 2;
    }
    lanes[0]
}

impl Data {
    /// Só os vetores de `rows`, na ordem dada.
    pub(crate) fn select(&self, rows: &[usize], dim: usize) -> Self {
        fn pick<T: Copy>(v: &[T], rows: &[usize], dim: usize) -> Vec<T> {
            rows.iter()
                .flat_map(|&r| &v[r * dim..][..dim])
                .copied()
                .collect()
        }
        match self {
            Self::Bf16(v) => Self::Bf16(pick(v, rows, dim)),
            Self::F16(v) => Self::F16(pick(v, rows, dim)),
            Self::F32(v) => Self::F32(pick(v, rows, dim)),
        }
    }
}
