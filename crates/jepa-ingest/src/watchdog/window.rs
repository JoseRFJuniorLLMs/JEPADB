//! O que se mede em uma janela.
//!
//! Por vetor, só contas de uma passada: soma, soma dos quadrados e norma. O posto
//! efetivo, que custa `d²` por vetor, sai de uma amostra, uma vez, no fim.

use crate::rng::SplitMix;
use jepa_catalog::algebra::{squared_singular_values, Mat};
use jepa_catalog::Metrics;

/// Junta passos e dá as medidas.
#[derive(Debug)]
pub struct Window {
    dim: usize,
    patches: usize,
    per_step: usize,
    capacity: usize,
    repeat_tolerance: f64,
    rng: SplitMix,

    steps: u64,
    vectors: u64,
    non_finite: u64,
    compared: u64,
    repeated: u64,
    /// O primeiro vetor: descontá-lo antes de somar evita perder casas quando
    /// todos são quase iguais e longe do zero.
    origin: Vec<f32>,
    sum: Vec<f64>,
    squares: Vec<f64>,
    norm: f64,
    norm_squared: f64,
    /// Variância entre os *patches* do passo e energia dele, somadas.
    inside: f64,
    inside_energy: f64,
    sample: Vec<f32>,
    /// O passo anterior, se o próximo é o seguinte a ele.
    previous: Option<(Vec<f32>, Vec<bool>)>,
}

impl Window {
    /// `per_step`: quantos *patches* de cada passo entram na amostra. Os do mesmo
    /// quadro se parecem, e muitos deles enganariam o posto.
    pub fn new(
        dim: usize,
        patches: usize,
        per_step: usize,
        capacity: usize,
        repeat_tolerance: f64,
        seed: u64,
    ) -> Self {
        Self {
            dim,
            patches,
            per_step: per_step.clamp(1, patches),
            capacity,
            repeat_tolerance,
            rng: SplitMix::new(seed),
            steps: 0,
            vectors: 0,
            non_finite: 0,
            compared: 0,
            repeated: 0,
            origin: Vec::new(),
            sum: vec![0.0; dim],
            squares: vec![0.0; dim],
            norm: 0.0,
            norm_squared: 0.0,
            inside: 0.0,
            inside_energy: 0.0,
            sample: Vec::new(),
            previous: None,
        }
    }

    /// Passos que enchem a amostra se nenhum repetir o anterior.
    pub fn steps_to_fill(&self) -> u64 {
        self.capacity.div_ceil(self.per_step) as u64
    }

    pub fn is_full(&self) -> bool {
        self.sampled() >= self.capacity
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn sampled(&self) -> usize {
        self.sample.len() / self.dim
    }

    /// Quanto os *patches* de um passo diferem entre si, em relação à energia.
    pub fn step_dispersion(&self) -> f64 {
        ratio(self.inside, self.inside_energy)
    }

    /// O próximo passo não é a continuação do anterior.
    pub fn cut(&mut self) {
        self.previous = None;
    }

    /// Vetores com NaN ou infinito, que a ingestão gravou como ausentes.
    pub fn add_non_finite(&mut self, n: u64) {
        self.non_finite += n;
    }

    /// Um passo: `patches × dim` números, linha por linha, e quais faltam.
    pub fn push(&mut self, z: Vec<f32>, absent: Vec<bool>) {
        assert_eq!(
            (z.len(), absent.len()),
            (self.patches * self.dim, self.patches)
        );
        let present: Vec<usize> = (0..self.patches).filter(|i| !absent[*i]).collect();
        if present.is_empty() {
            // Buraco de captura: não é passo, e o seguinte não tem com quem comparar.
            self.previous = None;
            return;
        }
        if self.origin.is_empty() {
            self.origin = z[present[0] * self.dim..][..self.dim].to_vec();
        }
        self.steps += 1;
        let mut mean = vec![0.0f64; self.dim];
        let mut spread = 0.0;
        let mut energy = 0.0;
        for &i in &present {
            let v = &z[i * self.dim..][..self.dim];
            let (mut e, mut s) = (0.0, 0.0);
            let acc = self.sum.iter_mut().zip(&mut self.squares).zip(&mut mean);
            for ((x, o), ((sum, squares), mean)) in v.iter().zip(&self.origin).zip(acc) {
                let (x, y) = (*x as f64, *x as f64 - *o as f64);
                *sum += y;
                *squares += y * y;
                *mean += y;
                e += x * x;
                s += y * y;
            }
            self.norm += e.sqrt();
            self.norm_squared += e;
            energy += e;
            spread += s;
        }
        let n = present.len() as f64;
        self.vectors += present.len() as u64;
        // A régua da mudança é a variedade dentro do passo, e não a norma: em
        // vetores longe do zero, qualquer mudança é pequena perto da norma.
        let mut scale = energy / n;
        if present.len() > 1 {
            let m: f64 = mean.iter().map(|m| (m / n) * (m / n)).sum();
            scale = (spread / n - m).max(0.0);
            self.inside += scale;
            self.inside_energy += energy / n;
        }
        if !self.repeats(&z, &absent, scale) {
            self.take_sample(&z, present);
        }
        self.previous = Some((z, absent));
    }

    /// Quase igual ao passo anterior, nos *patches* que os dois têm.
    fn repeats(&mut self, z: &[f32], absent: &[bool], scale: f64) -> bool {
        let Some((old, gone)) = &self.previous else {
            return false;
        };
        let (mut change, mut both) = (0.0, 0);
        for i in (0..self.patches).filter(|i| !absent[*i] && !gone[*i]) {
            let at = i * self.dim..(i + 1) * self.dim;
            both += 1;
            change += z[at.clone()]
                .iter()
                .zip(&old[at])
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum::<f64>();
        }
        self.compared += 1;
        let same = change <= self.repeat_tolerance.powi(2) * scale * both as f64;
        self.repeated += u64::from(same);
        same
    }

    fn take_sample(&mut self, z: &[f32], mut present: Vec<usize>) {
        let n = self
            .per_step
            .min(present.len())
            .min(self.capacity - self.sampled().min(self.capacity));
        for k in 0..n {
            let j = k + self.rng.below((present.len() - k) as u64) as usize;
            present.swap(k, j);
            let i = present[k];
            self.sample
                .extend_from_slice(&z[i * self.dim..][..self.dim]);
        }
    }

    /// As medidas. `min_samples`: com menos, o posto fica sem medir.
    pub fn metrics(&self, min_samples: usize) -> Metrics {
        let n = self.vectors.max(1) as f64;
        let mut deviation: Vec<f64> = self
            .sum
            .iter()
            .zip(&self.squares)
            .map(|(s, q)| (q / n - (s / n) * (s / n)).max(0.0).sqrt())
            .collect();
        let variance: f64 = deviation.iter().map(|s| s * s).sum();
        deviation.sort_by(f64::total_cmp);
        let at = |p: f64| deviation[((self.dim - 1) as f64 * p).round() as usize];
        let (norm_mean, energy) = (self.norm / n, self.norm_squared / n);
        Metrics {
            steps: self.steps,
            vectors: self.vectors,
            non_finite: self.non_finite,
            repeated: ratio(self.repeated as f64, self.compared as f64),
            norm_mean,
            norm_std: (energy - norm_mean * norm_mean).max(0.0).sqrt(),
            std_p5: at(0.05),
            std_p50: at(0.50),
            dispersion: ratio(variance, energy),
            step_dispersion: self.step_dispersion(),
            sampled: self.sampled() as u32,
            effective_rank: (self.sampled() >= min_samples.max(2))
                .then(|| effective_rank(self.dim, &self.sample)),
        }
    }

    /// Até `n` vetores da amostra, espalhados por ela.
    pub fn spread_sample(&self, n: usize) -> impl Iterator<Item = &[f32]> {
        let (have, dim) = (self.sampled(), self.dim);
        let n = n.min(have);
        (0..n).map(move |k| &self.sample[k * have / n * dim..][..dim])
    }
}

fn ratio(a: f64, b: f64) -> f64 {
    if b > 0.0 {
        a / b
    } else {
        0.0
    }
}

/// O posto efetivo de uma amostra de vetores de `dim` números:
///
/// ```text
/// exp( - soma_k p_k ln p_k ),  p_k = s_k / soma s,  s_k = raiz dos autovalores da covariância
/// ```
///
/// É a conta do RankMe, com duas diferenças que importam ao comparar: os dados são
/// centralizados, e o que se mede é a saída do *encoder*. Não muda se a base
/// gira nem se tudo é multiplicado por um número. Zero: todos os vetores iguais.
pub fn effective_rank(dim: usize, sample: &[f32]) -> f64 {
    let mut x = Mat::from_f32(sample.len() / dim, dim, sample);
    let energy: f64 = x.as_slice().iter().map(|v| v * v).sum();
    x.center();
    let values = squared_singular_values(&x);
    // Abaixo disto é arredondamento dos `f32` de entrada, e não espalhamento.
    let floor = energy * f32::EPSILON as f64 * f32::EPSILON as f64;
    if values.iter().sum::<f64>() <= floor {
        return 0.0;
    }
    let s: Vec<f64> = values.iter().map(|l| l.sqrt()).collect();
    let total: f64 = s.iter().sum();
    let entropy: f64 = s
        .iter()
        .map(|s| s / total)
        .filter(|p| *p > 0.0)
        .map(|p| -p * p.ln())
        .sum();
    entropy.exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gaussian(rng: &mut SplitMix, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.normal() as f32).collect()
    }

    #[test]
    fn posto_nao_muda_com_a_base_nem_com_a_escala() {
        let mut rng = SplitMix::new(1);
        let (d, n) = (24, 400);
        // Quatro direções fortes, e o resto fraco: como no caso S3 da SPEC-006.
        let x: Vec<f32> = gaussian(&mut rng, n * d)
            .iter()
            .enumerate()
            .map(|(i, v)| if i % d < 4 { *v } else { v * 0.05 })
            .collect();
        let q = jepa_catalog::algebra::orthogonal_factor(&Mat::from_f32(
            d,
            d,
            &gaussian(&mut rng, d * d),
        ));
        let turned: Vec<f32> = x
            .chunks_exact(d)
            .flat_map(|r| {
                (0..d)
                    .map(|j| (0..d).map(|i| r[i] as f64 * q.row(i)[j]).sum::<f64>() as f32 * 7.0)
                    .collect::<Vec<_>>()
            })
            .collect();
        let (a, b) = (effective_rank(d, &x), effective_rank(d, &turned));
        assert!((a - b).abs() < 1e-3, "{a} {b}");
        assert!(a > 4.0 && a < 12.0, "{a}");
        let full = effective_rank(d, &gaussian(&mut rng, 2000 * d));
        assert!(full > 0.98 * d as f64, "{full}");
        assert_eq!(effective_rank(d, &vec![0.3; 50 * d]), 0.0);
    }

    #[test]
    fn as_contas_de_uma_passada_batem_com_as_diretas() {
        let mut rng = SplitMix::new(2);
        let (dim, patches, steps) = (6, 5, 40);
        let mut w = Window::new(dim, patches, 2, 1000, 0.05, 9);
        let mut all: Vec<Vec<f64>> = Vec::new();
        let mut inside = (0.0, 0.0);
        for _ in 0..steps {
            let z: Vec<f32> = gaussian(&mut rng, dim * patches)
                .iter()
                .map(|v| 100.0 + v)
                .collect();
            let absent: Vec<bool> = (0..patches).map(|i| i == 3).collect();
            let rows: Vec<Vec<f64>> = z
                .chunks_exact(dim)
                .zip(&absent)
                .filter(|(_, a)| !**a)
                .map(|(r, _)| r.iter().map(|v| *v as f64).collect())
                .collect();
            inside.0 += variance(&rows);
            inside.1 += energy(&rows);
            all.extend(rows);
            w.push(z, absent);
        }
        let m = w.metrics(10);
        let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-6 * b.abs(), "{a} {b}");
        assert_eq!((m.steps, m.vectors, m.sampled), (40, 160, 80));
        close(m.dispersion, variance(&all) / energy(&all));
        close(m.step_dispersion, inside.0 / inside.1);
        close(
            m.norm_mean,
            all.iter()
                .map(|r| energy(std::slice::from_ref(r)).sqrt())
                .sum::<f64>()
                / 160.0,
        );
        assert!(m.effective_rank.unwrap() > 5.0);
        assert!(w.metrics(81).effective_rank.is_none());
    }

    fn energy(rows: &[Vec<f64>]) -> f64 {
        rows.iter().flatten().map(|v| v * v).sum::<f64>() / rows.len() as f64
    }
    fn variance(rows: &[Vec<f64>]) -> f64 {
        let n = rows.len() as f64;
        (0..rows[0].len())
            .map(|j| {
                let m = rows.iter().map(|r| r[j]).sum::<f64>() / n;
                rows.iter().map(|r| (r[j] - m).powi(2)).sum::<f64>() / n
            })
            .sum()
    }

    #[test]
    fn passo_repetido_nao_entra_na_amostra_e_buraco_nao_conta() {
        let mut rng = SplitMix::new(3);
        let (dim, patches) = (8, 4);
        let base = gaussian(&mut rng, dim * patches);
        let mut w = Window::new(dim, patches, 4, 100, 0.05, 1);
        for _ in 0..10 {
            let z = base.iter().map(|v| v + 0.01 * rng.normal() as f32);
            w.push(z.collect(), vec![false; patches]);
        }
        let m = w.metrics(1000);
        assert_eq!((m.repeated, m.sampled, m.steps), (1.0, 4, 10));
        // Um buraco corta a comparação: o passo depois dele é novidade.
        w.push(vec![0.0; dim * patches], vec![true; patches]);
        w.push(base.clone(), vec![false; patches]);
        let m = w.metrics(1000);
        assert_eq!((m.sampled, m.steps), (8, 11));
        assert!(
            m.step_dispersion > 0.3,
            "cena parada não perde o que há nela"
        );
    }
}
