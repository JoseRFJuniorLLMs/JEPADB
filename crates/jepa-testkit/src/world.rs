//! Um mundo inventado com resposta conhecida: passos latentes, ações, contatos
//! raros e uma "TV ruidosa" que ninguém consegue prever.
//!
//! Um agente anda num quadrado e empurra objetos. Quase sempre nada acontece; de
//! vez em quando ele encosta num objeto, e o que vem depois depende do tipo dele.
//! Um *encoder* congelado, sorteado uma vez, transforma a cena numa grade de
//! vetores. Como tudo é inventado, sabe-se de cada passo se houve contato, com que
//! tipo de objeto, e se a fonte tem ruído impossível de prever.
//!
//! Serve para conferir replay, vigia e busca contra uma resposta certa. **Não**
//! diz como um *encoder* de verdade se comporta.

use crate::rng::Rng;
use jepa_types::{Dtype, StepInput};

/// Números da ação: a velocidade pedida em cada eixo.
pub const ACTION_DIM: usize = 2;
const KINDS: usize = 4;
const OBJECTS: usize = 2;
const SPEED: f64 = 0.06;
const RADIUS: f64 = 0.09;
const SIGMA: f64 = 0.22;
const HIDDEN: usize = 48;
const NOISE: usize = 4;
/// Posição do agente, posição dos objetos por tipo, fundo e ruído.
const FEATURES: usize = 3 + 3 * KINDS + 2 + NOISE;

/// O que um objeto faz quando o agente encosta nele. O tipo se vê nos vetores,
/// então a consequência é previsível para quem já a viu o bastante.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Kind {
    /// Anda na direção do empurrão.
    Light = 0,
    /// Não sai do lugar; quem para é o agente.
    Heavy = 1,
    /// Escorrega de lado.
    Slider = 2,
    /// Salta longe. É o raro.
    Spring = 3,
}

const ALL_KINDS: [Kind; KINDS] = [Kind::Light, Kind::Heavy, Kind::Slider, Kind::Spring];

/// Como é o mundo.
#[derive(Debug, Clone, PartialEq)]
pub struct WorldSpec {
    /// Linhas e colunas de *patches*.
    pub grid: (u16, u16),
    /// Números em cada vetor.
    pub latent_dim: usize,
    pub trajectories: usize,
    /// Menor e maior número de passos; o tamanho é sorteado em escala logarítmica.
    pub steps: (usize, usize),
    /// Em que fração das trajetórias o agente procura os objetos. Nas outras ele
    /// passeia. É o que controla quantos contatos há.
    pub seek: f64,
    /// Fração das trajetórias numa sala vazia, sem objeto nenhum. É o que torna o
    /// contato raro sem mudar como ele é.
    pub empty: f64,
    /// Fração das trajetórias cuja fonte tem a TV ruidosa.
    pub noisy: f64,
    /// Fração da grade que a TV ocupa nessas fontes.
    pub noisy_patches: f64,
    /// Chance de cada tipo de objeto, na ordem de [`Kind`].
    pub kinds: [f64; KINDS],
    /// Com mais de 1, o acervo cresce em etapas, e a etapa `s` só tem os tipos de
    /// 0 a `s`: o mundo muda enquanto se grava.
    pub stages: usize,
}

impl Default for WorldSpec {
    fn default() -> Self {
        Self {
            grid: (4, 4),
            latent_dim: 16,
            trajectories: 400,
            steps: (16, 128),
            seek: 0.15,
            empty: 0.0,
            noisy: 0.10,
            noisy_patches: 0.25,
            kinds: [0.45, 0.35, 0.15, 0.05],
            stages: 1,
        }
    }
}

/// O que se sabe de um passo por ter inventado o mundo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Truth {
    /// O agente encostou neste tipo de objeto ao **chegar** a este passo.
    pub contact: Option<Kind>,
    /// A fonte tem a TV ruidosa.
    pub noisy: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WorldStep {
    pub ts_capture_us: i64,
    /// `patches × latent_dim` números, linha por linha da grade.
    pub latents: Vec<f32>,
    /// A ação que trouxe a este passo; `None` no primeiro.
    pub action_in: Option<[f32; ACTION_DIM]>,
    pub truth: Truth,
}

impl WorldStep {
    /// O passo como o cliente o mandaria.
    pub fn to_input(&self, dtype: Dtype) -> StepInput {
        StepInput {
            ts_capture_us: self.ts_capture_us,
            patches: to_bytes(&self.latents, dtype),
            action_in: self.action_in.map(Vec::from),
            ..StepInput::default()
        }
    }
}

/// Números em `f32` para os bytes de um `dtype`, arredondando ao par mais próximo.
pub fn to_bytes(v: &[f32], dtype: Dtype) -> Vec<u8> {
    match dtype {
        Dtype::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Dtype::F16 => v
            .iter()
            .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
            .collect(),
        Dtype::Bf16 => v
            .iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
            .collect(),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WorldTrajectory {
    pub index: usize,
    pub stage: usize,
    pub steps: Vec<WorldStep>,
}

/// O mundo de uma semente. Cada trajetória sai só da semente e do seu número, e
/// por isso pode ser gerada em qualquer ordem e em paralelo.
#[derive(Debug, Clone)]
pub struct World {
    pub spec: WorldSpec,
    seed: u64,
    encoder: Encoder,
}

type P2 = [f64; 2];

fn clamp(p: P2) -> P2 {
    p.map(|x| x.clamp(0.0, 1.0))
}

struct Scene {
    agent: P2,
    objects: Vec<(P2, Kind)>,
}

impl Scene {
    /// Um passo da física. Devolve o tipo do objeto tocado, se houve toque.
    fn advance(&mut self, a: P2) -> Option<Kind> {
        let goal = clamp([self.agent[0] + SPEED * a[0], self.agent[1] + SPEED * a[1]]);
        self.agent = goal;
        let mut touched = None;
        for (q, kind) in &mut self.objects {
            let d = [q[0] - goal[0], q[1] - goal[1]];
            let dist = d[0].hypot(d[1]);
            if dist >= RADIUS {
                continue;
            }
            let n = if dist > 1e-9 {
                [d[0] / dist, d[1] / dist]
            } else {
                [1.0, 0.0]
            };
            let push = RADIUS - dist;
            match kind {
                Kind::Light => *q = clamp([q[0] + n[0] * push, q[1] + n[1] * push]),
                Kind::Heavy => {
                    self.agent = clamp([self.agent[0] - n[0] * push, self.agent[1] - n[1] * push]);
                }
                Kind::Slider => *q = clamp([q[0] - n[1] * 0.15, q[1] + n[0] * 0.15]),
                Kind::Spring => *q = clamp([q[0] + n[0] * 0.35, q[1] + n[1] * 0.35]),
            }
            touched = touched.max(Some(*kind));
        }
        touched
    }
}

/// Rede sorteada e congelada: característica → `tanh` → vetor, igual para todos os
/// *patches*, mais um vetor da posição, e normalização por vetor.
#[derive(Debug, Clone)]
struct Encoder {
    centers: Vec<P2>,
    dim: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    pos: Vec<f32>,
}

impl Encoder {
    fn new(spec: &WorldSpec, rng: &mut Rng) -> Self {
        let (rows, cols) = (spec.grid.0 as usize, spec.grid.1 as usize);
        let centers = (0..rows * cols)
            .map(|i| {
                [
                    ((i % cols) as f64 + 0.5) / cols as f64,
                    ((i / cols) as f64 + 0.5) / rows as f64,
                ]
            })
            .collect();
        let mut weights = |n: usize, sd: f64| -> Vec<f32> {
            (0..n).map(|_| (rng.normal() * sd) as f32).collect()
        };
        let dim = spec.latent_dim;
        Self {
            centers,
            dim,
            w1: weights(HIDDEN * FEATURES, 0.9),
            b1: weights(HIDDEN, 0.5),
            w2: weights(dim * HIDDEN, 1.0 / (HIDDEN as f64).sqrt()),
            pos: weights(dim * rows * cols, 0.3),
        }
    }

    fn encode(&self, scene: &Scene, background: [f32; 2], tv: usize, rng: &mut Rng) -> Vec<f32> {
        let mut out = vec![0f32; self.centers.len() * self.dim];
        for (i, (c, z)) in self
            .centers
            .iter()
            .zip(out.chunks_mut(self.dim))
            .enumerate()
        {
            let mut f = [0f32; FEATURES];
            let bump = |p: P2, f: &mut [f32]| {
                let d = [(p[0] - c[0]) / SIGMA, (p[1] - c[1]) / SIGMA];
                let g = (-0.5 * (d[0] * d[0] + d[1] * d[1])).exp();
                f[0] += g as f32;
                f[1] += (g * d[0]) as f32;
                f[2] += (g * d[1]) as f32;
            };
            bump(scene.agent, &mut f[..3]);
            for (q, kind) in &scene.objects {
                let at = 3 + 3 * *kind as usize;
                bump(*q, &mut f[at..at + 3]);
            }
            f[3 + 3 * KINDS..][..2].copy_from_slice(&background);
            if i < tv {
                for x in &mut f[FEATURES - NOISE..] {
                    *x = 1.5 * rng.normal() as f32;
                }
            }
            let mut h = [0f32; HIDDEN];
            for ((h, w), b) in h.iter_mut().zip(self.w1.chunks(FEATURES)).zip(&self.b1) {
                *h = (w.iter().zip(&f).map(|(w, f)| w * f).sum::<f32>() + b).tanh();
            }
            for ((z, w), p) in z
                .iter_mut()
                .zip(self.w2.chunks(HIDDEN))
                .zip(&self.pos[i * self.dim..])
            {
                *z = w.iter().zip(&h).map(|(w, h)| w * h).sum::<f32>() + p;
            }
            let mean = z.iter().sum::<f32>() / self.dim as f32;
            let var = z.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / self.dim as f32;
            let sd = (var + 1e-6).sqrt();
            z.iter_mut().for_each(|x| *x = (*x - mean) / sd);
        }
        out
    }
}

impl World {
    pub fn new(spec: WorldSpec, seed: u64) -> Self {
        let encoder = Encoder::new(&spec, &mut Rng::new(seed).fork());
        Self {
            spec,
            seed,
            encoder,
        }
    }

    pub fn patches(&self) -> usize {
        self.encoder.centers.len()
    }

    /// A trajetória de número `index`, de 0 a `spec.trajectories - 1`.
    pub fn trajectory(&self, index: usize) -> WorldTrajectory {
        let s = &self.spec;
        let mut r = Rng::new(self.seed ^ (index as u64 + 1).wrapping_mul(0xd1b5_4a32_d192_ed03));
        let (lo, hi) = (s.steps.0.max(1) as f64, s.steps.1.max(s.steps.0) as f64);
        let len = (lo * (hi / lo).powf(r.unit())).round() as usize;
        let stage = if s.stages > 1 {
            index * s.stages / s.trajectories.max(1)
        } else {
            KINDS
        };
        let weights: [f64; KINDS] =
            std::array::from_fn(|k| if k <= stage { s.kinds[k] } else { 0.0 });
        let total: f64 = weights.iter().sum();
        let kind = |r: &mut Rng| {
            let mut x = r.unit() * total;
            for (k, w) in ALL_KINDS.iter().zip(weights) {
                if x < w {
                    return *k;
                }
                x -= w;
            }
            Kind::Light
        };
        let place = |r: &mut Rng| [r.uniform(0.1, 0.9), r.uniform(0.1, 0.9)];
        let mut scene = Scene {
            agent: place(&mut r),
            objects: (0..OBJECTS)
                .map(|_| (place(&mut r), kind(&mut r)))
                .collect(),
        };
        if r.chance(s.empty) {
            scene.objects.clear();
        }
        let seeks = r.chance(s.seek) && !scene.objects.is_empty();
        let noisy = r.chance(s.noisy);
        let tv = if noisy {
            (self.patches() as f64 * s.noisy_patches).ceil() as usize
        } else {
            0
        };
        let background = [r.normal() as f32, r.normal() as f32];
        let mut noise = r.fork();
        let mut ts = 1_798_761_600_000_000 + index as i64 * 3_600_000_000;
        let (mut heading, mut target) = (r.uniform(0.0, std::f64::consts::TAU), 0);
        let mut steps = Vec::with_capacity(len);
        let mut arrived = (None, None);
        // Depois de tocar num objeto, quem procura passeia um pouco antes de
        // voltar: senão o agente ficaria colado nele.
        let mut rest = 0u32;
        for _ in 0..len {
            steps.push(WorldStep {
                ts_capture_us: ts,
                latents: self.encoder.encode(&scene, background, tv, &mut noise),
                action_in: arrived.0,
                truth: Truth {
                    contact: arrived.1,
                    noisy,
                },
            });
            ts += 100_000;
            heading += 0.35 * r.normal();
            let speed = r.uniform(0.4, 1.0);
            let mut a = [heading.cos() * speed, heading.sin() * speed];
            if arrived.1.is_some() {
                rest = r.between(4, 16) as u32;
                target = r.index(OBJECTS);
            }
            rest = rest.saturating_sub(1);
            if seeks && rest == 0 {
                let q = scene.objects[target].0;
                let d = [q[0] - scene.agent[0], q[1] - scene.agent[1]];
                let n = d[0].hypot(d[1]).max(1e-9);
                a = [0.8 * d[0] / n + 0.3 * a[0], 0.8 * d[1] / n + 0.3 * a[1]];
            }
            // Bateu na parede: dá meia-volta.
            if (0..2).any(|k| !(0.02..=0.98).contains(&(scene.agent[k] + SPEED * a[k]))) {
                heading += std::f64::consts::PI;
            }
            let action = a.map(|x| x as f32);
            // A física usa o número que foi gravado, e não outro mais preciso.
            arrived = (Some(action), scene.advance(action.map(f64::from)));
        }
        WorldTrajectory {
            index,
            stage: if s.stages > 1 { stage } else { 0 },
            steps,
        }
    }

    /// Todas as trajetórias, em ordem, geradas em paralelo.
    pub fn all(&self) -> Vec<WorldTrajectory> {
        let n = self.spec.trajectories;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut out: Vec<Option<WorldTrajectory>> = (0..n).map(|_| None).collect();
        let chunk = n.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (c, part) in out.chunks_mut(chunk).enumerate() {
                s.spawn(move || {
                    for (i, t) in part.iter_mut().enumerate() {
                        *t = Some(self.trajectory(c * chunk + i));
                    }
                });
            }
        });
        out.into_iter().flatten().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world(spec: WorldSpec) -> Vec<WorldTrajectory> {
        World::new(spec, 11).all()
    }

    #[test]
    fn mesma_semente_mesmo_mundo_em_qualquer_ordem() {
        let w = World::new(
            WorldSpec {
                trajectories: 9,
                ..WorldSpec::default()
            },
            3,
        );
        let all = w.all();
        assert_eq!(all.len(), 9);
        assert!((0..9).rev().all(|i| w.trajectory(i) == all[i]));
        assert_ne!(World::new(w.spec.clone(), 4).trajectory(0), all[0]);
    }

    #[test]
    fn formas_acoes_e_vetores() {
        let all = world(WorldSpec {
            trajectories: 20,
            ..WorldSpec::default()
        });
        for t in &all {
            assert!((16..=128).contains(&t.steps.len()));
            for (i, s) in t.steps.iter().enumerate() {
                assert_eq!(s.latents.len(), 16 * 16);
                assert_eq!(s.action_in.is_some(), i > 0);
                assert!(s.latents.iter().all(|x| x.is_finite()));
                for z in s.latents.chunks(16) {
                    let m = z.iter().sum::<f32>() / 16.0;
                    let v = z.iter().map(|x| (x - m).powi(2)).sum::<f32>() / 16.0;
                    assert!(
                        m.abs() < 1e-4 && (v - 1.0).abs() < 1e-2,
                        "média {m}, variância {v}"
                    );
                }
            }
        }
        let s = &all[0].steps[1];
        assert_eq!(s.to_input(Dtype::F16).patches.len(), 512);
        assert_eq!(
            s.to_input(Dtype::F32).patches[..4],
            s.latents[0].to_le_bytes()
        );
    }

    /// O que o experimento precisa do mundo: contato raro e bem maior que um passo
    /// comum, e ruído que fica só nas fontes marcadas e nos *patches* da TV.
    #[test]
    fn contato_e_raro_e_o_ruido_fica_no_lugar() {
        let all = world(WorldSpec {
            trajectories: 200,
            ..WorldSpec::default()
        });
        let steps: usize = all.iter().map(|t| t.steps.len()).sum();
        let count = |f: &dyn Fn(&Truth) -> bool| {
            all.iter()
                .flat_map(|t| &t.steps)
                .filter(|s| f(&s.truth))
                .count() as f64
                / steps as f64
        };
        let contact = count(&|t| t.contact.is_some());
        assert!((0.02..0.15).contains(&contact), "contatos: {contact}");
        assert!(count(&|t| t.contact == Some(Kind::Spring)) < contact / 3.0);
        assert!((0.05..0.16).contains(&count(&|t| t.noisy)));

        let change = |a: &WorldStep, b: &WorldStep, p: std::ops::Range<usize>| {
            let d =
                |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| (x - y).powi(2)).sum::<f32>();
            d(
                &a.latents[p.start * 16..p.end * 16],
                &b.latents[p.start * 16..p.end * 16],
            ) / (p.len() * 16) as f32
        };
        let (mut tv, mut rest) = ((0.0, 0), (0.0, 0));
        for t in all.iter().filter(|t| t.steps[0].truth.noisy) {
            for w in t.steps.windows(2) {
                tv = (tv.0 + change(&w[0], &w[1], 0..4), tv.1 + 1);
                rest = (rest.0 + change(&w[0], &w[1], 4..16), rest.1 + 1);
            }
        }
        let (tv, rest) = (tv.0 / tv.1 as f32, rest.0 / rest.1 as f32);
        assert!(tv > 0.5 && tv > 5.0 * rest, "TV {tv}, resto {rest}");
    }

    #[test]
    fn em_etapas_os_tipos_aparecem_aos_poucos() {
        let all = world(WorldSpec {
            stages: 4,
            seek: 1.0,
            trajectories: 80,
            ..WorldSpec::default()
        });
        for t in &all {
            assert_eq!(t.stage, t.index * 4 / 80);
            let worst = t.steps.iter().filter_map(|s| s.truth.contact).max();
            assert!(worst.is_none_or(|k| k as usize <= t.stage));
        }
    }
}
