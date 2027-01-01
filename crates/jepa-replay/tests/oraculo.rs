//! Confere a tabela contra um modelo lento e óbvio, com entradas sorteadas.

mod comum;

use comum::*;
use jepa_replay::*;
use jepa_types::{Error, Lsn, Result, TrajectoryId};
use std::collections::{BTreeMap, BTreeSet};

/// O que o modelo óbvio sabe de cada passo utilizável.
struct Step {
    source: SourceId,
    lsn: Lsn,
}

struct Case {
    policy: ReplayPolicy,
    segments: Vec<SegmentInput>,
    signals: Vec<Owned>,
    anchors: Vec<AnchorRange>,
}

struct Owned {
    trajectory: TrajectoryId,
    first_step: u32,
    surprise: Vec<f32>,
    uncertainty: Option<Vec<f32>>,
    gain: Option<Vec<f32>>,
}

fn random_case(g: &mut Rng) -> Case {
    let mut lsn = 0;
    let mut segments = Vec::new();
    let mut signals = Vec::new();
    let mut anchors = Vec::new();
    for t in 0..g.range(1, 7) {
        let source = SourceId(g.range(0, 3) as u32);
        let imagined = g.chance(0.1);
        let mut step = g.range(0, 5) as u32;
        let first = step;
        for _ in 0..g.range(1, 6) {
            if g.chance(0.2) {
                step += g.range(1, 4) as u32;
            }
            let count = g.range(0, 14) as u32;
            lsn += g.range(0, 3);
            segments.push(SegmentInput {
                space: SPACE,
                trajectory: TrajectoryId(t),
                source,
                first_step: step,
                step_count: count,
                born_lsn: Lsn(lsn),
                eligible: g.chance(0.85),
                imagined,
                has_media: g.chance(0.8),
                missing_steps: (step..step + count).filter(|_| g.chance(0.04)).collect(),
            });
            step += count;
        }
        for _ in 0..g.range(0, 4) {
            let n = g.range(0, 20) as usize;
            let noise = |g: &mut Rng| (0..n).map(|_| g.unit() as f32 * 3.0).collect::<Vec<_>>();
            signals.push(Owned {
                trajectory: TrajectoryId(t),
                first_step: first + g.range(0, 20) as u32,
                surprise: noise(g),
                uncertainty: g.chance(0.8).then(|| noise(g)),
                gain: g
                    .chance(0.8)
                    .then(|| noise(g).iter().map(|v| v - 1.0).collect()),
            });
        }
        // Faixas que se cruzam, para uma janela não contar duas vezes.
        for _ in 0..[0, 0, 1, 3][g.range(0, 4) as usize] {
            anchors.push(AnchorRange {
                trajectory: TrajectoryId(t),
                first_step: first + g.range(0, 10) as u32,
                step_count: g.range(0, 15) as u32,
            });
        }
    }
    // A ordem de chegada dos trechos não pode importar.
    g.shuffle(&mut segments);

    let window_len = g.range(1, 5) as u32;
    let mut mix = [0u32; 5];
    for _ in 0..10 {
        mix[g.range(0, 5) as usize] += SHARE_TOTAL / 10;
    }
    if mix[0] + mix[3] + mix[4] == 0 {
        mix[0] = mix[1] + mix[2];
        mix[1] = 0;
        mix[2] = 0;
    }
    let policy = ReplayPolicy {
        mix: Mix {
            priority: mix[0],
            recent: mix[1],
            anchors: mix[2],
            uniform: mix[3],
            trajectory: mix[4],
        },
        rule: [
            PriorityRule::Surprise,
            PriorityRule::SurpriseTimesUncertainty,
            PriorityRule::SurpriseTimesGain,
        ][g.range(0, 3) as usize],
        omega: g.unit() * 1.5,
        floor: 0.001 + g.unit() * 0.1,
        clip_quantile: 0.5 + g.unit() * 0.5,
        source_boost: 1.0 + g.unit() * 3.0,
        recent_windows: g.range(1, 40),
        target: [Target::Window, Target::Trajectory][g.range(0, 2) as usize],
        include_imagined: g.chance(0.5),
        delivery: [Delivery::Latents, Delivery::MediaOnly][g.range(0, 2) as usize],
        ..ReplayPolicy::jepadb(window_len, g.range(0, u64::from(window_len)) as u32)
    };
    Case {
        policy,
        segments,
        signals,
        anchors,
    }
}

/// Janelas e probabilidades, direto da definição da SPEC-007.
fn obvious(c: &Case) -> BTreeMap<WindowRef, f64> {
    let p = &c.policy;
    let mut steps: BTreeMap<(TrajectoryId, u32), Step> = BTreeMap::new();
    for s in &c.segments {
        let media = p.delivery == Delivery::Latents || s.has_media;
        if s.eligible && media && (!s.imagined || p.include_imagined) {
            for t in s.first_step..s.first_step + s.step_count {
                if !s.missing_steps.contains(&t) {
                    let step = Step {
                        source: s.source,
                        lsn: s.born_lsn,
                    };
                    steps.insert((s.trajectory, t), step);
                }
            }
        }
    }
    let windows: Vec<WindowRef> = steps
        .keys()
        .filter(|(t, s)| (0..p.window_len).all(|k| steps.contains_key(&(*t, s + k))))
        .map(|&(trajectory, first_step)| WindowRef {
            trajectory,
            first_step,
        })
        .collect();
    if windows.is_empty() {
        return BTreeMap::new();
    }
    let n = windows.len() as f64;

    // Sinal de cada passo, com o bloco posterior valendo sobre o anterior.
    let mut value: BTreeMap<(TrajectoryId, u32), f64> = BTreeMap::new();
    for b in &c.signals {
        for (i, &s) in b.surprise.iter().enumerate() {
            let v = match p.rule {
                PriorityRule::Surprise => Some(s),
                PriorityRule::SurpriseTimesUncertainty => b.uncertainty.as_ref().map(|u| s * u[i]),
                PriorityRule::SurpriseTimesGain => b.gain.as_ref().map(|g| s * g[i].max(0.0)),
            };
            if let Some(v) = v {
                value.insert((b.trajectory, b.first_step + i as u32), f64::from(v));
            }
        }
    }
    let raw: Vec<Option<f64>> = windows
        .iter()
        .map(|w| {
            let v: Vec<f64> = (p.context_len..p.window_len)
                .filter_map(|k| value.get(&(w.trajectory, w.first_step + k)).copied())
                .collect();
            (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
        })
        .collect();
    let mut known: Vec<f64> = raw.iter().flatten().copied().collect();
    known.sort_by(f64::total_cmp);
    let mut priority: Vec<f64> = if known.is_empty() {
        vec![1.0; windows.len()]
    } else {
        let rank = ((p.clip_quantile * known.len() as f64).ceil() as usize).clamp(1, known.len());
        let ceiling = known[rank - 1];
        let f = |v: f64| {
            let x = if ceiling > 0.0 {
                (v / ceiling).min(1.0)
            } else {
                0.0
            };
            (x + p.floor).powf(p.omega)
        };
        let mean = known.iter().map(|&v| f(v)).sum::<f64>() / known.len() as f64;
        raw.iter().map(|v| v.map_or(mean, f)).collect()
    };

    // Teto por fonte: corta até ninguém passar.
    let source = |w: &WindowRef| steps[&(w.trajectory, w.first_step)].source;
    for _ in 0..100_000 {
        let total: f64 = priority.iter().sum();
        let mut mass: BTreeMap<SourceId, (f64, f64)> = BTreeMap::new();
        for (w, v) in windows.iter().zip(&priority) {
            let m = mass.entry(source(w)).or_default();
            m.0 += v;
            m.1 += 1.0;
        }
        let scale: BTreeMap<SourceId, f64> = mass
            .into_iter()
            .map(|(s, (m, count))| (s, (p.source_boost * count / n * total / m).min(1.0)))
            .collect();
        for (w, v) in windows.iter().zip(&mut priority) {
            *v *= scale[&source(w)];
        }
        if scale.values().all(|f| *f > 1.0 - 1e-14) {
            break;
        }
    }
    let total: f64 = priority.iter().sum();

    // Recentes: o maior LSN que ainda reúne o número pedido.
    let lsn = |w: &WindowRef| {
        (w.first_step..w.first_step + p.window_len)
            .map(|s| steps[&(w.trajectory, s)].lsn)
            .max()
            .unwrap()
    };
    let levels: BTreeSet<Lsn> = windows.iter().map(lsn).collect();
    let count_from = |l: Lsn| windows.iter().filter(|w| lsn(w) >= l).count() as u64;
    let threshold = levels
        .iter()
        .rev()
        .find(|l| count_from(**l) >= p.recent_windows)
        .copied()
        .unwrap_or(Lsn(0));
    let recent = count_from(threshold) as f64;

    let anchored = |w: &WindowRef| {
        c.anchors.iter().any(|a| {
            a.trajectory == w.trajectory
                && a.first_step <= w.first_step
                && w.first_step + p.window_len <= a.first_step + a.step_count
        })
    };
    let anchors = windows.iter().filter(|w| anchored(w)).count() as f64;
    let per_trajectory = |t: TrajectoryId| windows.iter().filter(|w| w.trajectory == t).count();
    let trajectories: BTreeSet<_> = windows.iter().map(|w| w.trajectory).collect();

    let share = |ppm: u32| f64::from(ppm) / f64::from(SHARE_TOTAL);
    windows
        .iter()
        .zip(&priority)
        .map(|(w, v)| {
            let mut q = share(p.mix.priority) * v / total;
            if lsn(w) >= threshold {
                q += share(p.mix.recent) / recent;
            }
            if anchors == 0.0 {
                q += share(p.mix.anchors) / n;
            } else if anchored(w) {
                q += share(p.mix.anchors) / anchors;
            }
            q += share(p.mix.uniform) / n;
            q += share(p.mix.trajectory)
                / (trajectories.len() * per_trajectory(w.trajectory)) as f64;
            (*w, q)
        })
        .collect()
}

fn build(c: &Case) -> Result<ReplayTable> {
    let blocks: Vec<SignalBlock<'_>> = c
        .signals
        .iter()
        .map(|o| SignalBlock {
            trajectory: o.trajectory,
            first_step: o.first_step,
            surprise: &o.surprise,
            uncertainty: o.uncertainty.as_deref(),
            gain: o.gain.as_deref(),
        })
        .collect();
    let signals = Signals {
        key: &KEY,
        blocks: &blocks,
    };
    ReplayTable::build(
        SPACE,
        Lsn(99),
        c.policy,
        &c.segments,
        Some(signals),
        &c.anchors,
    )
}

/// Janelas, chance de cada parte da mistura e teto por fonte.
#[test]
fn jepa_0007_r1_r2_r3_r8_a_tabela_bate_com_o_modelo_obvio() {
    let mut g = Rng(20270101);
    let (mut full, mut empty) = (0, 0);
    for round in 0..600 {
        let c = random_case(&mut g);
        let expected = obvious(&c);
        let table = match build(&c) {
            Ok(t) => t,
            Err(Error::NotFound(_)) => {
                assert!(expected.is_empty(), "rodada {round}");
                empty += 1;
                continue;
            }
            Err(e) => panic!("rodada {round}: {e}"),
        };
        full += 1;
        assert_eq!(table.windows(), expected.len() as u64, "rodada {round}");
        let (mut sum, mut corrected, mut bound) = (0.0, 0.0, 0.0f64);
        for (i, (w, q)) in expected.iter().enumerate() {
            let i = i as u64;
            assert_eq!(table.window(i), Some(*w), "rodada {round}");
            assert_eq!(table.index_of(*w), Some(i));
            let got = table.probability(i);
            assert!(got > 0.0);
            // Os pesos inteiros arredondam a prioridade; a folga é desse arredondamento.
            assert!(
                (got - q).abs() <= 1e-6 * q,
                "rodada {round}, {w:?}: {got} contra {q}, {:?}",
                c.policy
            );
            sum += got;
            let (weight, cut) = table.weight(i);
            assert!(!cut);
            corrected += got * weight;
            bound = bound.max(weight);
        }
        assert!((sum - 1.0).abs() < 1e-12, "as chances somam {sum}");
        assert!((corrected - 1.0).abs() < 1e-12);
        assert!(bound <= table.weight_bound() * (1.0 + 1e-12));
        assert_eq!(table.window(table.windows()), None);

        // Todo passo que entrou foi contado em algum lugar.
        let r = table.report();
        let input: u64 = c.segments.iter().map(|s| u64::from(s.step_count)).sum();
        let out = r.steps_not_eligible
            + r.steps_imagined
            + r.steps_without_media
            + r.steps_missing
            + r.steps_too_short;
        let used: BTreeSet<_> = expected
            .keys()
            .flat_map(|w| (0..c.policy.window_len).map(|k| (w.trajectory, w.first_step + k)))
            .collect();
        assert_eq!(input, out + used.len() as u64, "rodada {round}");
    }
    assert!(full > 400 && empty > 5, "{full} cheias, {empty} vazias");
}

/// O que sai do sorteio segue a probabilidade anunciada.
#[test]
fn jepa_0007_r2_o_sorteio_segue_a_probabilidade_anunciada() {
    let mut g = Rng(77);
    let mut tested = 0;
    while tested < 10 {
        let c = random_case(&mut g);
        let Ok(table) = build(&c) else { continue };
        if table.windows() < 10 {
            continue;
        }
        tested += 1;
        // Lote ímpar e pequeno, onde a divisão entre as partes mais arredonda.
        let (batches, size) = (8_000u64, 5u32);
        let mut seen = vec![0u64; table.windows() as usize];
        for b in 0..batches {
            for d in table.draw(Seed::from(3), b, size).unwrap().draws {
                let i = table.index_of(d.window).unwrap();
                assert_eq!(d.probability, table.probability(i));
                seen[i as usize] += 1;
            }
        }
        let n = (batches * u64::from(size)) as f64;
        for (i, &k) in seen.iter().enumerate() {
            let q = table.probability(i as u64);
            // Estratos só diminuem a variação, então a binomial é um limite seguro.
            let sd = (n * q * (1.0 - q)).sqrt();
            assert!(
                (k as f64 - n * q).abs() < 5.5 * sd + 1.0,
                "janela {i}: saiu {k}, esperado {}, {:?}",
                n * q,
                c.policy
            );
        }
    }
}
