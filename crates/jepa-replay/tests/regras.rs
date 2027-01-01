//! Uma regra da SPEC-007 por teste.

mod comum;

use comum::*;
use jepa_replay::*;
use jepa_types::{BundleId, EpochId, Lsn, TrajectoryId};

const N: u32 = 10_000;

/// Dez fontes, uma trajetória de mil passos cada, e sinais ligados ao passo.
fn world(policy: ReplayPolicy, anchors: &[AnchorRange]) -> (ReplayTable, Vec<f64>) {
    let mut g = Rng(4);
    let segments: Vec<_> = (0..10).map(|t| segment(t, t, 0, 1000, t + 1)).collect();
    // A grandeza que se quer estimar cresce com a prioridade: o pior caso para o viés.
    let value: Vec<f64> = (0..N)
        .map(|_| -(1.0 - g.unit()).ln() - (1.0 - g.unit()).ln())
        .collect();
    let signal: Vec<f32> = value.iter().map(|&v| v as f32).collect();
    let ones = vec![1.0f32; 1000];
    let blocks: Vec<_> = (0..10usize)
        .map(|t| SignalBlock {
            trajectory: TrajectoryId(t as u64),
            first_step: 0,
            surprise: &signal[t * 1000..][..1000],
            uncertainty: Some(&ones),
            gain: None,
        })
        .collect();
    let signals = Signals {
        key: &KEY,
        blocks: &blocks,
    };
    let table =
        ReplayTable::build(SPACE, Lsn(10), policy, &segments, Some(signals), anchors).unwrap();
    (table, value)
}

fn policy() -> ReplayPolicy {
    ReplayPolicy {
        recent_windows: 2000,
        ..ReplayPolicy::jepadb(1, 0)
    }
}

fn mean(v: impl Iterator<Item = f64>) -> (f64, f64) {
    let (mut n, mut m, mut s) = (0.0, 0.0, 0.0);
    for x in v {
        n += 1.0;
        let d: f64 = x - m;
        m += d / n;
        s += d * (x - m);
    }
    (m, (s / (n - 1.0) / n).sqrt())
}

/// Com a fórmula fechada não há acaso: a média corrigida é a média do acervo.
#[test]
fn jepa_0007_r4_o_peso_tira_todo_o_vies() {
    let (table, value) = world(policy(), &[]);
    let truth = value.iter().sum::<f64>() / f64::from(N);
    let expected = |with_weight: bool| -> f64 {
        (0..u64::from(N))
            .map(|i| {
                let w = if with_weight { table.weight(i).0 } else { 1.0 };
                table.probability(i) * w * value[i as usize]
            })
            .sum()
    };
    assert!((expected(true) / truth - 1.0).abs() < 1e-12);
    // Sem o peso o viés é grande, então o teste acima mede alguma coisa.
    assert!(
        expected(false) / truth > 1.05,
        "{}",
        expected(false) / truth
    );
}

#[test]
fn jepa_0007_r4_a_media_dos_lotes_confirma() {
    let (table, value) = world(policy(), &[]);
    let truth = value.iter().sum::<f64>() / f64::from(N);
    for size in [1, 7, 64] {
        let (m, error) = mean((0..4000).map(|b| {
            let batch = table.draw(Seed::from(1), b, size).unwrap();
            assert_eq!((batch.draws.len(), batch.clipped), (size as usize, 0));
            let sum: f64 = batch
                .draws
                .iter()
                .map(|d| d.weight * value[table.index_of(d.window).unwrap() as usize])
                .sum();
            sum / f64::from(size)
        }));
        assert!(
            (m - truth).abs() < 4.0 * error,
            "lote de {size}: {m} contra {truth}, erro {error}"
        );
        assert!(error < 0.05 * truth);
    }
}

/// Sem âncoras indicadas, 20 % saem de todo o acervo: nenhum peso passa de 5.
#[test]
fn jepa_0007_r4_o_peso_tem_teto_e_o_corte_aparece() {
    let (table, _) = world(policy(), &[]);
    assert!(table.weight_bound() <= 5.0);
    let largest = (0..u64::from(N))
        .map(|i| table.weight(i).0)
        .fold(0.0, f64::max);
    assert!(
        largest <= table.weight_bound() * (1.0 + 1e-12) && largest > 2.0,
        "{largest}"
    );

    let cut = ReplayPolicy {
        max_weight: Some(1.5),
        ..policy()
    };
    let (table, _) = world(cut, &[]);
    assert_eq!(table.weight_bound(), 1.5);
    let batch = table.draw(Seed::from(1), 0, 256).unwrap();
    let at_limit = batch.draws.iter().filter(|d| d.weight == 1.5).count();
    assert!(batch.clipped > 0);
    assert_eq!(batch.clipped as usize, at_limit);

    let (table, _) = world(policy().without_weight(), &[]);
    assert_eq!(table.weight_bound(), 1.0);
    assert!(table
        .draw(Seed::from(1), 0, 64)
        .unwrap()
        .draws
        .iter()
        .all(|d| d.weight == 1.0));
}

/// Valores guardados: se um deles mudar, treinos antigos deixam de se repetir.
#[test]
fn jepa_0007_r5_a_semente_repete_o_lote_para_sempre() {
    let segments = [segment(1, 1, 0, 50, 1), segment(2, 2, 10, 30, 2)];
    // Expoente 1 e valores exatos: nada aqui depende da biblioteca matemática.
    let policy = ReplayPolicy {
        omega: 1.0,
        floor: 0.5,
        recent_windows: 20,
        ..ReplayPolicy::jepadb(4, 1)
    };
    let surprise = [0.5f32, 1.0, 0.25, 2.0];
    let blocks = [SignalBlock {
        trajectory: TrajectoryId(1),
        first_step: 7,
        surprise: &surprise,
        uncertainty: Some(&[1.0, 0.5, 1.0, 1.0]),
        gain: None,
    }];
    let signals = Some(Signals {
        key: &KEY,
        blocks: &blocks,
    });
    let build =
        |s: &[SegmentInput]| ReplayTable::build(SPACE, Lsn(2), policy, s, signals, &[]).unwrap();
    let table = build(&segments);
    let id: String = table.id()[..8].iter().map(|b| format!("{b:02x}")).collect();
    let batch = table.draw(Seed::from(42), 3, 8).unwrap();
    let got: Vec<_> = batch
        .draws
        .iter()
        .map(|d| (d.window.trajectory.0, d.window.first_step))
        .collect();
    assert_eq!(id, "8e172cbcf77c2dd5");
    assert_eq!(
        got,
        [
            (2, 16),
            (1, 20),
            (2, 31),
            (1, 0),
            (2, 26),
            (1, 39),
            (1, 6),
            (2, 15)
        ]
    );

    // A ordem dos trechos e a ordem dos pedidos não mudam nada.
    let swapped = build(&[segments[1].clone(), segments[0].clone()]);
    assert_eq!(swapped.id(), table.id());
    swapped.draw(Seed::from(42), 9, 8).unwrap();
    assert_eq!(swapped.draw(Seed::from(42), 3, 8).unwrap(), batch);

    // Outro lote ou outra semente dão outro sorteio.
    assert_ne!(table.draw(Seed::from(42), 4, 8).unwrap().draws, batch.draws);
    assert_ne!(table.draw(Seed::from(43), 3, 8).unwrap().draws, batch.draws);
    // O log andou e nada disto mudou: é a mesma tabela.
    let later = ReplayTable::build(SPACE, Lsn(3), policy, &segments, signals, &[]).unwrap();
    assert_eq!(later.draw(Seed::from(42), 3, 8).unwrap(), batch);
    // Um passo a mais, e já é outra.
    let more = [segments[0].clone(), segment(2, 2, 10, 31, 2)];
    assert_ne!(build(&more).id(), table.id());
}

/// A "TV ruidosa": surpresa dez vezes maior, mas sem nada para aprender.
#[test]
fn jepa_0007_r6_ruido_puro_nao_domina() {
    let segments = [segment(1, 1, 0, 1000, 1), segment(2, 2, 0, 1000, 1)];
    let (high, low) = (vec![10.0f32; 1000], vec![1.0f32; 1000]);
    let (none, some) = (vec![0.0f32; 1000], vec![1.0f32; 1000]);
    let blocks = [
        SignalBlock {
            trajectory: TrajectoryId(1),
            first_step: 0,
            surprise: &high,
            uncertainty: Some(&none),
            gain: Some(&none),
        },
        SignalBlock {
            trajectory: TrajectoryId(2),
            first_step: 0,
            surprise: &low,
            uncertainty: Some(&some),
            gain: Some(&some),
        },
    ];
    let share_of_noise = |policy: ReplayPolicy| -> f64 {
        let signals = Signals {
            key: &KEY,
            blocks: &blocks,
        };
        let t = ReplayTable::build(SPACE, Lsn(1), policy, &segments, Some(signals), &[]).unwrap();
        (0..1000).map(|i| t.probability(i)).sum()
    };
    let priority_only = |rule| ReplayPolicy {
        rule,
        ..ReplayPolicy::surprise_only(1, 0)
    };
    assert!(share_of_noise(priority_only(PriorityRule::Surprise)) > 0.85);
    for rule in [
        PriorityRule::SurpriseTimesUncertainty,
        PriorityRule::SurpriseTimesGain,
    ] {
        assert!(share_of_noise(priority_only(rule)) < 0.02);
    }
}

/// Dado novo ainda sem sinal não some nem passa na frente.
#[test]
fn jepa_0007_r6_janela_sem_sinal_fica_na_media() {
    let segments = [segment(1, 1, 0, 4, 1), segment(2, 1, 0, 4, 1)];
    let policy = ReplayPolicy {
        clip_quantile: 1.0,
        ..ReplayPolicy::surprise_only(1, 0)
    };
    let surprise = [0.0f32, 1.0, 0.0, 1.0];
    let blocks = [SignalBlock {
        trajectory: TrajectoryId(1),
        first_step: 0,
        surprise: &surprise,
        uncertainty: None,
        gain: None,
    }];
    let signals = Signals {
        key: &KEY,
        blocks: &blocks,
    };
    let t = ReplayTable::build(SPACE, Lsn(1), policy, &segments, Some(signals), &[]).unwrap();
    assert_eq!(t.report().cold_windows, 4);
    for i in 4..8 {
        assert!((t.probability(i) - 1.0 / 8.0).abs() < 1e-8);
    }
    // A regra pede incerteza, e ninguém a mandou: nada é adivinhado.
    let needs_more = ReplayPolicy {
        rule: PriorityRule::SurpriseTimesUncertainty,
        ..policy
    };
    let t = ReplayTable::build(SPACE, Lsn(1), needs_more, &segments, Some(signals), &[]).unwrap();
    assert_eq!(t.report().cold_windows, 8);
}

/// Um sinal só tem sentido com o seu preditor, horizonte e máscara.
#[test]
fn jepa_0007_r7_a_chave_dos_sinais_faz_parte_da_identidade() {
    let segments = [segment(1, 1, 0, 4, 1)];
    let build = |key| {
        let signals = Signals { key, blocks: &[] };
        ReplayTable::build(SPACE, Lsn(1), policy(), &segments, Some(signals), &[])
            .unwrap()
            .id()
    };
    let other = SignalKey {
        bundle: BundleId(2),
        ..KEY
    };
    assert_ne!(build(&KEY), build(&other));
}

#[test]
fn jepa_0007_r8_uma_fonte_nao_toma_a_prioridade() {
    // A fonte 1 tem 10 % das janelas e surpresa mil vezes maior.
    let segments = [segment(1, 1, 0, 100, 1), segment(2, 2, 0, 900, 1)];
    let (high, low) = (vec![1000.0f32; 100], vec![1.0f32; 900]);
    let block = |t, surprise| SignalBlock {
        trajectory: TrajectoryId(t),
        first_step: 0,
        surprise,
        uncertainty: None,
        gain: None,
    };
    let blocks = [block(1, &high[..]), block(2, &low[..])];
    let share = |source_boost| -> (f64, u64) {
        let policy = ReplayPolicy {
            source_boost,
            floor: 1e-6,
            ..ReplayPolicy::surprise_only(1, 0)
        };
        let signals = Signals {
            key: &KEY,
            blocks: &blocks,
        };
        let t = ReplayTable::build(SPACE, Lsn(1), policy, &segments, Some(signals), &[]).unwrap();
        (
            (0..100).map(|i| t.probability(i)).sum(),
            t.report().sources_capped,
        )
    };
    assert!(share(f64::INFINITY).0 > 0.99);
    for boost in [1.0, 2.0, 4.0] {
        let (s, capped) = share(boost);
        assert!((s - boost * 0.1).abs() < 1e-5, "teto {boost}: {s}");
        assert_eq!(capped, 1);
    }
}

#[test]
fn jepa_0007_r9_quarentena_e_imaginada_ficam_de_fora() {
    let mut sick = segment(1, 1, 100, 100, 2);
    sick.eligible = false;
    let mut dream = segment(2, 1, 0, 100, 3);
    dream.imagined = true;
    let segments = [
        segment(1, 1, 0, 100, 1),
        sick,
        segment(1, 1, 200, 100, 4),
        dream,
    ];
    let build = |include_imagined| {
        let policy = ReplayPolicy {
            include_imagined,
            ..ReplayPolicy::jepadb(8, 4)
        };
        ReplayTable::build(SPACE, Lsn(9), policy, &segments, None, &[]).unwrap()
    };
    let table = build(false);
    // Nenhuma janela toca nem atravessa os passos 100 a 199.
    assert_eq!(table.windows(), 2 * 93);
    assert_eq!(table.report().steps_not_eligible, 100);
    assert_eq!(table.report().steps_imagined, 100);
    for b in 0..200 {
        for d in table.draw(Seed::from(5), b, 64).unwrap().draws {
            assert_eq!(d.window.trajectory, TrajectoryId(1));
            let s = d.window.first_step;
            assert!(s + 8 <= 100 || (s >= 200 && s + 8 <= 300), "passo {s}");
        }
    }
    assert_eq!(build(true).windows(), 3 * 93);
}

#[test]
fn jepa_0007_r10_no_pre_treino_so_sai_o_que_tem_midia() {
    let mut without = segment(2, 1, 0, 50, 1);
    without.has_media = false;
    let segments = [segment(1, 1, 0, 50, 1), without];
    let policy = ReplayPolicy {
        delivery: Delivery::MediaOnly,
        ..ReplayPolicy::uniform(5, 0)
    };
    let table = ReplayTable::build(SPACE, Lsn(1), policy, &segments, None, &[]).unwrap();
    assert_eq!(
        (table.windows(), table.report().steps_without_media),
        (46, 50)
    );
    let batch = table.draw(Seed::from(1), 0, 16).unwrap();
    assert_eq!(batch.delivery, Delivery::MediaOnly);
    assert!(batch
        .draws
        .iter()
        .all(|d| d.window.trajectory == TrajectoryId(1)));
}

#[test]
fn jepa_0007_r11_acha_os_lotes_que_usaram_um_trecho() {
    let segments = [segment(1, 1, 0, 300, 1), segment(2, 2, 0, 300, 1)];
    let table = ReplayTable::build(
        SPACE,
        Lsn(1),
        ReplayPolicy::jepadb(16, 8),
        &segments,
        None,
        &[],
    )
    .unwrap();
    let seed = Seed::from(8);
    let found = table
        .batches_using(seed, 0..400, 4, TrajectoryId(2), 40..60)
        .unwrap();
    let expected: Vec<u64> = (0..400)
        .filter(|&b| {
            table.draw(seed, b, 4).unwrap().draws.iter().any(|d| {
                let steps = d.window.first_step..d.window.first_step + 16;
                d.window.trajectory == TrajectoryId(2) && (40..60).any(|s| steps.contains(&s))
            })
        })
        .collect();
    assert_eq!(found, expected);
    assert!(found.len() > 10 && found.len() < 200, "{}", found.len());
}

#[test]
fn jepa_0007_r3_mistura_que_nao_alcanca_tudo_e_recusada() {
    let segments = [segment(1, 1, 0, 50, 1)];
    let build = |p| ReplayTable::build(SPACE, Lsn(1), p, &segments, None, &[]);
    let base = policy();
    let mix = |recent, anchors, uniform| ReplayPolicy {
        mix: Mix {
            recent,
            anchors,
            uniform,
            ..Mix::default()
        },
        ..base
    };
    for p in [
        mix(SHARE_TOTAL / 2, SHARE_TOTAL / 2, 0),
        mix(SHARE_TOTAL, 0, 0),
        mix(0, 0, SHARE_TOTAL - 1),
        ReplayPolicy { floor: 0.0, ..base },
        ReplayPolicy {
            floor: f64::NAN,
            ..base
        },
        ReplayPolicy {
            omega: -1.0,
            ..base
        },
        ReplayPolicy { beta: 1.5, ..base },
        ReplayPolicy {
            source_boost: 0.5,
            ..base
        },
        ReplayPolicy {
            clip_quantile: 0.0,
            ..base
        },
        ReplayPolicy {
            recent_windows: 0,
            ..base
        },
        ReplayPolicy {
            max_weight: Some(0.0),
            ..base
        },
        ReplayPolicy {
            window_len: 0,
            ..base
        },
        ReplayPolicy {
            window_len: 3,
            context_len: 3,
            ..base
        },
    ] {
        assert_eq!(build(p).unwrap_err().code(), "JEPA_E_INVALID", "{p:?}");
    }
    build(mix(SHARE_TOTAL / 2, 0, SHARE_TOTAL / 2)).unwrap();
}

#[test]
fn jepa_0007_r1_entrada_errada_da_erro_claro() {
    let code = |segments: &[SegmentInput], blocks: &[SignalBlock<'_>]| {
        let signals = Signals { key: &KEY, blocks };
        ReplayTable::build(SPACE, Lsn(1), policy(), segments, Some(signals), &[])
            .map(|t| t.windows())
            .map_err(|e| e.code())
    };
    let good = segment(1, 1, 0, 10, 1);
    let mut other_epoch = segment(2, 1, 0, 10, 1);
    other_epoch.space.epoch = EpochId(2);
    assert_eq!(
        code(&[good.clone(), other_epoch], &[]),
        Err("JEPA_E_SPACE_MISMATCH")
    );
    assert_eq!(
        code(&[good.clone(), segment(1, 1, 9, 5, 1)], &[]),
        Err("JEPA_E_INVALID")
    );
    assert_eq!(
        code(&[good.clone(), segment(1, 2, 10, 5, 1)], &[]),
        Err("JEPA_E_INVALID")
    );
    assert_eq!(
        code(&[segment(1, 1, u32::MAX, 5, 1)], &[]),
        Err("JEPA_E_INVALID")
    );
    for missing_steps in [vec![10], vec![3, 3], vec![4, 2]] {
        let bad = SegmentInput {
            missing_steps,
            ..good.clone()
        };
        assert_eq!(code(&[bad], &[]), Err("JEPA_E_INVALID"));
    }
    assert_eq!(code(&[], &[]), Err("JEPA_E_NOT_FOUND"));
    let long = ReplayPolicy::jepadb(11, 0);
    let e = ReplayTable::build(SPACE, Lsn(1), long, std::slice::from_ref(&good), None, &[]);
    assert_eq!(e.unwrap_err().code(), "JEPA_E_NOT_FOUND");

    fn block<'a>(surprise: &'a [f32], uncertainty: Option<&'a [f32]>) -> SignalBlock<'a> {
        SignalBlock {
            trajectory: TrajectoryId(1),
            first_step: 2,
            surprise,
            uncertainty,
            gain: None,
        }
    }
    let segments = [good];
    for v in [f32::NAN, f32::INFINITY, -1.0] {
        let (bad, one) = ([v], [1.0]);
        assert_eq!(
            code(&segments, &[block(&bad, Some(&one))]),
            Err("JEPA_E_NON_FINITE")
        );
        assert_eq!(
            code(&segments, &[block(&one, Some(&bad))]),
            Err("JEPA_E_NON_FINITE")
        );
    }
    let huge = [f32::MAX];
    assert_eq!(
        code(&segments, &[block(&huge, Some(&huge))]),
        Err("JEPA_E_NON_FINITE")
    );
    assert_eq!(
        code(&segments, &[block(&[1.0], Some(&[]))]),
        Err("JEPA_E_INVALID")
    );
    // Sinal de passo que não existe aqui é ignorado: ele pode ser de outro papel.
    assert_eq!(
        code(&segments, &[block(&[1.0; 50], Some(&[1.0; 50]))]),
        Ok(10)
    );

    let table = ReplayTable::build(SPACE, Lsn(1), policy(), &segments, None, &[]).unwrap();
    assert_eq!(
        table.draw(Seed::from(1), 0, 0).unwrap_err().code(),
        "JEPA_E_INVALID"
    );
    assert_eq!(
        table
            .draw(Seed::from(1), 0, MAX_BATCH + 1)
            .unwrap_err()
            .code(),
        "JEPA_E_TOO_LARGE"
    );
}

/// Os cinco braços do experimento de valor (SPEC-010).
#[test]
fn jepa_0007_r2_as_politicas_do_experimento() {
    let segments = [segment(1, 1, 0, 101, 1), segment(2, 2, 0, 11, 1)];
    let (a, b) = (vec![1.0f32; 101], vec![3.0f32; 11]);
    let block = |t, v| SignalBlock {
        trajectory: TrajectoryId(t),
        first_step: 0,
        surprise: v,
        uncertainty: Some(v),
        gain: None,
    };
    let blocks = [block(1, &a[..]), block(2, &b[..])];
    let build = |p| {
        let signals = Signals {
            key: &KEY,
            blocks: &blocks,
        };
        ReplayTable::build(SPACE, Lsn(1), p, &segments, Some(signals), &[]).unwrap()
    };
    let uniform = build(ReplayPolicy::uniform(2, 1));
    assert_eq!(uniform.windows(), 110);
    for i in 0..110 {
        assert!((uniform.probability(i) * 110.0 - 1.0).abs() < 1e-12);
        assert!((uniform.weight(i).0 - 1.0).abs() < 1e-12);
    }
    let by_trajectory = build(ReplayPolicy::uniform_by_trajectory(2, 1));
    assert!((by_trajectory.probability(0) * 200.0 - 1.0).abs() < 1e-12);
    assert!((by_trajectory.probability(109) * 20.0 - 1.0).abs() < 1e-12);
    assert!((by_trajectory.weight(109).0 - 1.0).abs() < 1e-12);
    let with = build(ReplayPolicy::jepadb(2, 1));
    let without = build(ReplayPolicy::jepadb(2, 1).without_weight());
    assert_eq!(with.probability(5), without.probability(5));
    assert!(with.weight(109).0 < 1.0 && without.weight(109).0 == 1.0);
    let naive = build(ReplayPolicy::surprise_only(2, 1));
    let ratio = naive.probability(109) / naive.probability(0);
    assert!(
        (ratio - 1.0001 / (1.0 / 3.0 + 1e-4)).abs() < 1e-6,
        "{ratio}"
    );
}
