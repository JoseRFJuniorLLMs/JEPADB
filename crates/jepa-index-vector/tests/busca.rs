//! A busca contra uma varredura lenta e óbvia, e uma regra da SPEC-012 por teste.

use jepa_index_vector::*;
use jepa_testkit::{to_bytes, Rng};
use jepa_types::{
    BlockAddr, BlockId, BlockRef, BundleId, Dtype, EncoderId, EpochId, EpochSpec, Lsn, Metric,
    Normalization, Role, ShardId, StepData, TrajectoryId,
};
use std::collections::BTreeMap;

const E1: EpochId = EpochId(1);
const ROLE: Role = Role::Shared;

fn spec(dim: u32, dtype: Dtype, metric: Metric) -> EpochSpec {
    let encoder = EncoderId {
        weights_sha256: [1; 32],
        license: "teste".into(),
        ema_of: None,
    };
    EpochSpec {
        context_encoder: encoder.clone(),
        target_encoder: encoder,
        preprocess_sha256: [0; 32],
        normalization: Normalization::None,
        latent_dim: dim,
        grid: (1, 2),
        tubelet: (1, 1, 1),
        dtype,
        metric,
        lossy_allowed: false,
    }
}

fn block(trajectory: u64, first_step: u32, step_count: u16) -> BlockRef {
    BlockRef {
        addr: BlockAddr {
            shard: ShardId([0; 16]),
            offset: 0,
            len: 0,
            block: BlockId([0; 16]),
            hash: [0; 32],
        },
        trajectory: TrajectoryId(trajectory),
        epoch: E1,
        role: ROLE,
        bundle: BundleId(0),
        first_step,
        step_count,
        gap_steps: 0,
        min_ts_capture_us: 0,
        max_ts_capture_us: 0,
    }
}

fn step(step_index: u32, dtype: Dtype, vectors: &[f32]) -> StepData {
    StepData {
        step_index,
        absent: vec![false; 2],
        summary: to_bytes(vectors, dtype),
        ..StepData::default()
    }
}

fn index(step_stride: u32, threads: usize) -> VectorIndex {
    VectorIndex::new(IndexOptions {
        step_stride,
        threads,
    })
    .unwrap()
}

fn query(vector: &[f32], k: usize, snapshot: u64) -> Query<'_> {
    Query {
        epoch: E1,
        role: ROLE,
        vector,
        k,
        min_gap: 0,
        snapshot: Lsn(snapshot),
        allow_stale: false,
        scope: Scope::Diagnostic,
    }
}

/// O número que fica depois de passar pelo tipo da época.
fn stored(x: f32, dtype: Dtype) -> f64 {
    let b = to_bytes(&[x], dtype);
    match dtype {
        Dtype::Bf16 => f64::from(f32::from_bits(
            u32::from(u16::from_le_bytes([b[0], b[1]])) << 16,
        )),
        Dtype::F16 => half::f16::from_le_bytes([b[0], b[1]]).to_f64(),
        Dtype::F32 => f64::from(x),
    }
}

fn distance(metric: Metric, q: &[f32], v: &[f64]) -> f64 {
    let pairs = || q.iter().map(|&a| f64::from(a)).zip(v.iter().copied());
    match metric {
        Metric::L2 => pairs().map(|(a, b)| (a - b) * (a - b)).sum(),
        Metric::Cosine => {
            let (qq, vv): (f64, f64) = (
                pairs().map(|p| p.0 * p.0).sum(),
                pairs().map(|p| p.1 * p.1).sum(),
            );
            if vv == 0.0 {
                1.0
            } else {
                1.0 - pairs().map(|(a, b)| a * b).sum::<f64>() / (qq.sqrt() * vv.sqrt())
            }
        }
    }
}

#[test]
fn jepa_0012_r2_r6_a_busca_bate_com_a_varredura_lenta() {
    let mut g = Rng::new(20270101);
    for round in 0..400u32 {
        let dim = [1, 3, 15, 16, 17, 32, 100][g.below(7) as usize];
        let dtype = Dtype::ALL[g.below(3) as usize];
        let metric = Metric::ALL[g.below(2) as usize];
        let slots = 1 + g.below(3) as usize;
        let stride = 1 + g.below(3) as u32;
        // Poucos valores possíveis fazem muitos empates; escalas extremas testam
        // quando a conta rápida não basta.
        let extremes = [1e-38f32, 1e-22, 1e25, 3e37];
        let scale = if dtype != Dtype::F16 && g.chance(0.4) {
            extremes[g.index(4)]
        } else {
            1.0
        };
        let coarse = g.below(2) == 0;
        let number = |g: &mut Rng| {
            let x = g.below(2001) as f32 / 1000.0 - 1.0;
            scale * if coarse { x.round() } else { x }
        };
        let mut ix = index(stride, 1 + g.below(4) as usize);
        ix.open_space(E1, ROLE, &spec(dim, dtype, metric)).unwrap();
        // passo e vetor -> (entrada, saída, números)
        let mut truth: BTreeMap<StepRef, (u64, u64, Vec<f64>)> = BTreeMap::new();
        let mut lsn = 0;
        // Uma rodada em cada vinte enche várias páginas do índice.
        let many = if round % 20 == 0 { 300 } else { 1 };
        for t in 0..many + g.below(5) {
            let mut first = 0u32;
            for _ in 0..1 + g.below(3) {
                lsn += 1;
                let count = 1 + g.below(12) as u16;
                let steps: Vec<StepData> = (0..u32::from(count))
                    .map(|i| {
                        let v: Vec<f32> =
                            (0..slots * dim as usize).map(|_| number(&mut g)).collect();
                        let n = first + i;
                        if n.is_multiple_of(stride) {
                            for (slot, v) in v.chunks(dim as usize).enumerate() {
                                let at = StepRef {
                                    trajectory: TrajectoryId(t),
                                    step: n,
                                    slot: slot as u16,
                                };
                                let v = v.iter().map(|&x| stored(x, dtype)).collect();
                                truth.insert(at, (lsn, u64::MAX, v));
                            }
                        }
                        step(n, dtype, &v)
                    })
                    .collect();
                ix.insert_block(Lsn(lsn), &block(t, first, count), &steps)
                    .unwrap();
                ix.advance(Lsn(lsn));
                first += u32::from(count);
            }
            if g.below(3) == 0 {
                lsn += 1;
                let gone = 2..2 + g.below(9) as u32;
                let mut n = 0;
                for (at, v) in &mut truth {
                    if at.trajectory.0 == t && gone.contains(&at.step) && v.1 == u64::MAX {
                        v.1 = lsn;
                        n += 1;
                    }
                }
                assert_eq!(
                    ix.retire(Lsn(lsn), E1, ROLE, TrajectoryId(t), gone)
                        .unwrap(),
                    n
                );
                ix.advance(Lsn(lsn));
            }
        }
        for _ in 0..4 {
            let q: Vec<f32> = (0..dim).map(|_| number(&mut g)).collect();
            if metric == Metric::Cosine && q.iter().all(|x| *x == 0.0) {
                continue;
            }
            let at = g.below(lsn + 1);
            let k = 1 + g.below(12) as usize;
            let min_gap = [0, 0, 1, 4][g.below(4) as usize];
            let odd_out = g.below(2) == 0;
            let admit = |s: StepRef| !(odd_out && s.step % 3 == 1);
            let mut all: Vec<(f64, StepRef)> = truth
                .iter()
                .filter(|(s, v)| v.0 <= at && at < v.1 && admit(**s))
                .map(|(s, v)| (distance(metric, &q, &v.2), *s))
                .collect();
            let admitted = all.len() as u64;
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut expected: Vec<(f64, StepRef)> = Vec::new();
            for (d, s) in all {
                let near = expected.iter().any(|(_, o)| {
                    min_gap > 0 && o.trajectory == s.trajectory && o.step.abs_diff(s.step) < min_gap
                });
                if !near && expected.len() < k {
                    expected.push((d, s));
                }
            }
            let got = ix
                .search(&Query {
                    min_gap,
                    scope: Scope::Only(&admit),
                    ..query(&q, k, at)
                })
                .unwrap();
            let hits: Vec<(f64, StepRef)> = got.hits.iter().map(|h| (h.distance, h.at)).collect();
            assert_eq!(
                hits, expected,
                "rodada {round}: {metric} {dtype} d={dim} k={k} gap={min_gap}"
            );
            assert_eq!(
                (got.admitted, got.complete, got.exact),
                (admitted, true, true)
            );
            assert!(got.hits.iter().all(|h| h.born.0 == truth[&h.at].0));
        }
    }
}

/// Muitos vetores quase iguais, com diferença menor que o erro da conta rápida.
#[test]
fn jepa_0012_r2_vizinhos_quase_empatados_saem_na_ordem_certa() {
    let (dim, n) = (1024usize, 3000u32);
    let mut g = Rng::new(5);
    let base: Vec<f32> = (0..dim)
        .map(|_| g.below(1000) as f32 / 500.0 - 1.0)
        .collect();
    let mut ix = index(1, 4);
    ix.open_space(E1, ROLE, &spec(dim as u32, Dtype::F32, Metric::Cosine))
        .unwrap();
    let mut all: Vec<Vec<f32>> = Vec::new();
    for s in 0..n {
        let mut v = base.clone();
        let at = g.below(dim as u64) as usize;
        v[at] += g.below(1000) as f32 * 1e-6;
        ix.insert_block(Lsn(1), &block(1, s, 1), &[step(s, Dtype::F32, &v)])
            .unwrap();
        all.push(v);
    }
    ix.advance(Lsn(1));
    // A própria base, e vetores guardados nas pontas das páginas de 1.024.
    for q in [&base, &all[1023], &all[1024]] {
        let wide = |v: &Vec<f32>| v.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
        let mut truth: Vec<(f64, u32)> = all
            .iter()
            .zip(0..)
            .map(|(v, s)| (distance(Metric::Cosine, q, &wide(v)), s))
            .collect();
        truth.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for k in [1, 3, 50] {
            let got = ix.search(&query(q, k, 1)).unwrap();
            let got: Vec<(f64, u32)> = got.hits.iter().map(|h| (h.distance, h.at.step)).collect();
            assert_eq!(got, truth[..k]);
        }
    }
}

/// Um acervo em que só o último de cada página está perto: pular a página errada o perderia.
#[test]
fn jepa_0012_r2_o_unico_perto_de_cada_pagina_e_achado() {
    for (dtype, metric) in [
        (Dtype::Bf16, Metric::Cosine),
        (Dtype::F16, Metric::L2),
        (Dtype::F32, Metric::L2),
    ] {
        let mut ix = index(1, 3);
        ix.open_space(E1, ROLE, &spec(4, dtype, metric)).unwrap();
        for s in 0..5 * 1024u32 {
            let near = s % 1024 == 1023;
            let v = if near {
                [1.0, 0.0, 0.0, 0.125 * (s / 1024) as f32]
            } else {
                // Cada vez mais longe: sem empate, a página perdida faz falta.
                [-1.0, 1.0, 0.0, 1e-2 * s as f32]
            };
            ix.insert_block(Lsn(1), &block(1, s, 1), &[step(s, dtype, &v)])
                .unwrap();
        }
        ix.advance(Lsn(1));
        for k in 1..=5 {
            let got = ix.search(&query(&[1.0, 0.0, 0.0, 0.0], k, 1)).unwrap();
            let got: Vec<u32> = got.hits.iter().map(|h| h.at.step).collect();
            let want: Vec<u32> = (1..=k as u32).map(|p| p * 1024 - 1).collect();
            assert_eq!(got, want, "{dtype} {metric}");
        }
    }
}

/// Números tão pequenos que `f32` perde casas: a conta rápida não pode decidir.
#[test]
fn jepa_0012_r2_numeros_minusculos_nao_enganam_a_conta_rapida() {
    for (metric, scale) in [(Metric::Cosine, 1e-38f32), (Metric::L2, 1e-22)] {
        let mut g = Rng::new(6);
        let mut number = || scale * g.uniform(-1.0, 1.0) as f32;
        let mut ix = index(1, 1);
        ix.open_space(E1, ROLE, &spec(16, Dtype::F32, metric))
            .unwrap();
        let q: Vec<f32> = (0..16).map(|_| number()).collect();
        let mut truth = Vec::new();
        for s in 0..4000 {
            let v: Vec<f32> = (0..16).map(|_| number()).collect();
            let exact: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
            truth.push((distance(metric, &q, &exact), s));
            ix.insert_block(Lsn(1), &block(1, s, 1), &[step(s, Dtype::F32, &v)])
                .unwrap();
        }
        ix.advance(Lsn(1));
        truth.sort_by(|a, b| a.0.total_cmp(&b.0));
        let got = ix.search(&query(&q, 100, 1)).unwrap();
        let got: Vec<(f64, u32)> = got.hits.iter().map(|h| (h.distance, h.at.step)).collect();
        assert_eq!(got, truth[..100], "{metric}");
    }
}

#[test]
fn jepa_0012_r1_jepa_0000_r2_jepa_0005_r5_espacos_nunca_se_misturam() {
    let mut ix = index(1, 1);
    let s = spec(2, Dtype::F32, Metric::L2);
    ix.open_space(E1, ROLE, &s).unwrap();
    ix.open_space(EpochId(2), ROLE, &s).unwrap();
    ix.insert_block(Lsn(1), &block(1, 0, 1), &[step(0, Dtype::F32, &[1.0, 1.0])])
        .unwrap();
    let other = BlockRef {
        epoch: EpochId(2),
        ..block(2, 0, 1)
    };
    ix.insert_block(Lsn(1), &other, &[step(0, Dtype::F32, &[1.0, 1.0])])
        .unwrap();
    ix.advance(Lsn(1));
    // A mesma cena nas duas épocas: cada busca responde por uma só, e diz qual.
    for (epoch, trajectory) in [(E1, 1), (EpochId(2), 2)] {
        let q = Query {
            epoch,
            ..query(&[1.0, 1.0], 10, 1)
        };
        let got = ix.search(&q).unwrap();
        assert_eq!((got.epoch, got.hits.len()), (epoch, 1));
        assert_eq!(got.hits[0].at.trajectory, TrajectoryId(trajectory));
    }

    let code = |epoch, role, vector: &[f32]| {
        let q = Query {
            epoch,
            role,
            ..query(vector, 1, 1)
        };
        ix.search(&q).unwrap_err().code()
    };
    assert_eq!(code(E1, Role::Target, &[1.0, 1.0]), "JEPA_E_SPACE_MISMATCH");
    assert_eq!(code(E1, ROLE, &[1.0]), "JEPA_E_SPACE_MISMATCH");
    assert_eq!(code(EpochId(3), ROLE, &[1.0, 1.0]), "JEPA_E_NOT_FOUND");
    assert_eq!(code(E1, ROLE, &[1.0, f32::NAN]), "JEPA_E_NON_FINITE");

    let mut again = ix.clone();
    again.open_space(E1, ROLE, &s).unwrap();
    let e = again.open_space(E1, ROLE, &spec(3, Dtype::F32, Metric::L2));
    assert_eq!(e.unwrap_err().code(), "JEPA_E_CONFLICT");
    let lost = BlockRef {
        role: Role::Context,
        ..block(1, 0, 1)
    };
    let e = again.insert_block(Lsn(2), &lost, &[]);
    assert_eq!(e.unwrap_err().code(), "JEPA_E_SPACE_MISMATCH");
}

#[test]
fn jepa_0012_r3_r4_indice_atrasado_recusa_ou_avisa() {
    let mut ix = index(1, 1);
    ix.open_space(E1, ROLE, &spec(1, Dtype::F32, Metric::L2))
        .unwrap();
    ix.insert_block(Lsn(5), &block(1, 0, 1), &[step(0, Dtype::F32, &[1.0])])
        .unwrap();
    ix.advance(Lsn(5));
    let e = ix.search(&query(&[1.0], 1, 6)).unwrap_err();
    assert_eq!(e.code(), "JEPA_E_STALE");
    let got = ix
        .search(&Query {
            allow_stale: true,
            ..query(&[1.0], 1, 6)
        })
        .unwrap();
    assert_eq!((got.at, got.complete, got.hits.len()), (Lsn(5), false, 1));
    let got = ix.search(&query(&[1.0], 1, 4)).unwrap();
    assert_eq!((got.at, got.complete, got.hits.len()), (Lsn(4), true, 0));
}

#[test]
fn jepa_0012_r5_quem_busca_diz_o_escopo() {
    let mut ix = index(1, 1);
    ix.open_space(E1, ROLE, &spec(1, Dtype::F32, Metric::L2))
        .unwrap();
    let steps: Vec<_> = (0..6).map(|s| step(s, Dtype::F32, &[s as f32])).collect();
    ix.insert_block(Lsn(1), &block(1, 0, 6), &steps).unwrap();
    ix.advance(Lsn(1));
    let healthy = |s: StepRef| s.step >= 3;
    let got = ix
        .search(&Query {
            scope: Scope::Only(&healthy),
            ..query(&[0.0], 10, 1)
        })
        .unwrap();
    assert_eq!(
        got.hits.iter().map(|h| h.at.step).collect::<Vec<_>>(),
        [3, 4, 5]
    );
    assert_eq!((got.scanned, got.admitted), (6, 3));
    assert_eq!(ix.search(&query(&[0.0], 10, 1)).unwrap().hits.len(), 6);
}

#[test]
fn jepa_0012_r6_retrato_antigo_nao_muda_enquanto_o_indice_anda() {
    let mut ix = index(1, 1);
    ix.open_space(E1, ROLE, &spec(4, Dtype::Bf16, Metric::Cosine))
        .unwrap();
    let put = |ix: &mut VectorIndex, lsn: u64, t: u64| {
        let v = [1.0, t as f32, 0.0, 1.0];
        ix.insert_block(Lsn(lsn), &block(t, 0, 1), &[step(0, Dtype::Bf16, &v)])
            .unwrap();
        ix.advance(Lsn(lsn));
    };
    for t in 0..2000 {
        put(&mut ix, t + 1, t);
    }
    let (reader, q) = (ix.clone(), [1.0, 1500.0, 0.0, 1.0]);
    let before = reader.search(&query(&q, 20, 2000)).unwrap();
    for t in 2000..2500 {
        put(&mut ix, t + 1, t);
    }
    ix.retire(Lsn(2501), E1, ROLE, TrajectoryId(1500), 0..1)
        .unwrap();
    ix.advance(Lsn(2501));
    // O clone e o índice novo, perguntados pela versão antiga, respondem igual.
    assert_eq!(reader.search(&query(&q, 20, 2000)).unwrap(), before);
    assert_eq!(ix.search(&query(&q, 20, 2000)).unwrap().hits, before.hits);
    let now = ix.search(&query(&q, 20, 2501)).unwrap();
    assert!(now
        .hits
        .iter()
        .all(|h| h.at.trajectory != TrajectoryId(1500)));
    // Sair de novo não muda quando saiu.
    assert_eq!(
        ix.retire(Lsn(2600), E1, ROLE, TrajectoryId(1500), 0..1)
            .unwrap(),
        0
    );
    // Ninguém mais lê antes de 2501: a memória do que saiu pode ir embora.
    assert_eq!(ix.prune(Lsn(2501)), 1);
    assert_eq!(ix.search(&query(&q, 20, 2501)).unwrap().hits, now.hits);
}

#[test]
fn jepa_0012_r7_reaplicar_nao_duplica_e_bloco_entra_inteiro_ou_nada() {
    let mut ix = index(2, 1);
    ix.open_space(E1, ROLE, &spec(2, Dtype::F32, Metric::L2))
        .unwrap();
    let mut steps: Vec<_> = (3..9)
        .map(|s| step(s, Dtype::F32, &[s as f32, 0.0]))
        .collect();
    steps[3].absent = vec![true; 2];
    steps[3].summary.clear();
    // Passos 4 e 8; o 6 é um buraco de captura.
    assert_eq!(ix.insert_block(Lsn(1), &block(1, 3, 6), &steps).unwrap(), 2);
    ix.advance(Lsn(1));
    assert_eq!(ix.insert_block(Lsn(1), &block(1, 3, 6), &steps).unwrap(), 0);
    assert_eq!(ix.len(), 2);

    let next = block(1, 9, 4);
    let good = |s| step(s, Dtype::F32, &[0.0, 0.0]);
    let short = StepData {
        summary: vec![0; 7],
        ..good(12)
    };
    for (bad, code) in [
        (
            vec![good(10), step(12, Dtype::F32, &[0.0, f32::INFINITY])],
            "JEPA_E_NON_FINITE",
        ),
        (vec![good(10), short], "JEPA_E_INVALID"),
        (vec![good(10), good(10)], "JEPA_E_INVALID"),
        (vec![good(10), good(13)], "JEPA_E_INVALID"),
        (vec![good(8)], "JEPA_E_INVALID"),
    ] {
        assert_eq!(
            ix.insert_block(Lsn(2), &next, &bad).unwrap_err().code(),
            code
        );
        assert_eq!(ix.len(), 2);
    }
}

#[test]
fn jepa_0012_r8_apagar_tira_o_vetor_de_todas_as_versoes() {
    let mut ix = index(1, 1);
    for e in [E1, EpochId(2)] {
        ix.open_space(e, ROLE, &spec(1, Dtype::F16, Metric::L2))
            .unwrap();
        for t in 0..3000u64 {
            let b = BlockRef {
                epoch: e,
                ..block(t % 3, (t / 3) as u32, 1)
            };
            ix.insert_block(
                Lsn(1),
                &b,
                &[step((t / 3) as u32, Dtype::F16, &[(t % 3) as f32])],
            )
            .unwrap();
        }
    }
    ix.advance(Lsn(1));
    let bytes = ix.vector_bytes();
    assert_eq!(ix.erase(TrajectoryId(1)), 2000);
    assert_eq!(ix.vector_bytes(), bytes / 3 * 2);
    let got = ix.search(&query(&[1.0], 10_000, 1)).unwrap();
    assert_eq!(got.hits.len(), 2000);
    assert!(got.hits.iter().all(|h| h.at.trajectory != TrajectoryId(1)));
    // Depois de apagar, ainda dá para gravar.
    ix.insert_block(Lsn(2), &block(9, 0, 1), &[step(0, Dtype::F16, &[1.0])])
        .unwrap();
    ix.advance(Lsn(2));
    assert_eq!(
        ix.search(&query(&[1.0], 1, 2)).unwrap().hits[0]
            .at
            .trajectory,
        TrajectoryId(9)
    );
}

#[test]
fn jepa_0012_r2_pedido_sem_sentido_e_recusado() {
    let mut ix = index(1, 1);
    ix.open_space(E1, ROLE, &spec(2, Dtype::F32, Metric::Cosine))
        .unwrap();
    for (v, k) in [([0.0, 0.0], 1), ([1.0, 0.0], 0), ([1.0, 0.0], MAX_K + 1)] {
        assert_eq!(
            ix.search(&query(&v, k, 0)).unwrap_err().code(),
            "JEPA_E_INVALID"
        );
    }
    assert!(ix
        .search(&query(&[1.0, 0.0], 5, 0))
        .unwrap()
        .hits
        .is_empty());
    for (step_stride, threads) in [(0, 1), (1, 0)] {
        let o = IndexOptions {
            step_stride,
            threads,
        };
        assert_eq!(VectorIndex::new(o).unwrap_err().code(), "JEPA_E_INVALID");
    }
}
