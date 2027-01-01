//! Mede o tempo e o acerto da busca exata.
//!
//! Vetores **sintéticos**, sorteados. A busca varre tudo, então o tempo depende
//! do tamanho do acervo e da dimensão, e quase nada do conteúdo.
//!
//! `cargo run --release -p jepa-index-vector --example medir_busca`

use jepa_index_vector::{IndexOptions, Query, Scope, VectorIndex};
use jepa_testkit::{to_bytes, Rng};
use jepa_types::{
    BlockAddr, BlockId, BlockRef, BundleId, Dtype, EncoderId, EpochId, EpochSpec, Lsn, Metric,
    Normalization, Role, ShardId, StepData, TrajectoryId,
};
use std::fs;
use std::time::Instant;

const DIM: usize = 1024;
const EPOCH: EpochId = EpochId(1);

fn spec(dtype: Dtype) -> EpochSpec {
    let encoder = EncoderId {
        weights_sha256: [0; 32],
        license: "sintético".into(),
        ema_of: None,
    };
    EpochSpec {
        context_encoder: encoder.clone(),
        target_encoder: encoder,
        preprocess_sha256: [0; 32],
        normalization: Normalization::LayerNorm,
        latent_dim: DIM as u32,
        grid: (16, 16),
        tubelet: (1, 16, 16),
        dtype,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

fn insert(index: &mut VectorIndex, trajectory: u64, step_index: u32, summary: Vec<u8>) {
    let block = BlockRef {
        addr: BlockAddr {
            shard: ShardId([0; 16]),
            offset: 0,
            len: 0,
            block: BlockId([0; 16]),
            hash: [0; 32],
        },
        trajectory: TrajectoryId(trajectory),
        epoch: EPOCH,
        role: Role::Shared,
        bundle: BundleId(0),
        first_step: step_index,
        step_count: 1,
        gap_steps: 0,
        min_ts_capture_us: 0,
        max_ts_capture_us: 0,
    };
    let step = StepData {
        step_index,
        summary,
        ..StepData::default()
    };
    index.insert_block(Lsn(1), &block, &[step]).expect("bloco");
}

/// Trajetórias de 1.000 passos que andam devagar, como um vídeo.
fn fill(index: &mut VectorIndex, dtype: Dtype, vectors: usize) {
    let mut g = Rng::new(1);
    // Um estoque de ruído reaproveitado em posições sorteadas: sortear um bilhão
    // de normais levaria mais que a medida.
    let noise: Vec<f32> = (0..1 << 20).map(|_| g.normal() as f32).collect();
    let mut state = vec![0f32; DIM];
    for n in 0..vectors {
        let (t, s) = ((n / 1000) as u64, (n % 1000) as u32);
        let at = g.index(noise.len() - DIM);
        let keep = if s == 0 { 0.0 } else { 0.98f32 };
        let add = (1.0 - keep * keep).sqrt();
        for (x, e) in state.iter_mut().zip(&noise[at..]) {
            *x = keep * *x + add * e;
        }
        insert(index, t, s, to_bytes(&state, dtype));
    }
    index.advance(Lsn(1));
}

fn query(vector: &[f32]) -> Query<'_> {
    Query {
        epoch: EPOCH,
        role: Role::Shared,
        vector,
        k: 10,
        min_gap: 32,
        snapshot: Lsn(1),
        allow_stale: false,
        scope: Scope::Diagnostic,
    }
}

fn index(dtype: Dtype, threads: usize, vectors: usize) -> (VectorIndex, f64) {
    let mut index = VectorIndex::new(IndexOptions {
        step_stride: 1,
        threads,
    })
    .expect("opções");
    index
        .open_space(EPOCH, Role::Shared, &spec(dtype))
        .expect("época");
    let clock = Instant::now();
    fill(&mut index, dtype, vectors);
    (index, clock.elapsed().as_secs_f64())
}

fn time(index: &VectorIndex, label: &str) {
    let mut g = Rng::new(2);
    let mut ms: Vec<f64> = (0..31)
        .map(|_| {
            let q: Vec<f32> = (0..DIM).map(|_| g.normal() as f32).collect();
            let clock = Instant::now();
            let r = index.search(&query(&q)).expect("busca");
            assert_eq!(r.hits.len(), 10);
            clock.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    println!("   {label:<34}{:>10.1}{:>12.1}", ms[15], ms[30]);
}

/// Confere com a conta direta, em `f64`, escrita aqui e sem nada do índice.
fn recall() {
    println!("\n== B2. Acerto, contra a varredura direta em f64 (20 mil vetores sorteados, f32)");
    let (n, k) = (20_000u32, 10);
    let mut g = Rng::new(3);
    let mut index = VectorIndex::new(IndexOptions {
        step_stride: 1,
        threads: 4,
    })
    .expect("opções");
    index
        .open_space(EPOCH, Role::Shared, &spec(Dtype::F32))
        .expect("época");
    let vectors: Vec<Vec<f32>> = (0..n)
        .map(|_| (0..DIM).map(|_| g.normal() as f32).collect())
        .collect();
    for (s, v) in (0..).zip(&vectors) {
        insert(&mut index, 0, s, to_bytes(v, Dtype::F32));
    }
    index.advance(Lsn(1));
    let cosine = |a: &[f32], b: &[f32]| {
        let dot = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(x, y)| f64::from(*x) * f64::from(*y))
                .sum()
        };
        1.0 - dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt())
    };
    let mut right = 0;
    let queries = 50;
    for _ in 0..queries {
        let q: Vec<f32> = (0..DIM).map(|_| g.normal() as f32).collect();
        let mut truth: Vec<(f64, u32)> = vectors.iter().map(|v| cosine(&q, v)).zip(0..).collect();
        truth.sort_by(|a, b| a.0.total_cmp(&b.0));
        let hits = index
            .search(&Query {
                min_gap: 0,
                ..query(&q)
            })
            .expect("busca")
            .hits;
        right += hits
            .iter()
            .filter(|h| truth[..k].iter().any(|t| t.1 == h.at.step))
            .count();
    }
    println!(
        "   recall@{k}: {:.4} em {queries} buscas",
        right as f64 / (queries * k) as f64
    );
}

fn main() {
    let cpu = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let model = cpu
        .lines()
        .find_map(|l| l.strip_prefix("model name"))
        .map_or("?", |l| l.trim_start_matches(['\t', ' ', ':']));
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    println!(
        "Medida do jepa-index-vector {}. Vetores sintéticos de {DIM} números, cosseno, k = 10.",
        env!("CARGO_PKG_VERSION")
    );
    println!("Máquina: {model}, {cores} núcleos, virtual. Uma execução, 31 buscas por linha.");

    println!("\n== B1. Tempo de uma busca exata, em ms");
    println!("   {:<34}{:>10}{:>12}", "", "p50", "a pior");
    for (dtype, n) in [
        (Dtype::Bf16, 1_000_000),
        (Dtype::F16, 1_000_000),
        (Dtype::F32, 1_000_000),
    ] {
        let (ix, seconds) = index(dtype, cores, n);
        time(&ix, &format!("{dtype}, {n} vetores, {cores} linhas"));
        println!(
            "      {:.2} GiB de vetores; {:.0} mil inserções por segundo, com o dado",
            ix.vector_bytes() as f64 / (1u64 << 30) as f64,
            n as f64 / seconds / 1e3
        );
    }
    for n in [10_000, 100_000] {
        let (ix, _) = index(Dtype::Bf16, cores, n);
        time(&ix, &format!("bf16, {n} vetores, {cores} linhas"));
    }
    let (ix, _) = index(Dtype::Bf16, 1, 100_000);
    time(&ix, "bf16, 100000 vetores, 1 linha");
    recall();
}
