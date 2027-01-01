//! Mede o viés do sorteio, a parte que o ruído toma e o tempo.
//!
//! Dado **sintético**: mostra se a conta está certa, não se o treino melhora.
//! Isso quem responde é o experimento de valor da SPEC-010.
//!
//! `cargo run --release -p jepa-replay --example medir_replay`

use jepa_replay::*;
use jepa_types::{BundleId, EpochId, Lsn, Role, TrajectoryId};
use std::fs;
use std::time::Instant;

const SPACE: SpaceKey = SpaceKey {
    epoch: EpochId(1),
    role: Role::Shared,
};
const KEY: SignalKey = SignalKey {
    bundle: BundleId(1),
    horizon: 1,
    mask_policy: String::new(),
};

/// SplitMix64: o dado não usa o gerador que está sendo medido.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn exp(&mut self) -> f64 {
        -(1.0 - self.unit()).ln()
    }
}

fn segment(trajectory: u64, source: u64, steps: u32) -> SegmentInput {
    SegmentInput {
        space: SPACE,
        trajectory: TrajectoryId(trajectory),
        source: SourceId(source as u32),
        first_step: 0,
        step_count: steps,
        born_lsn: Lsn(trajectory + 1),
        eligible: true,
        imagined: false,
        has_media: true,
        missing_steps: vec![],
    }
}

fn table(
    policy: ReplayPolicy,
    trajectories: u64,
    steps: u32,
    surprise: &[f32],
    uncertainty: &[f32],
) -> ReplayTable {
    let segments: Vec<_> = (0..trajectories)
        .map(|t| segment(t, t % 20, steps))
        .collect();
    let blocks: Vec<_> = (0..trajectories as usize)
        .map(|t| {
            let at = t * steps as usize..(t + 1) * steps as usize;
            SignalBlock {
                trajectory: TrajectoryId(t as u64),
                first_step: 0,
                surprise: &surprise[at.clone()],
                uncertainty: Some(&uncertainty[at]),
                gain: None,
            }
        })
        .collect();
    let signals = Signals {
        key: &KEY,
        blocks: &blocks,
    };
    ReplayTable::build(
        SPACE,
        Lsn(trajectories),
        policy,
        &segments,
        Some(signals),
        &[],
    )
    .expect("tabela")
}

fn bias() {
    println!("\n== V1. Viés do estimador da média do acervo");
    println!("   10 mil janelas; o valor medido cresce com a prioridade, que é o pior caso");
    let mut g = Rng(20270101);
    let value: Vec<f64> = (0..10_000).map(|_| g.exp() + g.exp()).collect();
    let signal: Vec<f32> = value.iter().map(|v| *v as f32).collect();
    let ones = vec![1.0; 10_000];
    let truth = value.iter().sum::<f64>() / 1e4;
    let policy = ReplayPolicy {
        recent_windows: 2_000,
        ..ReplayPolicy::jepadb(1, 0)
    };
    let t = table(policy, 10, 1000, &signal, &ones);
    // Só a parte de prioridade: o peso errado do documento de engenharia.
    let only_priority = ReplayPolicy {
        mix: Mix {
            priority: SHARE_TOTAL,
            ..Mix::default()
        },
        ..policy
    };
    let p = table(only_priority, 10, 1000, &signal, &ones);

    type Weight<'a> = Box<dyn Fn(u64) -> f64 + 'a>;
    let rows: [(&str, Weight<'_>); 3] = [
        (
            "peso com a chance da mistura (o nosso)",
            Box::new(|i| t.weight(i).0),
        ),
        (
            "peso só com a chance da prioridade",
            Box::new(|i| p.weight(i).0),
        ),
        ("sem peso", Box::new(|_| 1.0)),
    ];
    println!(
        "   {:<40}{:>12}{:>24}",
        "", "pela conta", "em 20 mil lotes de 64"
    );
    for (name, w) in rows {
        let exact: f64 = (0..10_000)
            .map(|i| t.probability(i) * w(i) * value[i as usize])
            .sum();
        let (mut m, mut s) = (0.0, 0.0);
        let batches = 20_000;
        for b in 0..batches {
            let batch = t.draw(Seed::from(1), b, 64).expect("lote");
            let x: f64 = batch
                .draws
                .iter()
                .map(|d| {
                    let i = t.index_of(d.window).expect("janela");
                    w(i) * value[i as usize]
                })
                .sum::<f64>()
                / 64.0;
            let d = x - m;
            m += d / (b + 1) as f64;
            s += d * (x - m);
        }
        let error = (s / (batches - 1) as f64 / batches as f64).sqrt();
        println!(
            "   {name:<40}{:>+10.2} %{:>+14.2} % ± {:.2}",
            100.0 * (exact / truth - 1.0),
            100.0 * (m / truth - 1.0),
            196.0 * error / truth,
        );
    }
    println!("   maior peso possível: {:.2}", t.weight_bound());
}

fn noise() {
    println!("\n== V2. Quanto do lote vai para ruído puro");
    println!("   1 em 20 fontes é ruído: surpresa 10 vezes maior, incerteza 0");
    let (n, steps) = (200u64, 500u32);
    let mut g = Rng(7);
    let (mut s, mut u) = (Vec::new(), Vec::new());
    for t in 0..n {
        for _ in 0..steps {
            let x = g.exp() as f32;
            s.push(if t % 20 == 0 { 10.0 * x } else { x });
            u.push(if t % 20 == 0 { 0.0 } else { g.exp() as f32 });
        }
    }
    let naive = ReplayPolicy::surprise_only(1, 0);
    let capped = ReplayPolicy {
        source_boost: 4.0,
        ..naive
    };
    for (name, policy) in [
        ("uniforme", ReplayPolicy::uniform(1, 0)),
        ("só surpresa", naive),
        ("só surpresa, com teto por fonte", capped),
        ("padrão do JEPADB", ReplayPolicy::jepadb(1, 0)),
    ] {
        let t = table(policy, n, steps, &s, &u);
        let share: f64 = (0..t.windows())
            .filter(|i| {
                t.window(*i)
                    .expect("janela")
                    .trajectory
                    .0
                    .is_multiple_of(20)
            })
            .map(|i| t.probability(i))
            .sum();
        println!("   {name:<40}{:>10.1} %", 100.0 * share);
    }
}

fn resident_mib() -> f64 {
    let pages: f64 = fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split(' ').nth(1)?.parse().ok())
        .unwrap_or(f64::NAN);
    pages * 4096.0 / 1_048_576.0
}

fn speed() {
    println!("\n== V3. Tempo e memória, uma linha de execução");
    let (n, steps) = (10_000u64, 1_000u32);
    let mut g = Rng(3);
    let total = n as usize * steps as usize;
    let s: Vec<f32> = (0..total).map(|_| g.exp() as f32).collect();
    let u: Vec<f32> = (0..total).map(|_| g.exp() as f32).collect();
    let before = resident_mib();
    let clock = Instant::now();
    let t = table(ReplayPolicy::jepadb(16, 8), n, steps, &s, &u);
    println!(
        "   montar a tabela: {:.2} s para {:.2} milhões de janelas de 16 passos, todas com sinal",
        clock.elapsed().as_secs_f64(),
        t.windows() as f64 / 1e6
    );
    println!("   memória da tabela: {:.0} MiB", resident_mib() - before);
    let batches = 2_000u64;
    let mut times: Vec<f64> = (0..batches)
        .map(|b| {
            let clock = Instant::now();
            let batch = t.draw(Seed::from(1), b, 256).expect("lote");
            assert_eq!(batch.draws.len(), 256);
            clock.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    times.sort_by(f64::total_cmp);
    println!(
        "   sortear um lote de 256 janelas: p50 {:.0} µs, p99 {:.0} µs",
        times[times.len() / 2],
        times[times.len() * 99 / 100]
    );
}

fn main() {
    let cpu = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let model = cpu
        .lines()
        .find_map(|l| l.strip_prefix("model name"))
        .map_or("?", |l| l.trim_start_matches(['\t', ' ', ':']));
    let cores = std::thread::available_parallelism().map_or(0, usize::from);
    println!(
        "Medida do jepa-replay {}. Dado sintético, sementes fixas no código.",
        env!("CARGO_PKG_VERSION")
    );
    println!("Máquina: {model}, {cores} núcleos, virtual. Uma execução.");
    bias();
    noise();
    speed();
}
