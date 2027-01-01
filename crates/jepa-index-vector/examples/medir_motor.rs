//! Mede a busca com o catálogo, e a leitura do que veio depois, no banco de
//! verdade e do disco.
//!
//! Conteúdo sorteado. `cargo run --release -p jepa-index-vector --example
//! medir_motor`. Grava 1 GB em uma pasta temporária, e apaga no fim.

use jepa_catalog::{
    Actor, CommittedBlock, Decision, Draft, EpochCheck, Event, Health, Metrics, Origin, Reason,
    Reasons, Snapshot, SourceSpec, StepRange, TrackKey, TrajectorySpec,
};
use jepa_engine::{Engine, NewBlock, Options};
use jepa_format::{BlockBuilder, BlockSpec};
use jepa_index_vector::{Allowed, IndexOptions, Query, Scope, StepRef, VectorIndex};
use jepa_testkit::Rng;
use jepa_types::{
    io::{Env, OsEntropy},
    BlockAddr, BlockId, BlockReader, BlockRef, BundleId, Dtype, EncoderId, EpochId, EpochSpec,
    Error, EventLog, LogRecord, Lsn, Metric, Normalization, Result, Role, ShardId, StepData,
    StepInput, TrajectoryId, Want,
};
use jepa_wal::MasterKey;
use std::ops::Range;
use std::time::Instant;

const DIM: usize = 1024;
const PATCHES: usize = 256;
const STEPS: u16 = 16;

fn spec() -> EpochSpec {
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
        dtype: Dtype::Bf16,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

/// Época conferida e `n` trajetórias, cada uma com o seu escritor.
fn start(d: &mut Draft, n: usize, encrypted: bool) -> Result<(EpochId, Vec<(TrajectoryId, u64)>)> {
    let epoch = d.epoch("medida", &spec())?;
    d.push(Event::EpochChecked(EpochCheck {
        epoch,
        passed: true,
        reasons: Reasons::default(),
        references: vec![(Role::Shared, Metrics::default())],
        actor: Actor::Person("medida".into()),
        note: String::new(),
    }))?;
    let source = d.source(&SourceSpec {
        name: "sorteio".into(),
        domain: "medida".into(),
        without_people: !encrypted,
    })?;
    let all: Result<Vec<_>> = (0..n)
        .map(|i| {
            let t = d.trajectory(&TrajectorySpec {
                source,
                key: format!("t{i}"),
                origin: Origin::Observed,
                media: None,
            })?;
            Ok((t, d.writer(t)?))
        })
        .collect();
    Ok((epoch, all?))
}

fn healthy(ranges: Vec<StepRange>) -> Event {
    Event::Health(Decision {
        to: Health::Healthy,
        reasons: Reasons::default().with(Reason::Passed),
        source: None,
        metrics: None,
        baseline: None,
        score: 1.0,
        confidence: 1.0,
        actor: Actor::Person("medida".into()),
        note: String::new(),
        at_us: 0,
        ranges,
    })
}

fn track(epoch: EpochId, trajectory: TrajectoryId) -> TrackKey {
    TrackKey {
        epoch,
        role: Role::Shared,
        trajectory,
    }
}

/// Mediana e pior, em ms.
fn times(n: usize, mut f: impl FnMut(usize)) -> String {
    let mut ms: Vec<f64> = (0..n)
        .map(|i| {
            let t = Instant::now();
            f(i);
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    format!("p50 {:>8.2} ms   a pior {:>8.2} ms", ms[n / 2], ms[n - 1])
}

fn noise(n: usize) -> Vec<u8> {
    let mut g = Rng::new(7);
    (0..n)
        .flat_map(|_| half::bf16::from_f32(g.normal() as f32).to_le_bytes())
        .collect()
}

fn query(ix: &VectorIndex, s: &Snapshot, epoch: EpochId, v: &[f32], scope: Scope<'_>) -> StepRef {
    let r = ix
        .search(&Query {
            epoch,
            role: Role::Shared,
            vector: v,
            k: 10,
            min_gap: 0,
            snapshot: s.lsn(),
            allow_stale: false,
            scope,
        })
        .expect("busca");
    assert!(r.complete);
    r.hits[0].at
}

fn on_disk(encrypted: bool) -> Result<()> {
    let dir = tempfile::tempdir().expect("pasta");
    let options = Options {
        master_key: encrypted.then(|| MasterKey::new([7; 32])),
        ..Options::default()
    };
    let (db, _) = Engine::open(Env::os(), dir.path(), options)?;
    let (epoch, ts) = db.update(|d| start(d, 10, encrypted))?;
    let stock = noise(1 << 20);
    let mut g = Rng::new(1);
    let blocks_each = 12u32;
    let step_bytes = PATCHES * DIM * 2;
    for b in 0..blocks_each {
        for (t, token) in &ts {
            let mut builder = BlockBuilder::new(BlockSpec {
                trajectory: *t,
                first_step: b * u32::from(STEPS),
                action_dim: 7,
                ..BlockSpec::new(epoch, &spec(), Role::Shared)
            })?;
            for i in 0..STEPS {
                let at = g.index((stock.len() - step_bytes) / 2) * 2;
                let first = b == 0 && i == 0;
                builder.push(&StepInput {
                    patches: stock[at..at + step_bytes].to_vec(),
                    action_in: (!first).then(|| vec![0.5; 7]),
                    ..StepInput::default()
                })?;
            }
            let new = NewBlock {
                block: match db.cipher(*t)? {
                    Some(c) => builder.finish_sealed(&*c, &OsEntropy)?,
                    None => builder.finish()?,
                },
                writer_token: *token,
            };
            db.commit(vec![new]).remove(0)?;
        }
    }
    let steps = blocks_each * u32::from(STEPS);
    let all = ts.iter().map(|(t, _)| StepRange {
        track: track(epoch, *t),
        first: 0,
        end: steps,
    });
    db.update(|d| d.push(healthy(all.collect())))?;

    let cold = std::fs::write("/proc/sys/vm/drop_caches", "3").is_ok();
    println!(
        "\n== {} disco{}: {} blocos de {STEPS} passos, {PATCHES} patches, d = {DIM}, 1 GB",
        if encrypted {
            "M3. Banco no"
        } else {
            "M1. Banco no"
        },
        if encrypted { ", cifrado" } else { "" },
        ts.len() as u32 * blocks_each
    );
    println!("   cache do sistema solto antes de cada linha: {cold}");
    let drop_cache = || drop(std::fs::write("/proc/sys/vm/drop_caches", "3"));

    let snap = db.snapshot();
    let mut ix = VectorIndex::new(IndexOptions::default())?;
    let t = Instant::now();
    let done = ix.catch_up(&snap, db.log(), &db)?;
    let ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "   refazer o índice dos blocos:       {ms:.1} ms, {:.2} ms por bloco",
        ms / done.blocks as f64
    );

    let allowed = Allowed::healthy(&snap, epoch, Role::Shared, |_| true);
    let no_patches = Want {
        patches: false,
        ..Want::ALL
    };
    let from = |i: usize, block: u32| StepRef {
        trajectory: ts[i % ts.len()].0,
        step: (block + i as u32 / 10) * u32::from(STEPS) + 8,
        slot: 0,
    };
    for (name, horizon, want, block) in [
        ("16 passos, só resumo e ação", 16, no_patches, 0),
        ("16 passos, com os patches", 16, Want::ALL, 3),
        ("o passo seguinte, com os patches", 1, Want::ALL, 6),
    ] {
        drop_cache();
        let mut read = |i: usize| {
            let c = allowed
                .follow(&snap, &db, from(i, block), horizon, want)
                .expect("trecho");
            assert_eq!(c.steps.len() as u32, horizon + 1);
        };
        println!("   {name:<34} 1ª vez  {}", times(30, &mut read));
        println!("   {:<34} de novo {}", "", times(30, &mut read));
    }
    Ok(())
}

/// Nada aqui lê o log: o índice nasce do retrato.
#[derive(Debug)]
struct NoLog;

impl EventLog for NoLog {
    fn append(&self, _: u16, _: &[u8]) -> Result<Lsn> {
        Err(Error::Unsupported("medida".into()))
    }
    fn sync(&self, _: Lsn) -> Result<()> {
        Ok(())
    }
    fn head(&self) -> Lsn {
        Lsn::ZERO
    }
    fn durable(&self) -> Lsn {
        Lsn::ZERO
    }
    fn read_from(&self, _: Lsn, _: &mut dyn FnMut(LogRecord<'_>) -> Result<()>) -> Result<()> {
        Err(Error::Unsupported("medida".into()))
    }
    fn read_one(&self, _: Lsn) -> Result<(u16, Vec<u8>)> {
        Err(Error::Unsupported("medida".into()))
    }
}

/// Resumos tirados de um estoque de números sorteados, sem disco.
#[derive(Debug)]
struct Stock(Vec<u8>);

impl BlockReader for Stock {
    fn read_steps(&self, b: &BlockRef, steps: Range<u32>, _: Want) -> Result<Vec<StepData>> {
        Ok(steps
            .map(|step_index| {
                let mut g = Rng::new(b.trajectory.0 << 32 | u64::from(step_index));
                let at = g.index(self.0.len() / 2 - DIM) * 2;
                StepData {
                    step_index,
                    summary: self.0[at..at + 2 * DIM].to_vec(),
                    ..StepData::default()
                }
            })
            .collect())
    }
}

fn a_million() -> Result<()> {
    let (trajectories, blocks) = (1000, 1000u32);
    let mut snap = Snapshot::new();
    let apply = |snap: &mut Snapshot, f: &mut dyn FnMut(&mut Draft) -> Result<()>| -> Result<()> {
        let mut d = Draft::new(snap);
        f(&mut d)?;
        if let Some(p) = d.finish()? {
            *snap = p.snapshot;
        }
        Ok(())
    };
    let mut made = None;
    apply(&mut snap, &mut |d| {
        made = Some(start(d, trajectories, false)?);
        Ok(())
    })?;
    let (epoch, ts) = made.expect("criada acima");
    let mut offset = 0;
    for (t, writer_token) in &ts {
        let mut commit = Vec::new();
        for b in 0..blocks {
            offset += 4096;
            commit.push(CommittedBlock {
                block: BlockRef {
                    addr: BlockAddr {
                        shard: ShardId([1; 16]),
                        offset,
                        len: 100,
                        block: BlockId([0; 16]),
                        hash: [0; 32],
                    },
                    trajectory: *t,
                    epoch,
                    role: Role::Shared,
                    bundle: BundleId(0),
                    first_step: b * u32::from(STEPS),
                    step_count: STEPS,
                    gap_steps: 0,
                    min_ts_capture_us: 0,
                    max_ts_capture_us: 0,
                },
                writer_token: *writer_token,
                gaps: vec![],
                non_finite: 0,
            });
        }
        apply(&mut snap, &mut |d| {
            d.push(Event::Commit {
                blocks: std::mem::take(&mut commit),
            })
        })?;
        // Um pedaço no meio fica sem avaliação: cada trajetória tem dois trechos.
        let steps = blocks * u32::from(STEPS);
        let good = [0..steps / 2, steps / 2 + 1600..steps].map(|r| StepRange {
            track: track(epoch, *t),
            first: r.start,
            end: r.end,
        });
        apply(&mut snap, &mut |d| d.push(healthy(good.to_vec())))?;
    }

    println!("\n== M2. 1 milhão de blocos no catálogo, um vetor por bloco, d = {DIM}, bf16");
    let stock = Stock(noise(1 << 20));
    let mut ix = VectorIndex::new(IndexOptions::default())?;
    let t = Instant::now();
    let done = ix.catch_up(&snap, &NoLog, &stock)?;
    let s = t.elapsed().as_secs_f64();
    println!(
        "   índice refeito, sem contar o disco: {s:.1} s, {} vetores",
        done.added
    );

    let list = || Allowed::healthy(&snap, epoch, Role::Shared, |_| true);
    println!(
        "   montar a lista de quem pode aparecer  {}",
        times(9, |_| drop(list()))
    );
    let allowed = list();
    let only = |s: StepRef| allowed.contains(s);
    let mut g = Rng::new(3);
    let mut search = |only: Option<&(dyn Fn(StepRef) -> bool + Sync)>| {
        times(21, |_| {
            let v: Vec<f32> = (0..DIM).map(|_| g.normal() as f32).collect();
            let scope = only.map_or(Scope::Diagnostic, Scope::Only);
            query(&ix, &snap, epoch, &v, scope);
        })
    };
    println!("   buscar sem filtro                     {}", search(None));
    println!(
        "   buscar só no que é saudável           {}",
        search(Some(&only))
    );
    Ok(())
}

fn main() -> Result<()> {
    on_disk(false)?;
    a_million()?;
    on_disk(true)
}
