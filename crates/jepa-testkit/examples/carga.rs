//! A carga longa: vários robôs gravando sem parar, com o vigia, a busca e o sorteio
//! ligados, e medidas a cada décimo do caminho. O que se procura é o que **cresce**:
//! memória além do catálogo, espera que aumenta com o acervo, vigia que fica para
//! trás. No fim, fecha, abre com e sem *checkpoint*, e confere tudo.
//!
//! ```bash
//! cargo run --release -p jepa-testkit --example carga -- /pasta/no/disco 2000000
//! ```
//!
//! Cada passo são 16 *patches* de 64 números em `f32`: 4 KiB, cifrados.

use jepa_catalog::{Event, Origin, SourceSpec, TrajectorySpec};
use jepa_engine::{Engine, Options};
use jepa_index_vector::{Allowed, IndexOptions, Query, Scope, VectorIndex};
use jepa_ingest::watchdog::{check_reference, WatchdogWorker};
use jepa_ingest::{Ingest, IngestConfig, IngestWorker, TrackSpec, Watchdog, WatchdogConfig};
use jepa_replay::{ReplayPolicy, ReplayTable, Seed, SpaceKey};
use jepa_testkit::Rng;
use jepa_types::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const ROBOTS: u64 = 20;
const DIM: usize = 64;
const PATCHES: usize = 16;
/// Passos de um trajeto, e de cada envio.
const TRIP: u64 = 4096;
const SEND: u64 = 64;
const WEIGHTS: [u8; 32] = [1; 32];

fn memory_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = s
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:")?.trim().strip_suffix(" kB"));
    kb.and_then(|k| k.trim().parse::<f64>().ok())
        .unwrap_or(f64::NAN)
        / 1024.0
}

fn disk_mb(dir: &Path) -> f64 {
    let Ok(all) = std::fs::read_dir(dir) else {
        return 0.0;
    };
    all.flatten()
        .map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => disk_mb(&e.path()),
            Ok(m) => m.len() as f64 / 1e6,
            Err(_) => 0.0,
        })
        .sum()
}

/// Um conteúdo que anda devagar, como uma cena de verdade: o vigia conta passo
/// repetido, e vetor sorteado do zero a cada passo seria fácil demais.
struct Scene {
    rng: Rng,
    z: Vec<f32>,
}

impl Scene {
    fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let z = (0..PATCHES * DIM).map(|_| rng.normal() as f32).collect();
        Self { rng, z }
    }

    fn next(&mut self, ts: i64) -> StepInput {
        for x in &mut self.z {
            *x = 0.8 * *x + 0.6 * self.rng.normal() as f32;
        }
        StepInput {
            patches: self.z.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ts_capture_us: ts,
            action_in: Some(self.z[..4].to_vec()),
            ..StepInput::default()
        }
    }
}

fn space() -> EpochSpec {
    let encoder = EncoderId {
        weights_sha256: WEIGHTS,
        license: "MIT".into(),
        ema_of: None,
    };
    EpochSpec {
        context_encoder: encoder.clone(),
        target_encoder: encoder,
        preprocess_sha256: [2; 32],
        normalization: Normalization::None,
        latent_dim: DIM as u32,
        grid: (4, 4),
        tubelet: (1, 16, 16),
        dtype: Dtype::F32,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

fn percentile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q) as usize]
}

/// Um robô: trajetos seguidos, cada envio esperando a confirmação do disco.
fn robot(
    n: u64,
    steps: u64,
    db: &Engine,
    ingest: &Arc<Ingest>,
    epoch: EpochId,
    done: &AtomicU64,
    waits: &Mutex<Vec<f64>>,
) -> Result<()> {
    let mut scene = Scene::new(1000 + n);
    for trip in 0..steps.div_ceil(TRIP) {
        let t = db.update(|d| {
            let source = d.source(&SourceSpec {
                name: format!("robô {n}"),
                domain: "carga".into(),
                without_people: false,
            })?;
            d.trajectory(&TrajectorySpec {
                source,
                key: format!("{trip}"),
                origin: Origin::Simulated,
                media: None,
            })
        })?;
        let out = ingest.writer(t)?.track(&TrackSpec {
            action_dim: 4,
            ..TrackSpec::new(epoch, Role::Shared, WEIGHTS)
        })?;
        for first in (0..TRIP.min(steps - trip * TRIP)).step_by(SEND as usize) {
            let batch: Vec<_> = (first..first + SEND)
                .map(|i| scene.next(((trip * TRIP + i) * 100_000) as i64))
                .collect();
            let start = Instant::now();
            let ticket = loop {
                match out.submit(first as u32, &batch) {
                    Err(Error::Busy { retry_after_ms }) => {
                        std::thread::sleep(Duration::from_millis(retry_after_ms.into()))
                    }
                    other => break other?,
                }
            };
            ticket
                .wait(Duration::from_secs(60))
                .expect("confirma em menos de um minuto")?;
            waits
                .lock()
                .unwrap()
                .push(start.elapsed().as_secs_f64() * 1e3);
            done.fetch_add(SEND, Relaxed);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = || Error::Invalid("uso: carga /pasta/no/disco passos".into());
    let dir = PathBuf::from(args.next().ok_or_else(usage)?).join("carga");
    let total: u64 = args.next().and_then(|n| n.parse().ok()).ok_or_else(usage)?;
    let (db, r) = Engine::open(Env::os(), &dir, Options::default())?;
    assert!(r.created, "{} já existe", dir.display());
    let db = Arc::new(db);

    let config = WatchdogConfig::default();
    let epoch = db.update(|d| d.epoch("carga", &space()))?;
    let reference = (0..40)
        .flat_map(|s| {
            let mut scene = Scene::new(s);
            (0..16).map(|_| scene.next(0)).collect::<Vec<_>>()
        })
        .collect();
    let check = check_reference(
        &config,
        db.snapshot().epoch_or(epoch)?,
        &[(Role::Shared, reference)],
    )?;
    assert!(check.passed, "{check:?}");
    db.update(|d| d.push(Event::EpochChecked(check)))?;

    let ingest = Ingest::new(db.clone(), Env::os(), IngestConfig::default())?;
    let committer = IngestWorker::start(ingest.clone()).expect("abre a linha");
    let env = Env::os();
    let watchdog = Arc::new(Watchdog::new(config, env.clock.clone()));
    let patrol = WatchdogWorker::start(watchdog, db.clone(), Duration::from_millis(500))
        .expect("abre a linha");

    let (done, waits) = (AtomicU64::new(0), Mutex::new(Vec::new()));
    let each = (total / ROBOTS).div_ceil(SEND) * SEND;
    println!(
        "| Passos | Passos/s | Resposta p50 / p99 / maior (ms) | Memória (MB) | À espera do vigia | Tabela (ms) | Índice, só o novo (ms) | Busca (ms) |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    let start = Instant::now();
    let space_key = SpaceKey {
        epoch,
        role: Role::Shared,
    };
    let policy = ReplayPolicy::uniform(16, 4);
    let mut index = VectorIndex::new(IndexOptions {
        step_stride: 1,
        threads: 2,
    })?;
    std::thread::scope(|s| -> Result<()> {
        let robots: Vec<_> = (0..ROBOTS)
            .map(|n| {
                let (db, ingest, done, waits) = (&db, &ingest, &done, &waits);
                s.spawn(move || robot(n, each, db, ingest, epoch, done, waits))
            })
            .collect();
        let (mut last, mut at) = (0, Instant::now());
        for tenth in 1..=10 {
            while done.load(Relaxed) < each * ROBOTS * tenth / 10
                && !robots.iter().any(|r| r.is_finished())
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            let now = done.load(Relaxed);
            let rate = (now - last) as f64 / at.elapsed().as_secs_f64();
            let mut w = std::mem::take(&mut *waits.lock().unwrap());
            let snap = db.snapshot();
            let t = Instant::now();
            let table = ReplayTable::from_catalog(&snap, db.log(), space_key, policy, None, &[]);
            let table_ms = t.elapsed().as_secs_f64() * 1e3;
            if let Ok(table) = &table {
                table.draw(Seed::from(1), tenth, 256)?;
            }
            let t = Instant::now();
            index.catch_up(&snap, db.log(), &*db)?;
            let index_ms = t.elapsed().as_secs_f64() * 1e3;
            let allowed = Allowed::healthy(&snap, epoch, Role::Shared, |_| true);
            let t = Instant::now();
            index.search(&Query {
                epoch,
                role: Role::Shared,
                vector: &[1.0; DIM],
                k: 10,
                min_gap: 16,
                snapshot: snap.lsn(),
                allow_stale: false,
                scope: Scope::Only(&|s| allowed.contains(s)),
            })?;
            let search_ms = t.elapsed().as_secs_f64() * 1e3;
            println!(
                "| {now} | {rate:.0} | {:.0} / {:.0} / {:.0} | {:.0} | {} | {table_ms:.1} | {index_ms:.0} | {search_ms:.1} |",
                percentile(&mut w, 0.5),
                percentile(&mut w, 0.99),
                percentile(&mut w, 1.0),
                memory_mb(),
                patrol.status().total.pending_steps,
            );
            (last, at) = (now, Instant::now());
        }
        for r in robots {
            r.join().expect("o robô não entra em pânico")?;
        }
        Ok(())
    })?;
    println!("\ngravação: {:.0} s", start.elapsed().as_secs_f64());

    let t = Instant::now();
    while patrol.status().total.pending_steps > 0 && t.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(100));
    }
    let st = patrol.status();
    println!(
        "vigia em dia {:.1} s depois: {} passos à espera, {} decisões",
        t.elapsed().as_secs_f64(),
        st.total.pending_steps,
        st.total.decisions
    );
    println!("memória com o índice: {:.0} MB", memory_mb());
    drop(index);
    println!("memória sem o índice: {:.0} MB", memory_mb());
    patrol.stop();
    patrol.join();
    ingest.close();
    committer.close();
    drop(ingest);
    println!("no disco: {:.0} MB", disk_mb(&dir));
    Arc::into_inner(db)
        .expect("ninguém mais usa o banco")
        .close()?;
    println!("memória com o banco fechado: {:.0} MB", memory_mb());

    for with in [true, false] {
        if !with {
            std::fs::remove_dir_all(dir.join("catalogo")).expect("a pasta é desta medida");
        }
        let before = memory_mb();
        let t = Instant::now();
        let (db, _) = Engine::open(Env::os(), &dir, Options::default())?;
        println!(
            "abrir {} checkpoint: {:.0} ms, e mais {:.0} MB",
            if with { "com" } else { "sem" },
            t.elapsed().as_secs_f64() * 1e3,
            memory_mb() - before
        );
        if !with {
            let t = Instant::now();
            let r = db.verify()?;
            println!(
                "conferir tudo: {:.1} s, {} problemas",
                t.elapsed().as_secs_f64(),
                r.problems.len()
            );
            assert!(r.is_ok());
        }
        db.close()?;
    }
    Ok(())
}
