//! Quanto custam a entrada e o vigia, e quanto o vigia erra em mundo inventado.
//!
//! ```text
//! cargo run --release -p jepa-ingest --example medir_entrada -- posto
//! cargo run --release -p jepa-ingest --example medir_entrada -- alarme
//! cargo run --release -p jepa-ingest --example medir_entrada -- entrada <pasta nova>
//! cargo run --release -p jepa-ingest --example medir_entrada -- curtas <pasta nova>
//! ```

#[path = "../tests/comum/mod.rs"]
mod comum;

use comum::{epoch_spec, squeeze, Bench};
use jepa_catalog::*;
use jepa_engine::{Engine, Options};
use jepa_ingest::watchdog::{effective_rank, Window};
use jepa_ingest::*;
use jepa_testkit::Rng;
use jepa_types::*;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["posto"] => rank(),
        ["alarme"] => alarms(),
        ["entrada", dir] => ingest(dir),
        ["curtas", dir] => short(dir),
        _ => eprintln!("diga: posto | alarme | entrada <pasta nova> | curtas <pasta nova>"),
    }
}

/// O vetor e a janela de referência: 1.024 números, 8.192 vetores.
fn rank() {
    let (d, n) = (1024, 8192);
    let mut rng = Rng::new(1);
    let mut gaussian = |n: usize| -> Vec<f32> { (0..n * d).map(|_| rng.normal() as f32).collect() };
    let healthy = gaussian(n);
    let t = Instant::now();
    let base = effective_rank(d, &healthy);
    let one = t.elapsed();
    println!(
        "posto efetivo, {n} vetores de {d}: {:.2} s em uma linha",
        one.as_secs_f64()
    );
    println!("{:<24}{:>8}{:>10}", "caso", "posto", "relação");
    println!("{:<24}{base:>8.1}{:>10.3}", "saudável", 1.0);
    for r in [4, 12, 64, 256, 512] {
        let mut x = gaussian(n);
        squeeze(d, r, &mut Rng::new(r as u64))(&mut x);
        let e = effective_rank(d, &x);
        println!(
            "{:<24}{e:>8.1}{:>10.3}",
            format!("posto {r}, girado"),
            e / base
        );
    }

    // O que se paga por passo, com todos os patches.
    let patches = 256;
    let steps: Vec<Vec<f32>> = (0..8).map(|_| gaussian(patches)).collect();
    let mut w = Window::new(d, patches, 4, n, 0.1, 1);
    let rounds = 400;
    let t = Instant::now();
    for i in 0..rounds {
        w.push(steps[i % steps.len()].clone(), vec![false; patches]);
    }
    let each = t.elapsed().as_secs_f64() / rounds as f64;
    println!("medir um passo de {patches} × {d}: {:.2} ms", each * 1e3);
    let window_steps = n as f64 / 4.0;
    let total = (each + one.as_secs_f64() / window_steps) * 10.0 * 100.0;
    println!("uma câmera a 10 passos por segundo, com o posto: {total:.2} % de um núcleo");
}

/// Câmeras com *encoder* bom, sementes diferentes: tudo o que for acusado é erro.
fn alarms() {
    let start = Instant::now();
    let (mut worlds, mut steps, mut suspect, mut quarantined) = (0u64, 0u64, 0u64, 0u64);
    while start.elapsed() < Duration::from_secs(45) {
        let found: Vec<(u64, u64, u64)> = std::thread::scope(|s| {
            let all: Vec<_> = (0..4)
                .map(|i| s.spawn(move || world(1000 + worlds + i)))
                .collect();
            all.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (n, a, b) in found {
            worlds += 1;
            steps += n;
            suspect += a;
            quarantined += b;
        }
    }
    println!("{worlds} mundos de 5 câmeras, {steps} passos");
    let share = |n: u64| 100.0 * n as f64 / steps as f64;
    println!(
        "acusados de suspeitos: {suspect} passos ({:.3} %)",
        share(suspect)
    );
    println!(
        "postos em quarentena: {quarantined} passos ({:.3} %)",
        share(quarantined)
    );
}

fn world(seed: u64) -> (u64, u64, u64) {
    let mut b = Bench::new(5, seed);
    b.run(1536, |_, _, _, _| {});
    b.watch();
    let snap = b.store.snapshot();
    let count = |h: Option<Health>| -> u64 {
        snap.segments(b.epoch, Role::Shared)
            .filter(|g| h.is_none_or(|h| g.segment.health == h))
            .map(|g| (g.segment.end - g.segment.first) as u64)
            .sum()
    };
    (
        count(None),
        count(Some(Health::Suspect)),
        count(Some(Health::Quarantined)),
    )
}

const GRID: (u16, u16) = (16, 16);
const LATENT: u32 = 1024;

/// Um banco novo no disco de verdade, com uma época pronta para receber dado.
fn bank(dir: &str, spec: &EpochSpec) -> (Arc<Engine>, EpochId) {
    let (db, report) = Engine::open(io::Env::os(), dir.as_ref(), Options::default()).unwrap();
    assert!(report.created, "a pasta já tem um banco");
    let epoch = db
        .update(|d| {
            let e = d.epoch("referência", spec)?;
            d.push(Event::EpochChecked(EpochCheck {
                epoch: e,
                passed: true,
                reasons: Reasons::default(),
                references: vec![(Role::Shared, Metrics::default())],
                actor: Actor::Person("medida".into()),
                note: String::new(),
            }))?;
            Ok(e)
        })
        .unwrap();
    (Arc::new(db), epoch)
}

fn open(db: &Engine, ingest: &Arc<Ingest>, epoch: EpochId, name: &str) -> TrackWriter {
    let t = db.update(|d| {
        let source = d.source(&SourceSpec {
            name: name.into(),
            domain: "medida".into(),
            without_people: true,
        })?;
        d.trajectory(&TrajectorySpec {
            source,
            key: "0".into(),
            origin: Origin::Simulated,
            media: None,
        })
    });
    let w = ingest.writer(t.unwrap()).unwrap();
    w.track(&TrackSpec::new(epoch, Role::Shared, [1; 32]))
        .unwrap()
}

/// Importar um acervo: trajetórias curtas, cada uma confirmada antes da próxima.
fn short(dir: &str) {
    const STEPS: u32 = 200;
    let (db, epoch) = bank(dir, &epoch_spec(1, 64));
    let ingest = Ingest::new(db.clone(), io::Env::os(), IngestConfig::default()).unwrap();
    let worker = IngestWorker::start(ingest.clone()).unwrap();
    let mut rng = Rng::new(1);
    let steps: Vec<StepInput> = (0..STEPS)
        .map(|_| {
            let z: Vec<f32> = (0..comum::PATCHES * 64)
                .map(|_| rng.normal() as f32)
                .collect();
            comum::input(&z)
        })
        .collect();
    println!(
        "{STEPS} passos de {} bytes por trajetória, confirmada antes da próxima",
        steps[0].patches.len()
    );
    for writers in [1, 8, 32] {
        let (t, each) = (Instant::now(), 200 / writers);
        std::thread::scope(|s| {
            for w in 0..writers {
                let (db, ingest, steps) = (&db, &ingest, &steps);
                s.spawn(move || {
                    for i in 0..each {
                        let track = open(db, ingest, epoch, &format!("{writers}/{w}/{i}"));
                        let ticket = track.submit(0, steps).unwrap();
                        drop(track);
                        ticket.wait(Duration::from_secs(60)).unwrap().unwrap();
                    }
                });
            }
        });
        println!(
            "{writers:>3} ao mesmo tempo: {:.0} trajetórias por segundo",
            f64::from(writers * each) / t.elapsed().as_secs_f64()
        );
    }
    worker.close();
}

/// O fluxo de referência no disco de verdade.
fn ingest(dir: &str) {
    let env = io::Env::os();
    let mut spec = epoch_spec(1, LATENT as usize);
    (spec.grid, spec.dtype) = (GRID, Dtype::F16);
    let (db, epoch) = bank(dir, &spec);
    let track = |ingest: &Arc<Ingest>, name: &str| open(&db, ingest, epoch, name);
    // Números ao acaso: nada que o disco ou a cifra possam encurtar.
    let mut rng = Rng::new(1);
    let steps: Vec<StepInput> = (0..8)
        .map(|_| {
            let mut patches = vec![0u8; spec.step_bytes()];
            rng.fill(&mut patches);
            // Sem NaN nem infinito: o expoente nunca é todo um.
            patches.chunks_exact_mut(2).for_each(|c| c[1] &= 0xbf);
            StepInput {
                patches,
                ..StepInput::default()
            }
        })
        .collect();
    let mb = spec.step_bytes() as f64 / 1e6;

    let ingest = Ingest::new(db.clone(), env, IngestConfig::default()).unwrap();
    let worker = IngestWorker::start(ingest.clone()).unwrap();
    let total = 3200u32;
    let t = Instant::now();
    std::thread::scope(|s| {
        for c in 0..4 {
            let (track, steps) = (track(&ingest, &format!("rápida {c}")), &steps);
            s.spawn(move || {
                let mut last = None;
                for i in 0..total / 4 {
                    let one = std::slice::from_ref(&steps[i as usize % 8]);
                    last = Some(loop {
                        match track.submit(i, one) {
                            Ok(k) => break k,
                            Err(Error::Busy { retry_after_ms }) => {
                                std::thread::sleep(Duration::from_millis(retry_after_ms))
                            }
                            Err(e) => panic!("{e}"),
                        }
                    });
                }
                last.unwrap()
                    .wait(Duration::from_secs(60))
                    .unwrap()
                    .unwrap();
            });
        }
    });
    let took = t.elapsed().as_secs_f64();
    println!(
        "4 câmeras o mais rápido que dá: {:.0} MB/s, até o disco ({:.0} MB em {took:.1} s)",
        total as f64 * mb / took,
        total as f64 * mb
    );
    println!("{:?}", ingest.status());

    // No ritmo de uma câmera, quanto demora a resposta.
    let mut waits: Vec<f64> = std::thread::scope(|s| {
        let all: Vec<_> = (0..8)
            .map(|c| {
                let (track, steps) = (track(&ingest, &format!("ao vivo {c}")), &steps);
                s.spawn(move || {
                    let start = Instant::now();
                    let mut out = Vec::new();
                    let mut tickets = Vec::new();
                    for i in 0..150u32 {
                        let due = Duration::from_millis(100 * i as u64 + 12 * c);
                        std::thread::sleep(due.saturating_sub(start.elapsed()));
                        let one = std::slice::from_ref(&steps[i as usize % 8]);
                        tickets.push((Instant::now(), track.submit(i, one).unwrap()));
                        tickets.retain(|(at, k)| match k.poll() {
                            None => true,
                            Some(r) => {
                                r.unwrap();
                                out.push(at.elapsed().as_secs_f64() * 1e3);
                                false
                            }
                        });
                    }
                    for (at, k) in tickets {
                        k.wait(Duration::from_secs(9)).unwrap().unwrap();
                        out.push(at.elapsed().as_secs_f64() * 1e3);
                    }
                    out
                })
            })
            .collect();
        all.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    waits.sort_by(f64::total_cmp);
    let at = |p: f64| waits[((waits.len() - 1) as f64 * p) as usize];
    println!(
        "8 câmeras a 10 passos por segundo ({:.0} MB/s): resposta vista em {:.0} ms na mediana, \
         {:.0} ms em 99 %, {:.0} ms no máximo (o cliente só olha a cada 100 ms)",
        80.0 * mb,
        at(0.5),
        at(0.99),
        at(1.0)
    );
    worker.close();
}
