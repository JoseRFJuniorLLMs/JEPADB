//! A cadeia inteira: um robô grava, o banco confirma, a máquina cai em qualquer
//! operação de disco, o banco volta, e o treinador recebe **os mesmos** passos, com
//! a ação e o peso de cada janela.
//!
//! ingestão → arquivos → commit → queda → recuperação → vigia → busca → replay
//!
//! Cada passo entregue é comparado com o que o mundo inventado tinha naquele
//! instante, e não com o que o banco diz ter.

use jepa_catalog::{Annotation, Event, Origin, Signal, SignalKey, Snapshot, SourceSpec};
use jepa_catalog::{TrackKey, TrajectorySpec};
use jepa_engine::{Engine, Options};
use jepa_index_vector::{Allowed, IndexOptions, Query, Scope, StepRef, VectorIndex};
use jepa_ingest::watchdog::check_reference;
use jepa_ingest::{Ingest, IngestConfig, TrackSpec, Watchdog, WatchdogConfig};
use jepa_replay::{ReplayPolicy, ReplayTable, Seed, SpaceKey};
use jepa_testkit::{crash_everywhere, CrashPlan, Fault, Machine, World, WorldSpec};
use jepa_testkit::{WorldStep, WorldTrajectory};
use jepa_types::*;
use jepa_wal::{LogOptions, MasterKey};
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, OnceLock};

type Checked<T = ()> = std::result::Result<T, String>;

const ROBOTS: usize = 4;
const WEIGHTS: [u8; 32] = [1; 32];

/// Os trajetos dos robôs, e mais alguns para o conjunto de referência da época.
fn world() -> &'static [WorldTrajectory] {
    static W: OnceLock<Vec<WorldTrajectory>> = OnceLock::new();
    W.get_or_init(|| {
        let spec = WorldSpec {
            latent_dim: 8,
            trajectories: ROBOTS + 12,
            steps: (24, 40),
            seek: 0.6,
            ..WorldSpec::default()
        };
        World::new(spec, 12).all()
    })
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
        latent_dim: 8,
        grid: (4, 4),
        tubelet: (1, 16, 16),
        dtype: Dtype::F32,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

fn watchdog(m: &Machine) -> Watchdog {
    let config = WatchdogConfig {
        window_vectors: 64,
        ..WatchdogConfig::default()
    };
    Watchdog::new(config, Arc::new(m.clock.clone()))
}

fn open(m: &Machine) -> Result<Arc<Engine>> {
    let options = Options {
        master_key: Some(MasterKey::new([3; 32])),
        log: LogOptions {
            segment_max_bytes: 6_000,
        },
        checkpoint_every: 5,
        background: false,
        ..Options::default()
    };
    Ok(Arc::new(
        Engine::open(m.env(), Path::new("/robo/banco"), options)?.0,
    ))
}

fn signal_key(bundle: BundleId) -> SignalKey {
    SignalKey {
        bundle,
        horizon: 1,
        mask_policy: "nenhuma".into(),
    }
}

/// O que o robô ouviu do banco: até que passo cada trajeto está gravado.
#[derive(Debug, Default)]
struct Told {
    steps: BTreeMap<TrajectoryId, u32>,
}

struct Setup {
    epoch: EpochId,
    bundle: BundleId,
    tracks: Vec<TrajectoryId>,
}

fn track(s: &Setup, trajectory: TrajectoryId) -> TrackKey {
    TrackKey {
        epoch: s.epoch,
        role: Role::Shared,
        trajectory,
    }
}

/// Registra modelo e trajetos. Repetir acha os mesmos.
fn setup(db: &Engine, m: &Machine) -> Result<Setup> {
    let (epoch, bundle) = db.update(|d| {
        let e = d.epoch("encoder congelado", &space())?;
        let models = BundleSpec {
            predictor_sha256: Some([7; 32]),
            runtime_sha256: None,
            action_schema_sha256: None,
            critic_sha256: None,
            max_horizon: 1,
        };
        Ok((e, d.bundle(e, &models)?))
    })?;
    let snap = db.snapshot();
    if snap.writable(epoch, Role::Shared).is_err() {
        let steps = world()[ROBOTS..].iter().flat_map(|t| &t.steps);
        let reference = steps.map(|s| s.to_input(Dtype::F32)).collect();
        let check = check_reference(
            watchdog(m).config(),
            snap.epoch_or(epoch)?,
            &[(Role::Shared, reference)],
        )?;
        assert!(check.passed, "o mundo é variado o bastante: {check:?}");
        db.update(|d| d.push(Event::EpochChecked(check)))?;
    }
    let tracks = db.update(|d| {
        (0..ROBOTS)
            .map(|i| {
                // Metade filma gente, e por isso é cifrada.
                let source = d.source(&SourceSpec {
                    name: format!("robô {}", i % 2),
                    domain: "bancada".into(),
                    without_people: i % 2 == 0,
                })?;
                d.trajectory(&TrajectorySpec {
                    source,
                    key: format!("trajeto {i}"),
                    origin: Origin::Simulated,
                    media: None,
                })
            })
            .collect()
    })?;
    Ok(Setup {
        epoch,
        bundle,
        tracks,
    })
}

/// Um turno de trabalho: cada robô manda mais 8 passos por vez, e o treinador
/// anota a surpresa do que já foi confirmado. Para no primeiro erro.
fn shift(m: &Machine, told: &mut Told) -> Result<()> {
    let db = open(m)?;
    let s = setup(&db, m)?;
    let ingest = Ingest::new(db.clone(), m.env(), IngestConfig::default())?;
    for _ in 0..2 {
        for (i, t) in s.tracks.iter().enumerate() {
            let all = &world()[i].steps;
            let out = ingest.writer(*t)?.track(&TrackSpec {
                action_dim: all[1].action_in.map_or(0, |a| a.len() as u16),
                bundle: s.bundle,
                ..TrackSpec::new(s.epoch, Role::Shared, WEIGHTS)
            })?;
            let from = out.next_step() as usize;
            let end = (from + 8).min(all.len());
            let steps: Vec<_> = all[from..end]
                .iter()
                .map(|s| s.to_input(Dtype::F32))
                .collect();
            if steps.is_empty() {
                continue;
            }
            let ticket = out.submit(from as u32, &steps)?;
            ingest.flush();
            let ack = ticket.poll().expect("depois do flush há resposta")?;
            told.steps.insert(*t, ack.steps.end);
            db.update(|d| {
                d.push(Event::Annotated(Annotation {
                    track: track(&s, *t),
                    key: signal_key(s.bundle),
                    first_step: from as u32,
                    signals: (from..end).map(|p| surprise(i, p)).collect(),
                }))
            })?;
        }
    }
    Ok(())
}

fn surprise(robot: usize, step: usize) -> Signal {
    Signal {
        surprise: if world()[robot].steps[step].truth.contact.is_some() {
            0.9
        } else {
            0.1
        },
        uncertainty: 0.5,
        ..Signal::NONE
    }
}

/// O passo que o banco deu é o que o mundo tinha?
fn same(got: &StepData, want: &WorldStep, at: &str) -> Checked {
    let bytes = want.to_input(Dtype::F32).patches;
    let ok = got.patches == bytes
        && got.ts_capture_us == want.ts_capture_us
        && got.action_in == want.action_in.map(Vec::from);
    ok.then_some(())
        .ok_or_else(|| format!("{at}: voltou {got:?}"))
}

/// Os passos gravados são os do mundo, e vieram todos?
fn same_steps(
    db: &Engine,
    snap: &Snapshot,
    track: TrackKey,
    robot: usize,
    steps: Range<u32>,
) -> Checked {
    let mut at = steps.start;
    for b in snap.blocks_in(track, steps.clone()) {
        let has = b.block.steps();
        let want = has.start.max(steps.start)..has.end.min(steps.end);
        let got = db.read_steps(&b.block, want, Want::ALL);
        for got in got.map_err(|e| e.to_string())? {
            let right = &world()[robot].steps[at as usize];
            same(&got, right, &format!("trajeto {robot}, passo {at}"))?;
            at += 1;
        }
    }
    (at == steps.end)
        .then_some(())
        .ok_or_else(|| format!("trajeto {robot}: pediu {steps:?} e parou em {at}"))
}

/// Reabre como quem chega para treinar, e confere tudo o que recebe.
fn train(m: &Machine, told: &Told) -> Checked {
    let e = |e: Error| e.to_string();
    let db = open(m).map_err(|e| format!("não reabriu: {e}"))?;
    let report = db.verify().map_err(e)?;
    if !report.is_ok() {
        return Err(format!("{:?}", report.problems));
    }
    let s = setup(&db, m).map_err(e)?;
    let robot = |t: TrajectoryId| s.tracks.iter().position(|x| *x == t).expect("é um deles");

    // Nada do que o robô ouviu como gravado faltou, e tudo o que está lá é o que ele
    // mandou.
    let snap = db.snapshot();
    for (i, t) in s.tracks.iter().enumerate() {
        let k = track(&s, *t);
        let end = snap.track(&k).map_or(0, |k| k.end);
        let said = told.steps.get(t).copied().unwrap_or(0);
        if end < said {
            return Err(format!("trajeto {i}: disse {said} passos e tem {end}"));
        }
        same_steps(&db, &snap, k, i, 0..end)?;
    }
    drop((snap, db));

    // O robô retoma de onde o banco diz que parou, e termina o trabalho.
    for _ in 0..3 {
        shift(m, &mut Told::default()).map_err(e)?;
    }
    let db = open(m).map_err(e)?;
    let snap = db.snapshot();
    for (i, t) in s.tracks.iter().enumerate() {
        let (got, all) = (snap.track(&track(&s, *t)), world()[i].steps.len() as u32);
        if got.map(|k| k.end) != Some(all) {
            return Err(format!("trajeto {i}: {all} passos no mundo e {got:?}"));
        }
    }

    // O vigia avalia o que chegou; só então entra no treino.
    let w = watchdog(m);
    // Uma ronda para ver que as câmeras pararam, e outra para juntar as sobras.
    for _ in 0..2 {
        w.run_once(&*db).map_err(e)?;
        m.clock.advance_us(10_000_000);
    }
    let pending = w.run_once(&*db).map_err(e)?.pending_steps;
    let snap = db.snapshot();
    let eligible: u64 = snap
        .segments(s.epoch, Role::Shared)
        .filter(|g| g.is_eligible())
        .map(|g| (g.segment.end - g.range().first) as u64)
        .sum();
    if pending > 0 || eligible == 0 {
        return Err(format!(
            "{pending} passos sem avaliar, {eligible} no treino"
        ));
    }

    // Lotes de janelas de 4 passos, com prioridade pela surpresa.
    let key = signal_key(s.bundle);
    let space = SpaceKey {
        epoch: s.epoch,
        role: Role::Shared,
    };
    let policy = ReplayPolicy::jepadb(4, 1);
    let table =
        ReplayTable::from_catalog(&snap, db.log(), space, policy, Some(&key), &[]).map_err(e)?;
    let batches: Vec<_> = (0..3)
        .map(|n| table.draw(Seed::from(42), n, 16))
        .collect::<Result<_>>()
        .map_err(e)?;
    for d in batches.iter().flat_map(|b| &b.draws) {
        if !(d.weight.is_finite() && d.weight > 0.0 && d.probability > 0.0) {
            return Err(format!("peso impossível: {d:?}"));
        }
        let (t, first) = (d.window.trajectory, d.window.first_step);
        same_steps(&db, &snap, track(&s, t), robot(t), first..first + 4)?;
    }
    db.update(|d| d.push(Event::ReplayDelivered(table.delivery([9; 16], &batches)?)))
        .map_err(e)?;

    // Quem viu uma cena acha a própria cena, e o que veio depois dela.
    let mut ix = VectorIndex::new(IndexOptions {
        step_stride: 1,
        threads: 1,
    })
    .map_err(e)?;
    let snap = db.snapshot();
    ix.catch_up(&snap, db.log(), &*db).map_err(e)?;
    let allowed = Allowed::healthy(&snap, s.epoch, Role::Shared, |_| true);
    let seen = batches[0].draws[0].window;
    let scene = &world()[robot(seen.trajectory)].steps[seen.first_step as usize].latents;
    let mean: Vec<f32> = (0..8)
        .map(|k| scene.iter().skip(k).step_by(8).sum::<f32>() / 16.0)
        .collect();
    let found = ix
        .search(&Query {
            epoch: s.epoch,
            role: Role::Shared,
            vector: &mean,
            k: 1,
            min_gap: 0,
            snapshot: snap.lsn(),
            allow_stale: false,
            scope: Scope::Only(&|s| allowed.contains(s)),
        })
        .map_err(e)?;
    let at = StepRef {
        trajectory: seen.trajectory,
        step: seen.first_step,
        slot: 0,
    };
    if !found.complete || found.hits.first().map(|h| h.at) != Some(at) {
        return Err(format!("procurou {at:?} e achou {found:?}"));
    }
    let next = allowed.follow(&snap, &*db, at, 3, Want::ALL).map_err(e)?;
    for (k, got) in next.steps.iter().enumerate() {
        let right = &world()[robot(at.trajectory)].steps[at.step as usize + k];
        same(got, right, "trecho achado")?;
    }
    drop(db);

    // Reabrir dá a mesma tabela: o treino continua do lote em que parou.
    let db = open(m).map_err(e)?;
    let snap = db.snapshot();
    let again = ReplayTable::from_catalog(&snap, db.log(), space, policy, Some(&key), &[]);
    let again = again
        .and_then(|t| t.draw(Seed::from(42), 2, 16))
        .map_err(e)?;
    if again.draws != batches[2].draws {
        return Err("o mesmo lote saiu outro depois de reabrir".into());
    }
    Ok(())
}

fn work(m: &Machine) -> Told {
    let mut told = Told::default();
    // Dois turnos: o segundo começa de onde o banco diz que o primeiro parou.
    for _ in 0..2 {
        let _ = shift(m, &mut told);
    }
    told
}

#[test]
fn da_camera_ao_treinador() {
    let m = Machine::new(1);
    let told = work(&m);
    let ends: Vec<u32> = told.steps.values().copied().collect();
    assert!(
        ends.len() == ROBOTS && ends.iter().all(|n| *n >= 24),
        "{ends:?}"
    );
    train(&m, &told).unwrap();
    train(&m, &told).unwrap();
}

fn with_crashes(stride: u64) {
    let plan = CrashPlan {
        faults: vec![Fault::Crash, Fault::Error],
        variants: 1,
        stride,
        ..CrashPlan::default()
    };
    let r = crash_everywhere(&plan, work, train).unwrap_or_else(|f| panic!("{f}"));
    println!("{r:?}");
    assert!(r.ops > 300 && r.crashes >= 4 * (r.ops / stride), "{r:?}");
}

#[test]
fn da_camera_ao_treinador_com_queda() {
    with_crashes(4);
}

/// Todas as operações: perto de 45 segundos em 4 núcleos.
#[test]
#[ignore = "demorado: cargo test -p jepa-testkit --test cadeia -- --ignored"]
fn da_camera_ao_treinador_com_queda_em_cada_operacao() {
    with_crashes(1);
}
