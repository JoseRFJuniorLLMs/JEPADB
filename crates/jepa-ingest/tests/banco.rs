//! A entrada e o vigia sobre o banco de verdade, com disco que falha e máquina que
//! cai em cada operação.

mod comum;
use comum::{config, epoch_spec, input, Encoder, Scene, DIM, PATCHES};
use jepa_catalog::*;
use jepa_engine::{Engine, Options};
use jepa_ingest::watchdog::check_reference;
use jepa_ingest::*;
use jepa_testkit::{crash_everywhere, CrashPlan, Fault, Machine, Rng};
use jepa_types::*;
use jepa_wal::{LogOptions, MasterKey};
use std::path::Path;
use std::sync::Arc;

const SMALL: usize = 4;

fn open(m: &Machine) -> Result<Arc<Engine>> {
    let options = Options {
        master_key: Some(MasterKey::new([3; 32])),
        log: LogOptions {
            segment_max_bytes: 4000,
        },
        storage: jepa_storage::Options {
            shard_max_bytes: 20_000,
            ..jepa_storage::Options::default()
        },
        checkpoint_every: 4,
        background: false,
        ..Options::default()
    };
    Engine::open(m.env(), Path::new("/dados"), options).map(|(e, _)| Arc::new(e))
}

/// Uma época ativa e uma câmera, com ou sem pessoas.
fn camera(db: &Engine, name: &str, dim: usize) -> Result<(EpochId, TrajectoryId)> {
    db.update(|d| {
        let e = d.epoch("época", &epoch_spec(1, dim))?;
        if d.snapshot().epoch_or(e)?.state == EpochState::Registered {
            d.push(Event::EpochChecked(EpochCheck {
                epoch: e,
                passed: true,
                reasons: Reasons::default().with(Reason::Passed),
                references: vec![(Role::Shared, Metrics::default())],
                actor: Actor::Watchdog(1),
                note: String::new(),
            }))?;
        }
        let source = d.source(&SourceSpec {
            name: name.into(),
            domain: "rua".into(),
            without_people: name == "deserto",
        })?;
        let t = d.trajectory(&TrajectorySpec {
            source,
            key: "0".into(),
            origin: Origin::Observed,
            media: None,
        })?;
        Ok((e, t))
    })
}

/// O passo `i` da trajetória `t`, sempre o mesmo.
fn step(t: TrajectoryId, i: u32) -> StepInput {
    let mut rng = Rng::new(t.0 * 1000 + i as u64);
    if i % 11 == 10 {
        return StepInput {
            ts_capture_us: i as i64,
            absent: vec![true; PATCHES],
            ..StepInput::default()
        };
    }
    let z: Vec<f32> = (0..PATCHES * SMALL).map(|_| rng.normal() as f32).collect();
    StepInput {
        ts_capture_us: i as i64,
        ..input(&z)
    }
}

fn steps(t: TrajectoryId, r: std::ops::Range<u32>) -> Vec<StepInput> {
    r.map(|i| step(t, i)).collect()
}

/// Até que passo cada trajetória foi dada por gravada.
#[derive(Debug, Default)]
struct Told(Vec<(TrajectoryId, u32)>);

impl Told {
    fn say(&mut self, t: TrajectoryId, end: u32) {
        match self.0.iter_mut().find(|(x, _)| *x == t) {
            Some((_, e)) => *e = end.max(*e),
            None => self.0.push((t, end)),
        }
    }
}

/// Duas câmeras gravam, com um cliente que insiste: a cada erro ele abre a trilha
/// de novo e reenvia desde um pouco antes do que sabe estar gravado.
fn record(m: &Machine, told: &mut Told) -> Result<()> {
    let db = open(m)?;
    let config = IngestConfig {
        max_block_steps: 3,
        ..IngestConfig::default()
    };
    let ingest = Ingest::new(db.clone(), m.env(), config)?;
    for name in ["deserto", "rua"] {
        let (e, t) = camera(&db, name, SMALL)?;
        let spec = TrackSpec::new(e, Role::Shared, [1; 32]);
        for _ in 0..3 {
            let track = ingest.writer(t)?.track(&spec)?;
            let from = track.next_step().saturating_sub(2);
            let tickets = [
                track.submit(from, &steps(t, from..from + 7))?,
                track.submit(from + 7, &steps(t, from + 7..from + 9))?,
            ];
            ingest.flush();
            for k in tickets {
                match k.poll().expect("depois do flush há resposta") {
                    Ok(a) => told.say(t, a.steps.end),
                    Err(_) => break,
                }
            }
        }
    }
    Ok(())
}

fn check(m: &Machine, told: &Told) -> std::result::Result<(), String> {
    let db = open(m).map_err(|e| format!("não reabriu: {e}"))?;
    let report = db.verify().map_err(|e| e.to_string())?;
    if !report.is_ok() {
        return Err(format!("{report:?}"));
    }
    let snap = db.snapshot();
    for t in snap.trajectories() {
        let track = snap.tracks_of(t.id).next();
        let end = track.and_then(|k| snap.track(&k)).map_or(0, |k| k.end);
        let said = told.0.iter().find(|(x, _)| *x == t.id).map_or(0, |x| x.1);
        if end < said {
            return Err(format!("{}: disse {said} e tem {end}", t.id));
        }
        let Some(track) = track else { continue };
        let mut at = 0;
        for b in snap.blocks_in(track, 0..end) {
            let read = db.read_steps(&b.block, b.block.steps(), Want::ALL);
            for d in read.map_err(|e| e.to_string())? {
                let want = step(t.id, at);
                let gap = want.patches.is_empty();
                if d.ts_capture_us != at as i64 || (!gap && d.patches != want.patches) {
                    return Err(format!("{}: passo {at} trocado", t.id));
                }
                at += 1;
            }
        }
        if at != end {
            return Err(format!("{}: {at} passos, de {end}", t.id));
        }
    }
    drop(db);
    // E o banco continua servindo: reenviar tudo desde o começo é aceito, e grava
    // só o que faltava.
    let db = open(m).map_err(|e| e.to_string())?;
    let (e, t) = camera(&db, "rua", SMALL).map_err(|e| e.to_string())?;
    let ingest = Ingest::new(db.clone(), m.env(), IngestConfig::default()).unwrap();
    let again = || -> Result<Ack> {
        let track = ingest
            .writer(t)?
            .track(&TrackSpec::new(e, Role::Shared, [1; 32]))?;
        let k = track.submit(0, &steps(t, 0..40))?;
        ingest.flush();
        k.poll().expect("há resposta")
    };
    let ack = again().map_err(|e| format!("reenvio: {e}"))?;
    (ack.steps == (0..40))
        .then_some(())
        .ok_or_else(|| format!("{ack:?}"))
}

fn everywhere(faults: Vec<Fault>, short_io: f64, variants: u64) {
    let plan = CrashPlan {
        faults,
        short_io,
        variants,
        ..CrashPlan::default()
    };
    // O cliente começa de novo quando o banco cai debaixo dele.
    let work = |m: &Machine| {
        let mut told = Told::default();
        for _ in 0..2 {
            let _ = record(m, &mut told);
        }
        told
    };
    let r = crash_everywhere(&plan, work, check).unwrap_or_else(|f| panic!("{f}"));
    println!("{r:?}");
    assert!(r.ops > 100, "{r:?}");
}

#[test]
fn jepa_0001_r1_queda_em_cada_operacao_com_reenvio() {
    everywhere(vec![Fault::Crash], 0.0, 2);
}

#[test]
fn jepa_0001_r1_erro_e_disco_cheio_em_cada_operacao_com_reenvio() {
    everywhere(vec![Fault::Error, Fault::Full], 0.2, 1);
}

/// O vigia lê o que a entrada gravou, cifrado, e a decisão volta do disco.
#[test]
fn jepa_0006_r5_do_passo_a_decisao_no_banco_de_verdade() {
    let m = Machine::new(5);
    let db = open(&m).unwrap();
    let mut rng = Rng::new(5);
    let encoder = Encoder::new(DIM, &mut rng);
    let c = config();
    let e = db
        .update(|d| d.epoch("época", &epoch_spec(1, DIM)))
        .unwrap();
    let reference: Vec<StepInput> = comum::reference(&encoder, 128, &mut rng)
        .iter()
        .map(|z| input(z))
        .collect();
    let check = {
        let snap = db.snapshot();
        check_reference(&c, snap.epoch(e).unwrap(), &[(Role::Shared, reference)]).unwrap()
    };
    db.update(|d| d.push(Event::EpochChecked(check))).unwrap();

    let ingest = Ingest::new(db.clone(), m.env(), IngestConfig::default()).unwrap();
    let mut tracks = Vec::new();
    for name in ["rua", "deserto", "praça"] {
        let (_, t) = camera(&db, name, DIM).unwrap();
        let w = ingest.writer(t).unwrap();
        let track = w.track(&TrackSpec::new(e, Role::Shared, [1; 32])).unwrap();
        tracks.push((track, Scene::new(DIM, rng.fork())));
    }
    // Da metade em diante o encoder dá sempre o mesmo vetor.
    let same = vec![0.7f32; PATCHES * DIM];
    for first in (0..1024u32).step_by(32) {
        for (track, scene) in &mut tracks {
            let all: Vec<StepInput> = (0..32)
                .map(|_| encoder.encode(&scene.next()))
                .map(|z| input(if first < 512 { &z } else { &same }))
                .collect();
            drop(track.submit(first, &all).unwrap());
        }
        ingest.flush();
    }
    let snap = db.snapshot();
    assert_eq!(
        snap.segments(e, Role::Shared)
            .filter(|g| g.is_eligible())
            .count(),
        0
    );

    let watchdog = Watchdog::new(c, Arc::new(m.clock.clone()));
    watchdog.run_once(&*db).unwrap();
    m.clock.advance_us(10_000_000);
    let report = watchdog.run_once(&*db).unwrap();
    assert_eq!(report.pending_steps, 0);
    drop((ingest, tracks));
    let hash = db.snapshot().state_hash();
    drop(db);

    let db = open(&m).unwrap();
    assert_eq!(db.snapshot().state_hash(), hash);
    let snap = db.snapshot();
    for g in snap.segments(e, Role::Shared) {
        let good = g.segment.end <= 512;
        let want = if good {
            Health::Healthy
        } else {
            Health::Quarantined
        };
        assert_eq!(g.segment.health, want, "{:?}", g.range());
    }
    assert!(db.verify().unwrap().is_ok());
}
