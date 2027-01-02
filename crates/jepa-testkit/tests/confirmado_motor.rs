//! As cinco situações de `confirmado_log.rs`, agora no banco inteiro: passos que
//! receberam "gravado" são relidos depois de cada desastre, com ação e tudo.

use jepa_catalog::{
    Actor, EpochCheck, Event, Metrics, Origin, Reasons, SourceSpec, TrajectorySpec,
};
use jepa_engine::{Engine, NewBlock, OpenReport, Options};
use jepa_format::{BlockBuilder, BlockSpec};
use jepa_testkit::{
    crash_everywhere, Crash, CrashPlan, Fault, Machine, Rng, World, WorldSpec, WorldTrajectory,
};
use jepa_types::{
    BlockReader, BlockRef, Dtype, EncoderId, EpochId, EpochSpec, Metric, Normalization, Result,
    Role, TrajectoryId, Want,
};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const DIR: &str = "/banco";
const PER_BLOCK: usize = 4;
const SEEDS: u64 = 24;

fn world() -> &'static WorldTrajectory {
    static W: OnceLock<WorldTrajectory> = OnceLock::new();
    W.get_or_init(|| {
        let spec = WorldSpec {
            grid: (2, 2),
            latent_dim: 8,
            trajectories: 1,
            steps: (64, 64),
            ..WorldSpec::default()
        };
        World::new(spec, 1).trajectory(0)
    })
}

fn space() -> EpochSpec {
    let encoder = EncoderId {
        weights_sha256: [3; 32],
        license: "MIT".into(),
        ema_of: None,
    };
    EpochSpec {
        context_encoder: encoder.clone(),
        target_encoder: encoder,
        preprocess_sha256: [0; 32],
        normalization: Normalization::LayerNorm,
        latent_dim: 8,
        grid: (2, 2),
        tubelet: (1, 16, 16),
        dtype: Dtype::F16,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

fn open(m: &Machine) -> Result<Engine> {
    Ok(open_with_report(m)?.0)
}

fn open_with_report(m: &Machine) -> Result<(Engine, OpenReport)> {
    let options = Options {
        background: false,
        checkpoint_every: 4,
        ..Options::default()
    };
    Engine::open(m.env(), Path::new(DIR), options)
}

#[derive(Clone, Copy)]
struct Track {
    epoch: EpochId,
    trajectory: TrajectoryId,
    token: u64,
}

/// Semente par: dados em claro. Ímpar: fonte com pessoas, cifrada.
fn track(db: &Engine, seed: u64) -> Result<Track> {
    db.update(|d| {
        let epoch = d.epoch("teste", &space())?;
        if d.snapshot().epoch_or(epoch)?.checks.is_empty() {
            d.push(Event::EpochChecked(EpochCheck {
                epoch,
                passed: true,
                reasons: Reasons::default(),
                references: vec![(Role::Shared, Metrics::default())],
                actor: Actor::Person("teste".into()),
                note: String::new(),
            }))?;
        }
        let source = d.source(&SourceSpec {
            name: "fonte".into(),
            domain: "teste".into(),
            without_people: seed.is_multiple_of(2),
        })?;
        let trajectory = d.trajectory(&TrajectorySpec {
            source,
            key: "a".into(),
            origin: Origin::Simulated,
            media: None,
        })?;
        let token = d.writer(trajectory)?;
        Ok(Track {
            epoch,
            trajectory,
            token,
        })
    })
}

/// Grava o bloco de número `k`. Só volta com a referência se o banco confirmou.
fn block(db: &Engine, t: Track, k: usize) -> Result<BlockRef> {
    let first = k * PER_BLOCK;
    let mut b = BlockBuilder::new(BlockSpec {
        trajectory: t.trajectory,
        first_step: first as u32,
        action_dim: 2,
        ..BlockSpec::new(t.epoch, &space(), Role::Shared)
    })?;
    for s in &world().steps[first..first + PER_BLOCK] {
        b.push(&s.to_input(Dtype::F16))?;
    }
    let block = match db.cipher(t.trajectory)? {
        Some(c) => b.finish_sealed(c.as_ref(), &jepa_types::io::OsEntropy)?,
        None => b.finish()?,
    };
    let done = db.commit(vec![NewBlock {
        block,
        writer_token: t.token,
    }]);
    Ok(done.into_iter().next().expect("um por bloco")?.block)
}

/// Os blocos confirmados estão todos no banco, e cada passo é o que foi mandado.
fn all_there(db: &Engine, blocks: &[BlockRef]) -> std::result::Result<(), String> {
    for (k, b) in blocks.iter().enumerate() {
        let steps = b.steps();
        let snap = db.snapshot();
        let track = jepa_catalog::TrackKey::of(b);
        let entry = snap
            .block_at(track, steps.start)
            .ok_or_else(|| format!("o bloco {k}, confirmado, sumiu do catálogo"))?;
        let got = db
            .read_steps(&entry.block, steps.clone(), Want::ALL)
            .map_err(|e| format!("o bloco {k}, confirmado, não se lê: {e}"))?;
        for (i, g) in steps.zip(got) {
            let want = world().steps[i as usize].to_input(Dtype::F16);
            if g.patches != want.patches
                || g.action_in != want.action_in
                || g.ts_capture_us != want.ts_capture_us
            {
                return Err(format!("o passo {i} voltou diferente"));
            }
        }
    }
    Ok(())
}

/// Um banco com `n` blocos confirmados.
fn with_blocks(m: &Machine, n: usize) -> Vec<BlockRef> {
    let db = open(m).unwrap();
    let t = track(&db, m.seed).unwrap();
    (0..n).map(|k| block(&db, t, k).unwrap()).collect()
}

/// 1. A energia cai logo depois da resposta.
#[test]
fn queda_logo_depois_da_resposta() {
    for seed in 0..SEEDS {
        for crash in [Crash::Process, Crash::Power] {
            let m = Machine::new(seed);
            let done = with_blocks(&m, 1 + seed as usize % 6);
            m.disk.reboot(crash);
            let db = open(&m).unwrap();
            all_there(&db, &done).unwrap();
            let r = db.verify().unwrap();
            assert!(
                r.is_ok() && r.blocks == done.len() as u64,
                "semente {seed}: {r:?}"
            );
        }
    }
}

/// 1b. O mesmo em **cada** operação de disco, e de novo na reabertura.
#[test]
fn jepa_0001_r1_queda_em_cada_operacao_do_banco() {
    let plan = CrashPlan {
        faults: vec![Fault::Crash, Fault::Error],
        variants: 2,
        ..CrashPlan::default()
    };
    let report = crash_everywhere(
        &plan,
        |m| {
            let Ok(db) = open(m) else { return Vec::new() };
            let Ok(t) = track(&db, m.seed) else {
                return Vec::new();
            };
            (0..6).map_while(|k| block(&db, t, k).ok()).collect()
        },
        |m, done| {
            let db = open(m).map_err(|e| format!("não abriu: {e}"))?;
            all_there(&db, done)?;
            let r = db.verify().map_err(|e| e.to_string())?;
            r.is_ok()
                .then_some(())
                .ok_or_else(|| format!("não confere: {:?}", r.problems))
        },
    )
    .unwrap();
    assert!(report.ops > 60, "{report:?}");
}

/// O último arquivo de um tipo, e o tamanho dele.
fn last_file(m: &Machine, ext: &str) -> (PathBuf, u64) {
    m.disk
        .files()
        .into_iter()
        .rfind(|(p, _)| {
            p.extension().is_some_and(|e| e == ext) && !p.to_string_lossy().contains("quarentena")
        })
        .unwrap_or_else(|| panic!("nenhum .{ext} em {:?}", m.disk.files()))
}

/// 2. O último registro confirmado se estraga: no log, ou no arquivo de blocos. O
///    banco recusa abrir, ou abre e **diz** o que se perdeu; nunca responde com outra
///    coisa nem finge que está tudo bem.
#[test]
fn ultimo_confirmado_estragado() {
    for seed in 0..SEEDS {
        for ext in ["jpl", "jps"] {
            let m = Machine::new(seed);
            with_blocks(&m, 2);
            let before = last_file(&m, ext).1;
            let done = {
                let db = open(&m).unwrap();
                let t = track(&db, seed).unwrap();
                let mut all = with_blocks_from(&db, t, 2, 1);
                all.insert(0, block_ref(&db, t, 0));
                all.insert(1, block_ref(&db, t, 1));
                all
            };
            let (path, end) = last_file(&m, ext);
            // Cabeçalho, tabela ou corpo do que entrou por último. Nos blocos, o
            // preenchimento até múltiplo de 4.096 não guarda nada.
            let last = done.last().unwrap();
            let (from, len) = if ext == "jps" {
                (last.addr.offset, last.addr.len)
            } else {
                (before.min(end - 1), 0)
            };
            let len = if len == 0 { end - from } else { len };
            let at = from + Rng::new(seed).below(len);
            m.disk.flip_bit(&path, at, (seed % 8) as u8).unwrap();
            match open(&m) {
                Err(e) => assert!(
                    matches!(e.code(), "JEPA_E_CORRUPT" | "JEPA_E_FORMAT"),
                    "{e}"
                ),
                Ok(db) => {
                    all_there(&db, &done[..2]).unwrap();
                    let silent = all_there(&db, &done).is_err() && db.verify().unwrap().is_ok();
                    assert!(
                        !silent,
                        "semente {seed}, {ext}, byte {at}: perdeu o último bloco e não disse"
                    );
                }
            }
        }
    }
}

fn with_blocks_from(db: &Engine, t: Track, from: usize, n: usize) -> Vec<BlockRef> {
    (from..from + n).map(|k| block(db, t, k).unwrap()).collect()
}

fn block_ref(db: &Engine, t: Track, k: usize) -> BlockRef {
    let key = jepa_catalog::TrackKey {
        epoch: t.epoch,
        role: Role::Shared,
        trajectory: t.trajectory,
    };
    db.snapshot()
        .block_at(key, (k * PER_BLOCK) as u32)
        .unwrap()
        .block
}

/// 3. Um `fsync` falha, e o processo morre em seguida. O que foi confirmado antes
///    fica, e o banco não confirma mais nada até reabrir.
#[test]
fn fsync_que_falha_e_morte_do_processo() {
    for seed in 0..SEEDS {
        let m = Machine::new(seed);
        let mut done = with_blocks(&m, 2);
        {
            let db = open(&m).unwrap();
            let t = track(&db, seed).unwrap();
            // Uma das operações de disco deste commit falha: a escrita do bloco, o
            // `fsync` dele, o registro no log ou o `fsync` do log.
            m.disk.plan(1 + seed % 5, Fault::Error);
            match block(&db, t, 2) {
                Ok(b) => done.push(b),
                Err(e) => assert_ne!(e.code(), "JEPA_E_CONFLICT", "{e}"),
            }
        }
        m.disk.power_off();
        m.disk.reboot(Crash::Process);
        let shown = open(&m).unwrap().snapshot().lsn();
        m.disk.power_off();
        m.disk.reboot(Crash::Power);
        let db = open(&m).unwrap();
        assert_eq!(
            db.snapshot().lsn(),
            shown,
            "semente {seed}: o que a reabertura mostrou sumiu"
        );
        all_there(&db, &done).unwrap();
        assert!(db.verify().unwrap().is_ok());
    }
}

/// 4. Falta energia, o banco reabre, grava, e falta energia de novo, várias vezes.
#[test]
fn jepa_0008_r7_reabrir_e_faltar_energia_de_novo() {
    for seed in 0..SEEDS {
        let m = Machine::new(seed);
        let mut done = Vec::new();
        for round in 0..6u64 {
            {
                let db = open(&m).unwrap();
                all_there(&db, &done)
                    .unwrap_or_else(|e| panic!("semente {seed}, volta {round}: {e}"));
                if (seed + round) % 3 != 0 {
                    let t = track(&db, seed).unwrap();
                    done.push(block(&db, t, done.len()).unwrap());
                }
            }
            m.disk.power_off();
            m.disk.reboot(Crash::Power);
        }
        let db = open(&m).unwrap();
        all_there(&db, &done).unwrap();
        assert_eq!(db.log().durable(), db.snapshot().lsn());
    }
}

/// 5. A marca de durabilidade e o último registro do log se estragam juntos.
///
/// Como em `confirmado_log.rs`: o banco pode abrir sem o último bloco, mas então a
/// abertura diz depois de que LSN não garante nada.
#[test]
fn marca_e_ultimo_registro_estragados_juntos() {
    for seed in 0..4 * SEEDS {
        let m = Machine::new(seed);
        with_blocks(&m, 2);
        let before = last_file(&m, "jpl").1;
        let done = {
            let db = open(&m).unwrap();
            let t = track(&db, seed).unwrap();
            let last = block(&db, t, 2).unwrap();
            vec![block_ref(&db, t, 0), block_ref(&db, t, 1), last]
        };
        let (path, end) = last_file(&m, "jpl");
        let at = before + Rng::new(seed).below(end - before);
        m.disk.flip_bit(&path, at, (seed % 8) as u8).unwrap();
        let (mark, size) = last_file(&m, "jpd");
        m.disk
            .flip_bit(&mark, seed % size, (seed % 8) as u8)
            .unwrap();
        match open_with_report(&m) {
            Err(e) => assert!(
                matches!(e.code(), "JEPA_E_CORRUPT" | "JEPA_E_FORMAT"),
                "{e}"
            ),
            Ok((db, report)) => {
                let silent = all_there(&db, &done).is_err()
                    && report.unproven_after != Some(db.snapshot().lsn());
                assert!(
                    !silent,
                    "semente {seed}, byte {at}: perdeu o último bloco e não disse"
                );
            }
        }
    }
}
