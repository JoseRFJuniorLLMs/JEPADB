//! O que os testes da crate dividem: um banco pequeno, e passos cujo conteúdo se
//! refaz a partir da trajetória e do número do passo.
#![allow(dead_code)]

pub mod para;

use jepa_catalog::{
    Actor, EpochCheck, EpochState, Event, Metrics, Origin, Reasons, SourceSpec, TrajectorySpec,
};
use jepa_engine::{Committed, Engine, NewBlock, Options};
use jepa_format::{BlockBuilder, BlockSpec, EncodedBlock};
use jepa_types::{
    BlockId, BlockReader, BlockRef, BundleId, BundleSpec, Dtype, EncoderId, Env, EpochId,
    EpochSpec, Error, Metric, Normalization, Result, Role, StepInput, TrajectoryId, Want,
};
use jepa_wal::{LogOptions, MasterKey};
use std::path::Path;

pub const DIR: &str = "/dados/banco";

/// Arquivos pequenos e *checkpoint* a cada três registros, na mesma linha de
/// execução: tudo o que é raro em produção acontece muito aqui.
pub fn opcoes() -> Options {
    Options {
        master_key: Some(MasterKey::new([0x5a; 32])),
        log: LogOptions {
            segment_max_bytes: 3_000,
        },
        storage: jepa_storage::Options {
            shard_max_bytes: 12_000,
            max_open_files: 2,
            gc_grace_s: 10,
        },
        checkpoint_every: 3,
        checkpoints_kept: 2,
        background: false,
    }
}

pub fn abre(env: Env) -> Result<Engine> {
    Ok(Engine::open(env, Path::new(DIR), opcoes())?.0)
}

pub fn espaco(peso: u8) -> EpochSpec {
    let e = EncoderId {
        weights_sha256: [peso; 32],
        license: "MIT".into(),
        ema_of: None,
    };
    EpochSpec {
        context_encoder: e.clone(),
        target_encoder: e,
        preprocess_sha256: [9; 32],
        normalization: Normalization::None,
        latent_dim: 6,
        grid: (2, 2),
        tubelet: (1, 16, 16),
        dtype: Dtype::F32,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

/// O que um escritor precisa saber para gravar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trilha {
    pub epoca: EpochId,
    pub bundle: BundleId,
    pub t: TrajectoryId,
    pub token: u64,
}

/// Registra a época e abre uma trajetória, em um registro só. Repetir acha as
/// mesmas e assume a escrita.
pub fn trilha(db: &Engine, nome: &str, sem_pessoas: bool) -> Result<Trilha> {
    db.update(|d| {
        let epoca = d.epoch("teste", &espaco(1))?;
        if d.snapshot().epoch_or(epoca)?.state == EpochState::Registered {
            // A referência que o `jepa-ingest` mede; aqui basta uma que passe.
            d.push(Event::EpochChecked(EpochCheck {
                epoch: epoca,
                passed: true,
                reasons: Reasons::default(),
                references: vec![(Role::Shared, Metrics::default())],
                actor: Actor::Watchdog(1),
                note: String::new(),
            }))?;
        }
        let bundle = d.bundle(
            epoca,
            &BundleSpec {
                predictor_sha256: None,
                runtime_sha256: None,
                action_schema_sha256: None,
                critic_sha256: None,
                max_horizon: 1,
            },
        )?;
        let source = d.source(&SourceSpec {
            name: if sem_pessoas { "simulador" } else { "sala" }.into(),
            domain: "teste".into(),
            without_people: sem_pessoas,
        })?;
        let t = d.trajectory(&TrajectorySpec {
            source,
            key: nome.into(),
            origin: Origin::Observed,
            media: None,
        })?;
        Ok(Trilha {
            epoca,
            bundle,
            t,
            token: d.writer(t)?,
        })
    })
}

/// O vetor de cada passo, igual em toda parte.
pub fn vetores(t: TrajectoryId, passo: u32) -> Vec<f32> {
    (0..24)
        .map(|k| ((t.0 * 7919 + passo as u64 * 104_729 + k * 31) % 2003) as f32 / 1000.0 - 1.0)
        .collect()
}

pub fn bloco(db: &Engine, x: &Trilha, passos: std::ops::Range<u32>) -> Result<EncodedBlock> {
    let env = jepa_types::io::OsEntropy;
    let mut acaso = [0u8; 10];
    acaso[..4].copy_from_slice(&passos.start.to_le_bytes());
    acaso[4] = x.t.0 as u8;
    let mut b = BlockBuilder::new(BlockSpec {
        block: BlockId::new(1_767_225_600_000_000, acaso),
        trajectory: x.t,
        first_step: passos.start,
        bundle: x.bundle,
        action_dim: 1,
        ..BlockSpec::new(x.epoca, &espaco(1), Role::Shared)
    })?;
    for p in passos {
        let buraco = p % 11 == 10;
        b.push(&StepInput {
            ts_capture_us: p as i64 * 100_000,
            patches: match buraco {
                true => Vec::new(),
                false => vetores(x.t, p)
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            },
            absent: vec![buraco; 4],
            action_in: Some(vec![p as f32]),
            ..StepInput::default()
        })?;
    }
    match db.cipher(x.t)? {
        Some(c) => b.finish_sealed(&*c, &env),
        None => b.finish(),
    }
}

/// Codifica e grava um bloco.
pub fn grava(db: &Engine, x: &Trilha, passos: std::ops::Range<u32>) -> Result<Committed> {
    let n = NewBlock {
        block: bloco(db, x, passos)?,
        writer_token: x.token,
    };
    db.commit(vec![n]).remove(0)
}

/// Lê o bloco inteiro e compara cada passo com o que se sabe que foi gravado.
pub fn confere(db: &Engine, b: &BlockRef) -> std::result::Result<(), String> {
    let passos = db
        .read_steps(b, b.steps(), Want::ALL)
        .map_err(|e| format!("ler {:?} de {}: {e}", b.steps(), b.trajectory))?;
    for (p, d) in b.steps().zip(&passos) {
        let buraco = p % 11 == 10;
        let quero: Vec<u8> = vetores(b.trajectory, p)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let certo = d.step_index == p
            && d.ts_capture_us == p as i64 * 100_000
            && d.absent == vec![buraco; 4]
            && d.action_in == Some(vec![p as f32])
            && (buraco || d.patches == quero);
        if !certo || passos.len() != b.steps().len() {
            return Err(format!(
                "o passo {p} de {} voltou outro: {d:?}",
                b.trajectory
            ));
        }
    }
    Ok(())
}

pub fn sem_problemas(db: &Engine) -> std::result::Result<(), String> {
    let r = db.verify().map_err(|e| e.to_string())?;
    match r.is_ok() {
        true => Ok(()),
        false => Err(format!("a conferência achou: {:?}", r.problems)),
    }
}

pub fn codigo<T: std::fmt::Debug>(r: std::result::Result<T, Error>) -> &'static str {
    r.unwrap_err().code()
}

/// Quem manda apagar nos testes.
#[allow(dead_code)]
pub fn quem() -> Actor {
    Actor::Person("Ana".into())
}
