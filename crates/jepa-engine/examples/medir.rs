//! Mede o que custa confirmar no disco desta máquina.
//!
//! ```bash
//! cargo run --release -p jepa-engine --example medir -- /pasta/no/disco
//! ```
//!
//! Cada linha é um caso: quantos escritores ao mesmo tempo, cada um na sua
//! trajetória, esperando cada confirmação. Vale para **esta** máquina: o tempo é
//! quase todo do `fsync`, e um disco virtual pode responder antes de gravar.

use jepa_catalog::{
    Actor, EpochCheck, Event, Metrics, Origin, Reasons, SourceSpec, TrajectorySpec,
};
use jepa_engine::{Engine, NewBlock, Options};
use jepa_format::{BlockBuilder, BlockSpec};
use jepa_types::*;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn espaco(dim: u32, lado: u16) -> EpochSpec {
    let e = EncoderId {
        weights_sha256: [1; 32],
        license: "MIT".into(),
        ema_of: None,
    };
    EpochSpec {
        context_encoder: e.clone(),
        target_encoder: e,
        preprocess_sha256: [2; 32],
        normalization: Normalization::None,
        latent_dim: dim,
        grid: (lado, lado),
        tubelet: (1, 16, 16),
        dtype: Dtype::Bf16,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

fn caso(pasta: &Path, nome: &str, escritores: u32, passos: u32, space: &EpochSpec) -> Result<()> {
    let dir: PathBuf = pasta.join(format!("medir-{nome}-{escritores}"));
    let (db, r) = Engine::open(Env::os(), &dir, Options::default())?;
    assert!(r.created, "{} já existe", dir.display());
    let n = space.latent_dim as usize * (space.grid.0 * space.grid.1) as usize;
    let patches: Vec<u8> = (0..n)
        .flat_map(|i| (0x3f00 + (i % 251) as u16).to_le_bytes())
        .collect();
    let ate = Instant::now() + Duration::from_secs(4);
    let antes = db.log().head().0;
    let t0 = Instant::now();
    let mut tempos: Vec<Duration> = std::thread::scope(|s| {
        let linhas: Vec<_> = (0..escritores)
            .map(|i| {
                let (db, patches) = (&db, &patches);
                s.spawn(move || -> Result<Vec<Duration>> {
                    let (epoch, trajectory, writer_token) = db.update(|d| {
                        let e = d.epoch("medida", space)?;
                        if d.snapshot().epoch_or(e)?.state == jepa_catalog::EpochState::Registered {
                            d.push(Event::EpochChecked(EpochCheck {
                                epoch: e,
                                passed: true,
                                reasons: Reasons::default(),
                                references: vec![(Role::Shared, Metrics::default())],
                                actor: Actor::Person("medida".into()),
                                note: String::new(),
                            }))?;
                        }
                        let source = d.source(&SourceSpec {
                            name: "sintético".into(),
                            domain: "medida".into(),
                            without_people: true,
                        })?;
                        let t = d.trajectory(&TrajectorySpec {
                            source,
                            key: format!("{i}"),
                            origin: Origin::Simulated,
                            media: None,
                        })?;
                        Ok((e, t, d.writer(t)?))
                    })?;
                    let mut v = Vec::new();
                    let mut first_step = 0;
                    while Instant::now() < ate {
                        let mut b = BlockBuilder::new(BlockSpec {
                            trajectory,
                            first_step,
                            ..BlockSpec::new(epoch, space, Role::Shared)
                        })?;
                        for p in 0..passos {
                            b.push(&StepInput {
                                ts_capture_us: (first_step + p) as i64 * 100_000,
                                patches: patches.clone(),
                                absent: vec![false; (space.grid.0 * space.grid.1) as usize],
                                ..StepInput::default()
                            })?;
                        }
                        first_step += passos;
                        let block = b.finish()?;
                        let t = Instant::now();
                        db.commit(vec![NewBlock {
                            block,
                            writer_token,
                        }])
                        .remove(0)?;
                        v.push(t.elapsed());
                    }
                    Ok(v)
                })
            })
            .collect();
        let v: Result<Vec<_>> = linhas
            .into_iter()
            .map(|l| l.join().expect("linha"))
            .collect();
        v.map(|v| v.concat())
    })?;
    let durou = t0.elapsed().as_secs_f64();
    tempos.sort_unstable();
    let p = |q: f64| tempos[((tempos.len() - 1) as f64 * q) as usize].as_secs_f64() * 1e3;
    let bytes: u64 = db.snapshot().blocks().map(|b| b.block.addr.len).sum();
    println!(
        "{nome:>8} {escritores:>3} escritores: {:>7.0} blocos/s {:>7.1} MB/s  p50 {:>7.3} ms  p99 {:>7.3} ms  {:.1} blocos por fsync",
        tempos.len() as f64 / durou,
        bytes as f64 / durou / 1e6,
        p(0.5),
        p(0.99),
        tempos.len() as f64 / (db.log().head().0 - antes) as f64
    );
    drop(db);
    std::fs::remove_dir_all(&dir).map_err(|e| Error::io("apagar a medida", &e))
}

fn main() -> Result<()> {
    let pasta = std::env::args().nth(1).map(PathBuf::from);
    let pasta = pasta.ok_or_else(|| Error::Invalid("diga a pasta, no disco a medir".into()))?;
    for escritores in [1, 8] {
        caso(&pasta, "pequeno", escritores, 1, &espaco(64, 2))?;
        // 16 passos de 16 x 16 patches de 1.024: 8,4 MB.
        caso(&pasta, "grande", escritores, 16, &espaco(1024, 16))?;
    }
    Ok(())
}
