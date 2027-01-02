//! Enche o banco de blocos pequenos e mede o que cresce com o acervo: o tempo de
//! cada grupo, a maior espera enquanto um *checkpoint* é gravado, a memória, e a
//! reabertura com e sem *checkpoint*.
//!
//! ```bash
//! cargo run --release -p jepa-engine --example escala -- /pasta/no/disco 300000 [arquivos]
//! ```
//!
//! `arquivos` reparte os blocos em tantos arquivos, no lugar de um a cada 1 GB. Com o
//! bloco de referência, de 8 MB, um milhão deles são perto de 8.000 arquivos, e a
//! abertura olha o fim de cada um.

use jepa_catalog::{
    Actor, EpochCheck, Event, Metrics, Origin, Reasons, SourceSpec, TrajectorySpec,
};
use jepa_engine::{Engine, NewBlock, Options};
use jepa_format::{BlockBuilder, BlockSpec};
use jepa_types::*;
use std::path::PathBuf;
use std::time::Instant;

const TRAJETORIAS: u32 = 1000;

fn memoria_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = s
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:")?.trim().strip_suffix(" kB"));
    kb.and_then(|k| k.trim().parse::<f64>().ok())
        .unwrap_or(f64::NAN)
        / 1024.0
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let falta = || Error::Invalid("uso: escala /pasta/no/disco blocos [arquivos]".into());
    let dir = PathBuf::from(args.next().ok_or_else(falta)?).join("escala");
    let blocos: u32 = args.next().and_then(|n| n.parse().ok()).ok_or_else(falta)?;
    let files: Option<u64> = args.next().and_then(|n| n.parse().ok());
    // Um grupo nunca se divide entre dois arquivos.
    let group = files.map_or(250, |n| (blocos as u64).div_ceil(n).min(250) as u32);
    let options = || {
        let mut o = Options::default();
        if let Some(n) = files {
            // Um bloco daqui ocupa 4 KiB.
            o.storage.shard_max_bytes = (blocos as u64 * 4096).div_ceil(n);
        }
        o
    };
    let encoder = EncoderId {
        weights_sha256: [1; 32],
        license: "MIT".into(),
        ema_of: None,
    };
    let space = EpochSpec {
        context_encoder: encoder.clone(),
        target_encoder: encoder,
        preprocess_sha256: [2; 32],
        normalization: Normalization::None,
        latent_dim: 8,
        grid: (1, 1),
        tubelet: (1, 16, 16),
        dtype: Dtype::F32,
        metric: Metric::Cosine,
        lossy_allowed: false,
    };
    let (db, r) = Engine::open(Env::os(), &dir, options())?;
    assert!(r.created, "{} já existe", dir.display());
    let (epoch, trilhas) = db.update(|d| {
        let epoch = d.epoch("medida", &space)?;
        d.push(Event::EpochChecked(EpochCheck {
            epoch,
            passed: true,
            reasons: Reasons::default(),
            references: vec![(Role::Shared, Metrics::default())],
            actor: Actor::Person("medida".into()),
            note: String::new(),
        }))?;
        let source = d.source(&SourceSpec {
            name: "sintético".into(),
            domain: "medida".into(),
            without_people: true,
        })?;
        let mut v = Vec::new();
        for i in 0..TRAJETORIAS {
            let t = d.trajectory(&TrajectorySpec {
                source,
                key: format!("{i}"),
                origin: Origin::Simulated,
                media: None,
            })?;
            v.push((t, d.writer(t)?));
        }
        Ok((epoch, v))
    })?;

    let bloco = |i: u32| -> Result<NewBlock> {
        let (trajectory, writer_token) = trilhas[(i % TRAJETORIAS) as usize];
        let mut b = BlockBuilder::new(BlockSpec {
            trajectory,
            first_step: i / TRAJETORIAS,
            block: BlockId::new(i as i64 * 1000, [0; 10]),
            ..BlockSpec::new(epoch, &space, Role::Shared)
        })?;
        b.push(&StepInput {
            ts_capture_us: i as i64,
            patches: (0..8u32)
                .flat_map(|k| ((i + k) as f32 + 1.0).to_le_bytes())
                .collect(),
            absent: vec![false],
            ..StepInput::default()
        })?;
        Ok(NewBlock {
            block: b.finish()?,
            writer_token,
        })
    };
    let base = memoria_mb();
    let mut tempos = Vec::new();
    for k in 0..blocos / group {
        let grupo = (k * group..(k + 1) * group)
            .map(bloco)
            .collect::<Result<Vec<_>>>()?;
        let t = Instant::now();
        for r in db.commit(grupo) {
            r?;
        }
        tempos.push(t.elapsed().as_secs_f64() * 1e3);
        if (k + 1) % (blocos / group / 4) == 0 {
            let mut q = tempos.split_off(0);
            q.sort_unstable_by(f64::total_cmp);
            println!(
                "{:>8} blocos: grupo de {group} p50 {:>6.2} ms  p99 {:>6.2} ms  máx {:>6.2} ms  memória {:>5.0} MB",
                (k + 1) * group,
                q[q.len() / 2],
                q[q.len() * 99 / 100],
                q[q.len() - 1],
                memoria_mb()
            );
        }
    }
    println!("arquivos de blocos: {}", db.snapshot().shards().count());
    println!(
        "memória por bloco: {:.0} bytes",
        (memoria_mb() - base) * 1048576.0 / blocos as f64
    );

    // A maior espera de quem grava enquanto outro grava o *checkpoint*.
    let (ck, maior) = std::thread::scope(|s| -> Result<(f64, f64)> {
        let h = s.spawn(|| -> Result<f64> {
            let t = Instant::now();
            db.checkpoint()?;
            Ok(t.elapsed().as_secs_f64() * 1e3)
        });
        let (mut maior, mut i) = (0f64, blocos / group * group);
        while !h.is_finished() {
            let n = bloco(i)?;
            let t = Instant::now();
            db.commit(vec![n]).remove(0)?;
            maior = maior.max(t.elapsed().as_secs_f64() * 1e3);
            i += 1;
        }
        Ok((h.join().expect("checkpoint")?, maior))
    })?;
    println!("checkpoint: {ck:.0} ms; a maior espera de um commit nesse tempo: {maior:.2} ms");
    db.checkpoint()?;
    drop(db);

    let reabre = |como: &str| -> Result<()> {
        // Largado sem fechar, como depois de uma queda. Só o administrador solta o cache
        // do sistema.
        let _ = std::process::Command::new("sync").status();
        let frio = std::fs::write("/proc/sys/vm/drop_caches", "3").is_ok();
        let t = Instant::now();
        let (db, r) = Engine::open(Env::os(), &dir, options())?;
        println!(
            "abrir {como}, disco {}: {:.0} ms ({} registros reaplicados)",
            if frio { "frio" } else { "quente" },
            t.elapsed().as_secs_f64() * 1e3,
            r.catalog.replayed
        );
        drop(db);
        Ok(())
    };
    reabre("com checkpoint")?;
    let apagar = |p: PathBuf| std::fs::remove_dir_all(&p).map_err(|e| Error::io("apagar", &e));
    apagar(dir.join("catalogo"))?;
    reabre("só com o log")?;
    let (db, _) = Engine::open(Env::os(), &dir, options())?;
    let t = Instant::now();
    let v = db.verify()?;
    println!(
        "conferir tudo: {:.1} s, {} blocos, {} problemas",
        t.elapsed().as_secs_f64(),
        v.blocks,
        v.problems.len()
    );
    drop(db);
    apagar(dir)
}
