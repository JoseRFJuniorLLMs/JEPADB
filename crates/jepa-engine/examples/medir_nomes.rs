//! Quanto custa ter os nomes cifrados: abrir o banco com muitas trajetórias.
//!
//! ```text
//! cargo run --release -p jepa-engine --example medir_nomes -- /pasta/vazia 1000000
//! ```
//!
//! Ele se chama de novo para cada abertura: a memória medida é só dela.

use jepa_catalog::{Media, Origin, SourceSpec, TrajectorySpec};
use jepa_engine::{Engine, Options};
use jepa_types::{Env, Result};
use jepa_wal::MasterKey;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

fn memory() -> f64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages = s.split(' ').nth(1).and_then(|x| x.parse::<f64>().ok());
    pages.unwrap_or(0.0) * 4096.0 / 1e6
}

fn options() -> Options {
    Options {
        master_key: Some(MasterKey::new([7; 32])),
        ..Options::default()
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(args.first().expect("diga a pasta"));
    if args.get(1).is_some_and(|a| a == "abrir") {
        let (before, t) = (memory(), Instant::now());
        let (_db, report) = Engine::open(Env::os(), dir, options())?;
        println!(
            "  aberto em {:.2?}, com {:.0} MB; {} nomes fechados",
            t.elapsed(),
            memory() - before,
            report.locked_names.no_key.len()
        );
        return Ok(());
    }
    let n: usize = args.get(1).map_or(1_000_000, |s| s.parse().unwrap());
    for people in [false, true] {
        let dir = dir.join(if people { "cifrado" } else { "claro" });
        let t = Instant::now();
        fill(&dir, n, people)?;
        println!("pessoas: {people}. {n} trajetórias em {:.1?}", t.elapsed());
        for only_log in [false, true] {
            if only_log {
                println!("  só pelo log:");
                std::fs::remove_dir_all(dir.join("catalogo")).unwrap();
            }
            let me = std::env::current_exe().unwrap();
            let status = Command::new(me).arg(&dir).arg("abrir").status().unwrap();
            assert!(status.success());
        }
    }
    Ok(())
}

fn fill(dir: &Path, n: usize, people: bool) -> Result<()> {
    let (db, _) = Engine::open(Env::os(), dir, options())?;
    let source = db.update(|d| {
        d.source(&SourceSpec {
            name: "câmera".into(),
            domain: "rua".into(),
            without_people: !people,
        })
    })?;
    for part in (0..n).collect::<Vec<_>>().chunks(1000) {
        db.update(|d| {
            for i in part {
                d.trajectory(&TrajectorySpec {
                    source,
                    key: format!("2027-01-02/video-{i:07}"),
                    origin: Origin::Observed,
                    media: Some(Media {
                        uri: format!("s3://gravacoes/2027/01/02/video-{i:07}.mp4"),
                        sha256: Some([1; 32]),
                    }),
                })?;
            }
            Ok(())
        })?;
    }
    db.close()
}
