//! Quanto custa o catálogo com muitos blocos: memória, *checkpoint* e reabertura.
//!
//! ```text
//! cargo run --release -p jepa-catalog --example medir_catalogo -- 1000000
//! ```

#[path = "../tests/comum/mod.rs"]
mod comum;

use comum::{track, World};
use jepa_catalog::*;
use jepa_types::*;
use std::time::Instant;

/// Memória do processo agora, em MB.
fn memory() -> f64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages: f64 = s
        .split(' ')
        .nth(1)
        .and_then(|x| x.parse().ok())
        .unwrap_or(0.0);
    pages * 4096.0 / 1e6
}

fn main() {
    let blocks: u32 = std::env::args()
        .nth(1)
        .map_or(1_000_000, |a| a.parse().unwrap());
    let (cameras, group) = (100u32, 50u32);
    let mut w = World::default();
    let e = w.active_epoch(1, 1024);
    let all: Vec<(TrajectoryId, u64)> = (0..cameras)
        .map(|i| {
            let s = w.source(&format!("câmera {i}"));
            let t = w.trajectory(s, "0");
            (t, w.snap.trajectory(t).unwrap().writer_token)
        })
        .collect();
    let before = memory();
    let t = Instant::now();
    let rounds = blocks / group;
    let mut next = vec![0u32; cameras as usize];
    for r in 0..rounds {
        let list = (0..group)
            .map(|k| {
                let c = ((r * group + k) % cameras) as usize;
                let (trajectory, writer_token) = all[c];
                let block = w.block(e, trajectory, next[c], 16);
                next[c] += 16;
                CommittedBlock {
                    block,
                    writer_token,
                    gaps: vec![],
                    non_finite: 0,
                }
            })
            .collect();
        w.apply(Event::Commit { blocks: list }).unwrap();
        // O vigia passa de vez em quando, e os segmentos mudam de estado.
        if r % 40 == 39 {
            let c = (r / 40 % cameras) as usize;
            let seen = track(e, all[c].0);
            let ev = comum::decision(Health::Healthy, comum::watchdog(), seen, 0..next[c]);
            w.apply(ev).unwrap();
        }
    }
    let took = t.elapsed().as_secs_f64();
    let n = rounds * group;
    println!(
        "{n} blocos de {cameras} câmeras, {group} por registro: {took:.1} s, {:.0} blocos/s",
        n as f64 / took
    );
    let log: usize = w.log.0.lock().unwrap().iter().map(|r| r.1.len()).sum();
    let used = memory() - before - log as f64 / 1e6;
    println!(
        "log: {:.0} MB. Catálogo na memória: {used:.0} MB, {:.0} bytes por bloco",
        log as f64 / 1e6,
        used * 1e6 / n as f64
    );

    let t = Instant::now();
    let bytes = w.snap.to_checkpoint();
    println!(
        "checkpoint: {:.0} MB em {:.2} s",
        bytes.len() as f64 / 1e6,
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let (again, _) = Snapshot::open(Some(&bytes), &w.log).unwrap();
    println!("abrir do checkpoint: {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let (full, _) = Snapshot::open(None, &w.log).unwrap();
    println!("abrir só do log: {:.2} s", t.elapsed().as_secs_f64());
    assert!(again.state_hash() == w.snap.state_hash() && full.state_hash() == w.snap.state_hash());

    let t = Instant::now();
    for _ in 0..1_000_000 {
        std::hint::black_box(w.snap.clone());
    }
    println!(
        "tirar um retrato: {:.0} ns",
        t.elapsed().as_secs_f64() * 1e3
    );
}
