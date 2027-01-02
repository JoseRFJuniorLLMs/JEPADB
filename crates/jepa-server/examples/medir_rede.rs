//! Quanto custa a busca para quem está do outro lado da rede: do pedido mandado à
//! última linha lida, com o achado e os passos seguintes dentro.
//!
//! ```bash
//! cargo run --release -p jepa-server --example medir_rede -- /pasta/no/disco
//! ```
//!
//! O cliente fala com o servidor por TCP, na mesma máquina. O índice aqui é pequeno:
//! a varredura de um acervo grande está medida em `jepa-index-vector`, e se soma.

mod comum;

use arrow_array::Array;
use arrow_flight::{FlightClient, Ticket};
use comum::*;
use futures::TryStreamExt;
use jepa_testkit::Rng;
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;

async fn measure(c: &mut FlightClient, name: &str, more: Value, cold: bool) -> Any<()> {
    let mut all = Vec::new();
    let (mut rows, mut bytes) = (0, 0);
    let mut rng = Rng::new(99);
    for _ in 0..30 {
        // Cada pedido é um vetor novo, para não se medir sempre os mesmos blocos.
        let vector: Vec<f32> = (0..DIM).map(|_| rng.normal() as f32).collect();
        let mut v = json!({
            "v": 1, "op": "search", "weights_sha256": "a".repeat(64), "vector": vector,
        });
        for (k, x) in more.as_object().into_iter().flatten() {
            v[k] = x.clone();
        }
        if cold {
            drop_cache();
        }
        let t = Instant::now();
        let got: Vec<_> = c
            .do_get(Ticket::new(v.to_string()))
            .await?
            .try_collect()
            .await?;
        all.push(t.elapsed().as_secs_f64() * 1e3);
        rows = got.iter().map(|b| b.num_rows()).sum::<usize>();
        bytes = got
            .iter()
            .flat_map(|b| b.columns())
            .map(|c| c.to_data().get_slice_memory_size().unwrap_or(0))
            .sum::<usize>();
    }
    all.sort_by(f64::total_cmp);
    println!(
        "   {name:<42} {}  p50 {:>7.2} ms   a pior {:>7.2} ms   {rows} linhas, {:.1} MB",
        if cold { "1ª vez " } else { "de novo" },
        all[all.len() / 2],
        all[all.len() - 1],
        bytes as f64 / 1e6,
    );
    Ok(())
}

async fn one(dir: &Path, key: Option<[u8; 32]>) -> Any<()> {
    println!(
        "\n== Banco {}",
        if key.is_some() { "cifrado" } else { "em claro" }
    );
    let t = Instant::now();
    let (db, epoch) = bank(dir, key)?;
    println!("   gravado em {:.1} s", t.elapsed().as_secs_f64());
    let mut r = Running::start(&db, dir).await?;

    for (name, more) in [
        ("10 achados, sem o que veio depois", json!({"horizon": 0})),
        ("10 achados e 16 passos, resumo e ação", json!({})),
        (
            "10 achados e 16 passos, com os patches",
            json!({"patches": true}),
        ),
        (
            "1 achado e o passo seguinte, com patches",
            json!({"k": 1, "horizon": 1, "patches": true}),
        ),
    ] {
        let mut more = more;
        more["epoch"] = json!(epoch);
        for cold in [true, false] {
            measure(&mut r.client, name, more.clone(), cold).await?;
        }
    }
    println!("   índice: {}", db.status()["search"]);
    r.stop().await
}

#[tokio::main]
async fn main() -> Any<()> {
    let root = std::env::args().nth(1).ok_or("diga uma pasta no disco")?;
    println!("12 trajetos de 160 passos, 256 patches, d = 1024, bf16: 1 GB. 30 pedidos por linha.");
    for (name, key) in [("claro", None), ("cifrado", Some([3; 32]))] {
        let dir = tempfile::Builder::new().prefix(name).tempdir_in(&root)?;
        one(dir.path(), key).await?;
    }
    Ok(())
}
