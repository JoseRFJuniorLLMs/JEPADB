//! Onde vai o tempo na entrega de lotes de treino, do disco ao cliente.
//!
//! ```bash
//! cargo run --release -p jepa-server --example medir_entrega -- /pasta/no/disco
//! ```
//!
//! Janelas de 16 passos com os *patches*, 8 por lote: 67 MB. Cada parte do caminho
//! roda sozinha, sobre o que a anterior deixou, e depois o caminho inteiro pela rede.
//! Com um segundo argumento, `rede` ou `dentro`, só repete aquela parte por 15
//! segundos, para se olhar com o `perf`.

mod comum;

use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::Ticket;
use comum::*;
use futures::{StreamExt, TryStreamExt};
use jepa_server::db::Database;
use prost::Message;
use serde_json::json;
use std::path::Path;
use std::time::Instant;

const WINDOWS: u64 = 8;
const BATCHES: u64 = 12;
/// Passos de uma janela vezes o tamanho do passo.
const BATCH_MB: f64 = (WINDOWS * 16 * 512 * 1024) as f64 / 1e6;

fn ask(epoch: u32, seed: u64) -> serde_json::Value {
    json!({
        "v": 1, "op": "replay", "epoch": epoch, "window": 16, "context": 2,
        "batch_size": WINDOWS, "seed": seed, "batches": BATCHES,
    })
}

fn say(name: &str, seconds: f64, batches: u64) {
    let ms = seconds * 1e3 / batches as f64;
    println!(
        "   {name:<44} {ms:>8.1} ms por lote {:>8.0} MB/s",
        BATCH_MB / ms * 1e3
    );
}

/// Sem rede: ler, montar as colunas, montar a mensagem, e pô-la nos bytes do gRPC.
async fn inside(db: &Database, epoch: u32, cold: bool, seed: u64) -> Any<[f64; 4]> {
    let mut v = ask(epoch, seed);
    v.as_object_mut().map(|o| o.remove("op"));
    let mut r = db.replay(&order(v)?)?;
    let mut spent = [0.0; 4];
    loop {
        if cold {
            drop_cache();
        }
        let t = Instant::now();
        let Some(rows) = db.next_batch(&mut r)? else {
            return Ok(spent);
        };
        spent[0] += t.elapsed().as_secs_f64();
        for part in rows.chunks(7) {
            let t = Instant::now();
            let b = r.schema.batch(part)?;
            spent[1] += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let all: Vec<_> = FlightDataEncoderBuilder::new()
                .with_max_flight_data_size(usize::MAX)
                .build(futures::stream::iter([Ok(b)]))
                .try_collect()
                .await?;
            spent[2] += t.elapsed().as_secs_f64();
            let t = Instant::now();
            for m in &all {
                let mut out = Vec::with_capacity(m.encoded_len());
                m.encode(&mut out)?;
                std::hint::black_box(&out);
            }
            spent[3] += t.elapsed().as_secs_f64();
        }
    }
}

/// O caminho inteiro. Com o cache solto antes de começar, e não a cada lote: o
/// servidor lê adiante.
async fn network(r: &mut Running, epoch: u32, cold: bool, seed: u64) -> Any<f64> {
    if cold {
        drop_cache();
    }
    let t = Instant::now();
    let ticket = Ticket::new(ask(epoch, seed).to_string());
    let mut s = r.client.do_get(ticket).await?;
    let mut rows = 0;
    while let Some(b) = s.next().await {
        rows += b?.num_rows() as u64;
    }
    assert_eq!(rows, WINDOWS * BATCHES);
    Ok(t.elapsed().as_secs_f64())
}

async fn one(dir: &Path, key: Option<[u8; 32]>, only: Option<&str>) -> Any<()> {
    let (db, epoch) = bank(dir, key)?;
    let mut r = Running::start(&db, dir).await?;
    println!(
        "\n== Banco {}",
        if key.is_some() { "cifrado" } else { "em claro" }
    );
    if let Some(part) = only {
        println!("   repetindo: {part}, processo {}", std::process::id());
        let (t, mut n) = (Instant::now(), 0);
        while t.elapsed().as_secs() < 15 {
            n += 1;
            match part {
                "rede" => drop(network(&mut r, epoch, false, n).await?),
                _ => drop(inside(&db, epoch, false, n).await?),
            }
        }
        say(part, t.elapsed().as_secs_f64(), n * BATCHES);
        return r.stop().await;
    }
    for cold in [true, false] {
        println!(
            "   -- cache de arquivos {}",
            if cold { "solto" } else { "quente" }
        );
        let parts = inside(&db, epoch, cold, 1).await?;
        for (name, s) in [
            "ler, conferir, decifrar e pôr em ordem",
            "montar as colunas",
            "montar a mensagem Arrow",
            "pôr nos bytes do gRPC",
        ]
        .iter()
        .zip(parts)
        {
            say(name, s, BATCHES);
        }
        say("soma, sem rede", parts.iter().sum(), BATCHES);
        let mut all = Vec::new();
        for seed in 2..5 {
            all.push(network(&mut r, epoch, cold, seed).await?);
        }
        all.sort_by(f64::total_cmp);
        say("do pedido ao cliente, a do meio de 3", all[1], BATCHES);
    }
    r.stop().await
}

#[tokio::main]
async fn main() -> Any<()> {
    let root = std::env::args().nth(1).ok_or("diga uma pasta no disco")?;
    let only = std::env::args().nth(2);
    for (name, key) in [("claro", None), ("cifrado", Some([3; 32]))] {
        if only.is_some() && std::env::args().nth(3).is_some_and(|k| k != name) {
            continue;
        }
        let dir = tempfile::Builder::new().prefix(name).tempdir_in(&root)?;
        one(dir.path(), key, only.as_deref()).await?;
    }
    Ok(())
}
