//! Onde vai o tempo na entrega de lotes de treino, do disco ao cliente.
//!
//! ```bash
//! cargo run --release -p jepa-server --example medir_entrega -- /pasta/no/disco
//! ```
//!
//! Janelas de 16 passos com os *patches*, 8 por lote: 67 MB. Primeiro só o que o
//! servidor faz, sem rede, e depois o caminho inteiro.
//! Com um segundo argumento, `rede` ou `dentro`, só repete aquela parte por 15
//! segundos, para se olhar com o `perf`. Com `servir`, deixa o servidor no ar e
//! espera uma linha na entrada: é para o `medir_entrega.py`, que mede com o cliente
//! de verdade, o `pyarrow`.

mod comum;

use arrow_flight::Ticket;
use comum::*;
use futures::StreamExt;
use jepa_server::db::Database;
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

/// Sem rede: tudo o que o servidor faz até a mensagem estar pronta para o HTTP/2.
fn inside(db: &Database, epoch: u32, cold: bool, seed: u64) -> Any<f64> {
    let mut v = ask(epoch, seed);
    v.as_object_mut().map(|o| o.remove("op"));
    let mut r = db.replay(&order(v)?)?;
    let mut spent = 0.0;
    loop {
        if cold {
            drop_cache();
        }
        let t = Instant::now();
        let Some(parts) = db.next_messages(&mut r, 1)? else {
            return Ok(spent);
        };
        std::hint::black_box(&parts);
        spent += t.elapsed().as_secs_f64();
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
    if only == Some("servir") {
        println!("{} {} {epoch}", r.url, r.token);
        std::io::stdin().read_line(&mut String::new())?;
        return r.stop().await;
    }
    if let Some(part) = only {
        println!("   repetindo: {part}, processo {}", std::process::id());
        let (t, mut n) = (Instant::now(), 0);
        while t.elapsed().as_secs() < 15 {
            n += 1;
            match part {
                "rede" => drop(network(&mut r, epoch, false, n).await?),
                _ => drop(inside(&db, epoch, false, n)?),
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
        say(
            "ler, conferir, decifrar e pôr no lugar",
            inside(&db, epoch, cold, 1)?,
            BATCHES,
        );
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
