//! Quanto custa a busca para quem está do outro lado da rede: do pedido mandado à
//! última linha lida, com o achado e os passos seguintes dentro.
//!
//! ```bash
//! cargo run --release -p jepa-server --example medir_busca -- /pasta/no/disco
//! ```
//!
//! O cliente fala com o servidor por TCP, na mesma máquina. O índice aqui é pequeno:
//! a varredura de um acervo grande está medida em `jepa-index-vector`, e se soma.

use arrow_array::Array;
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::{FlightClient, Ticket};
use futures::TryStreamExt;
use jepa_engine::Options;
use jepa_server::api::{parse, Append, Hash, OpenTrajectory, RegisterEpoch, SetHealth};
use jepa_server::auth::{Auth, TOKEN_FILE};
use jepa_server::db::{Database, DbOptions};
use jepa_server::service::{bind, serve, ServerOptions};
use jepa_testkit::Rng;
use jepa_types::{Env, StepInput};
use jepa_wal::MasterKey;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const DIM: usize = 1024;
const SIDE: usize = 16;
const ACTION: usize = 7;
const TRIPS: u64 = 12;
const STEPS: u32 = 160;

type Any<T> = Result<T, Box<dyn std::error::Error>>;

fn order<T: serde::de::DeserializeOwned>(mut v: Value) -> Any<T> {
    v["v"] = json!(1);
    Ok(parse(v.to_string().as_bytes())?)
}

/// 12 trajetos de 160 passos, 256 *patches* de 1024 números em `bf16`: 1 GB.
fn fill(db: &Database, encrypted: bool) -> Any<u32> {
    let weights = "a".repeat(64);
    let e: RegisterEpoch = order(json!({
        "name": "medida", "dim": DIM, "grid": [SIDE, SIDE], "dtype": "bf16",
        "context_encoder": {"weights_sha256": weights, "license": "MIT"},
        "preprocess_sha256": "0".repeat(64),
    }))?;
    let epoch = db.register_epoch(e)?["epoch"].as_u64().unwrap_or(0) as u32;
    db.approve_epoch(&order(
        json!({"epoch": epoch, "person": "medida", "why": "dado sorteado"}),
    )?)?;
    let shape = db.shape(epoch, ACTION, 0)?;
    let mut rng = Rng::new(7);
    for k in 0..TRIPS {
        let t: OpenTrajectory =
            order(json!({"source": "cam", "key": format!("t{k}"), "without_people": !encrypted}))?;
        let t = db.open_trajectory(&t)?;
        let a: Append = order(json!({
            "trajectory": t["trajectory"], "writer_token": t["writer_token"],
            "epoch": epoch, "weights_sha256": Hash([0xaa; 32]),
        }))?;
        let track = db.open_track(&a, &shape, 0)?;
        for first in (0..STEPS).step_by(16) {
            let steps = (first..first + 16)
                .map(|i| {
                    // Números entre -1 e 1, todos diferentes: o que importa aqui é o
                    // tamanho, e não a distribuição.
                    let patches = (0..SIDE * SIDE * DIM)
                        .flat_map(|_| {
                            let r = rng.next_u64();
                            let bits = (r as u16 & 0x80ff) | 0x3e00 | (r >> 20) as u16 & 0x0100;
                            bits.to_le_bytes()
                        })
                        .collect();
                    let step = StepInput {
                        ts_capture_us: i64::from(i) * 50_000,
                        patches,
                        absent: Vec::new(),
                        summary: None,
                        action_in: (i > 0).then(|| vec![0.5; ACTION]),
                        proprio: None,
                    };
                    (i, step)
                })
                .collect();
            db.wait(&db.submit(&track, steps)?)?;
        }
        let ok: SetHealth = order(json!({
            "epoch": epoch, "trajectory": t["trajectory"], "from": 0, "to": STEPS,
            "health": "healthy", "person": "medida", "why": "dado sorteado",
        }))?;
        db.set_health(&ok)?;
    }
    Ok(epoch)
}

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
            let _ = std::fs::write("/proc/sys/vm/drop_caches", "3");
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

async fn bank(dir: &Path, key: Option<MasterKey>) -> Any<()> {
    println!(
        "\n== Banco {}",
        if key.is_some() { "cifrado" } else { "em claro" }
    );
    let encrypted = key.is_some();
    let env = Env::os();
    let engine = Options {
        master_key: key,
        ..Options::default()
    };
    let db = Arc::new(Database::open(env.clone(), dir, engine, DbOptions::default())?.0);
    let t = Instant::now();
    let epoch = fill(&db, encrypted)?;
    println!("   gravado em {:.1} s", t.elapsed().as_secs_f64());

    let auth = Auth::open(&env, dir)?;
    let token = std::fs::read_to_string(dir.join(TOKEN_FILE))?;
    let listener = bind("127.0.0.1:0".parse()?, None).await?;
    let url = format!("http://{}", listener.local_addr()?);
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let served = tokio::spawn(serve(
        listener,
        db.clone(),
        auth,
        ServerOptions::default(),
        None,
        async {
            let _ = stopped.await;
        },
    ));
    let channel = tonic::transport::Channel::from_shared(url)?
        .connect()
        .await?;
    let limit = ServerOptions::default().max_message_bytes * 2;
    let c = FlightServiceClient::new(channel).max_decoding_message_size(limit);
    let mut c = FlightClient::new_from_inner(c);
    c.add_header("authorization", &format!("Bearer {token}"))?;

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
            measure(&mut c, name, more.clone(), cold).await?;
        }
    }
    println!("   índice: {}", db.status()["search"]);
    drop(c);
    let _ = stop.send(());
    served.await??;
    Ok(())
}

#[tokio::main]
async fn main() -> Any<()> {
    let root = std::env::args().nth(1).ok_or("diga uma pasta no disco")?;
    println!("12 trajetos de 160 passos, 256 patches, d = 1024, bf16: 1 GB. 30 pedidos por linha.");
    for (name, key) in [("claro", None), ("cifrado", Some(MasterKey::new([3; 32])))] {
        let dir = tempfile::Builder::new().prefix(name).tempdir_in(&root)?;
        bank(dir.path(), key).await?;
    }
    Ok(())
}
