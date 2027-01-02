//! Um cliente com defeito, ou de má-fé, que tem a senha. Nada do que ele mande pode
//! derrubar o servidor, entrar em pânico ou estragar o que já estava gravado.
//!
//! Sozinho neste arquivo de propósito: o teste conta os pânicos e a memória do processo
//! inteiro. `JEPA_FUZZ=<rodadas>` roda por mais tempo.

mod comum;

use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::{Action, FlightClient, FlightData, FlightDescriptor, Ticket};
use comum::*;
use futures::TryStreamExt;
use jepa_server::arrow::{step_schema, steps_to_batch, Shape};
use jepa_server::auth::{Auth, TOKEN_FILE};
use jepa_server::db::Database;
use jepa_server::service::{bind, serve, ServerOptions};
use jepa_testkit::{Rng, ACTION_DIM};
use jepa_types::{Dtype, Env, StepData};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tonic::transport::Channel;

static PANICS: AtomicUsize = AtomicUsize::new(0);

/// O máximo de memória que o processo já usou, em bytes.
fn peak() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let l = s.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
    l.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() * 1024
}

/// Estraga alguns bytes, corta, repete um pedaço ou enfia um número grande.
fn spoil(r: &mut Rng, b: &[u8]) -> Vec<u8> {
    let mut b = b.to_vec();
    if b.is_empty() {
        return vec![r.below(256) as u8; r.below(40) as usize];
    }
    let at = r.below(b.len() as u64) as usize;
    match r.below(5) {
        0 => b[at] ^= 1 << r.below(8),
        1 => b.truncate(at),
        2 => {
            let again = b[at..].to_vec();
            b.extend(again);
        }
        3 => {
            let n = [0, 1, 0x7fff_ffff, u32::MAX, 1 << 28][r.below(5) as usize];
            for (x, y) in b[at..].iter_mut().zip(n.to_le_bytes()) {
                *x = y;
            }
        }
        _ => {
            for _ in 0..1 + r.below(8) {
                let i = r.below(b.len() as u64) as usize;
                b[i] = r.below(256) as u8;
            }
        }
    }
    b
}

/// Os passos de uma trajetória, como texto, para comparar.
fn everything(db: &Database, epoch: u32, trajectory: u64) -> String {
    let r = db
        .read(&read_order(epoch, trajectory, json!({"from": 0})))
        .unwrap();
    format!("{:?}", db.read_part(&r, 0..STEPS).unwrap())
}

async fn messages(order: &Value, batch: arrow_array::RecordBatch) -> Vec<FlightData> {
    FlightDataEncoderBuilder::new()
        .with_flight_descriptor(Some(FlightDescriptor::new_cmd(order.to_string())))
        .build(futures::stream::iter([Ok(batch)]))
        .try_collect()
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn jepa_0009_r10_mensagem_malformada_nao_derruba_o_servidor() {
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| {
        PANICS.fetch_add(1, Ordering::SeqCst);
        before(i);
    }));
    let dir = tempfile::tempdir().unwrap();
    let db = Arc::new(open(Env::os(), dir.path()).unwrap());
    let auth = Auth::open(&Env::os(), dir.path()).unwrap();
    let token = std::fs::read_to_string(dir.path().join(TOKEN_FILE)).unwrap();
    let listener = bind("127.0.0.1:0".parse().unwrap(), None).await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let served = serve(
        listener,
        db.clone(),
        auth,
        ServerOptions::default(),
        None,
        std::future::pending(),
    );
    tokio::spawn(served);
    let channel = Channel::from_shared(url).unwrap().connect().await.unwrap();
    let mut c = FlightClient::new(channel);
    c.add_header("authorization", &format!("Bearer {}", token.trim()))
        .unwrap();

    // O que já estava lá, e tem de continuar igual.
    let w = world(2);
    let e = epoch(&db, "a", "f32").unwrap();
    let good = trajectory(&db, 0).unwrap();
    append(&db, e, good, &inputs(&w, 0, Dtype::F32)).unwrap();
    healthy(&db, e, good.0, STEPS).unwrap();
    let kept = everything(&db, e, good.0);

    let (other, writer) = trajectory(&db, 1).unwrap();
    let shape = Shape {
        patches: 4,
        dim: DIM,
        dtype: Dtype::F32,
        scenes: 1,
        action: ACTION_DIM,
        proprio: 0,
    };
    let data: Vec<StepData> = inputs(&w, 1, Dtype::F32)
        .into_iter()
        .map(|(i, s)| StepData {
            step_index: i,
            ts_capture_us: s.ts_capture_us,
            patches: s.patches,
            absent: s.absent,
            summary: Vec::new(),
            action_in: s.action_in,
            proprio: None,
            err_rel_max: 0.0,
        })
        .collect();
    let batch = steps_to_batch(&shape, &step_schema(&shape, HashMap::new()), &data).unwrap();
    let append = json!({"v": 1, "op": "append", "epoch": e, "trajectory": other, "writer_token": writer,
        "weights_sha256": "a".repeat(64)});
    let whole = messages(&append, batch).await;
    let asks = [
        json!({"v": 1, "op": "read", "trajectory": good.0, "epoch": e, "from": 0}),
        json!({"v": 1, "op": "replay", "epoch": e, "window": 2, "context": 1, "batch_size": 4, "seed": 1, "batches": 2}),
        json!({"v": 1, "op": "search", "epoch": e, "weights_sha256": "a".repeat(64), "vector": vec![0.5; DIM], "k": 2}),
    ];

    let rounds: u64 = std::env::var("JEPA_FUZZ").map_or(300, |n| n.parse().unwrap());
    let (mut refused, mut accepted) = (0, 0);
    let at_start = peak();
    for round in 0..rounds {
        let mut r = Rng::new(round);
        let answer = match r.below(4) {
            0 | 1 => {
                let mut m = whole.clone();
                for _ in 0..1 + r.below(2) {
                    let n = r.below(m.len() as u64) as usize;
                    match r.below(6) {
                        0..=2 => m[n].data_header = spoil(&mut r, &m[n].data_header).into(),
                        3 => m[n].data_body = spoil(&mut r, &m[n].data_body).into(),
                        4 => {
                            let mut all = m.iter_mut().filter_map(|m| m.flight_descriptor.as_mut());
                            let d = all.next().unwrap();
                            d.cmd = spoil(&mut r, &d.cmd).into();
                        }
                        _ => {
                            let other = r.below(m.len() as u64) as usize;
                            m.swap(n, other);
                        }
                    }
                }
                match c.do_put(futures::stream::iter(m.into_iter().map(Ok))).await {
                    Ok(s) => s.try_collect::<Vec<_>>().await.map(|_| ()),
                    Err(e) => Err(e),
                }
            }
            2 => {
                let ask = asks[r.below(3) as usize].to_string();
                match c.do_get(Ticket::new(spoil(&mut r, ask.as_bytes()))).await {
                    Ok(s) => s.try_collect::<Vec<_>>().await.map(|_| ()),
                    Err(e) => Err(e),
                }
            }
            _ => {
                let names = ["register_epoch", "open_trajectory", "set_health", "x"];
                let body = json!({"v": 1, "source": "robo", "key": "1", "name": "n", "dim": 8, "grid": [2, 2],
                    "epoch": e, "trajectory": other, "from": 0, "to": 9, "health": "healthy", "person": "p", "why": "w"});
                let body = spoil(&mut r, body.to_string().as_bytes());
                let a = Action::new(names[r.below(4) as usize], body);
                match c.do_action(a).await {
                    Ok(s) => s.try_collect::<Vec<_>>().await.map(|_| ()),
                    Err(e) => Err(e),
                }
            }
        };
        match answer {
            Ok(()) => accepted += 1,
            Err(_) => refused += 1,
        }
        assert_eq!(PANICS.load(Ordering::SeqCst), 0, "pânico na rodada {round}");
    }
    println!("{refused} recusadas, {accepted} aceitas");
    assert!(refused > rounds / 2);
    assert!(
        peak() - at_start < 256 << 20,
        "uma mensagem pequena fez o servidor reservar {} MiB",
        (peak() - at_start) >> 20
    );

    assert_eq!(kept, everything(&db, e, good.0));
    let v = db.engine().verify().unwrap();
    assert!(v.problems.is_empty(), "{:?}", v.problems);
}
