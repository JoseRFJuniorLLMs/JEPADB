//! O servidor de verdade, pela rede, com um cliente Arrow Flight que não tem nada
//! do JEPADB dentro.

mod comum;

use arrow_array::cast::AsArray;
use arrow_array::types::{UInt16Type, UInt32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, Float32Array, RecordBatch, UInt32Array, UInt64Array};
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::{Action, FlightClient, FlightDescriptor, Ticket};
use comum::*;
use futures::{StreamExt, TryStreamExt};
use jepa_ingest::IngestConfig;
use jepa_server::arrow::{step_schema, steps_to_batch, Shape};
use jepa_server::auth::{Auth, TOKEN_FILE};
use jepa_server::db::{Database, DbOptions};
use jepa_server::service::{bind, serve, ServerOptions};
use jepa_testkit::ACTION_DIM;
use jepa_types::{Dtype, Env, StepData, StepInput};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;
use tonic::transport::Channel;

struct Running {
    dir: tempfile::TempDir,
    url: String,
    token: String,
    stop: Option<oneshot::Sender<()>>,
    done: tokio::task::JoinHandle<()>,
    db: Arc<Database>,
}

async fn start(options: ServerOptions) -> Running {
    start_with(options, IngestConfig::default()).await
}

async fn start_with(options: ServerOptions, ingest: IngestConfig) -> Running {
    let dir = tempfile::tempdir().unwrap();
    let env = Env::os();
    let db = DbOptions {
        ingest,
        busy_wait: Duration::from_millis(50),
        ..DbOptions::default()
    };
    let (db, _) = Database::open(env.clone(), dir.path(), Default::default(), db).unwrap();
    let auth = Auth::open(&env, dir.path()).unwrap();
    let token = std::fs::read_to_string(dir.path().join(TOKEN_FILE)).unwrap();
    let listener = bind("127.0.0.1:0".parse().unwrap(), None).await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = oneshot::channel::<()>();
    let db = Arc::new(db);
    let served = db.clone();
    let done = tokio::spawn(async move {
        let stop = async {
            let _ = stopped.await;
        };
        serve(listener, served, auth, options, None, stop)
            .await
            .unwrap();
    });
    Running {
        dir,
        url,
        token,
        stop: Some(stop),
        done,
        db,
    }
}

impl Running {
    async fn client(&self) -> FlightClient {
        self.client_with(Some(&format!("Bearer {}", self.token)))
            .await
    }

    async fn client_with(&self, authorization: Option<&str>) -> FlightClient {
        let channel = Channel::from_shared(self.url.clone())
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut c = FlightClient::new(channel);
        if let Some(a) = authorization {
            c.add_header("authorization", a).unwrap();
        }
        c
    }
}

async fn action(c: &mut FlightClient, name: &str, mut body: Value) -> Result<Value, FlightError> {
    body["v"] = json!(1);
    let a = Action::new(name, body.to_string());
    let all: Vec<_> = c.do_action(a).await?.try_collect().await?;
    Ok(serde_json::from_slice(&all[0]).unwrap())
}

async fn put(
    c: &mut FlightClient,
    mut order: Value,
    batches: Vec<RecordBatch>,
) -> Result<Vec<Value>, FlightError> {
    order["v"] = json!(1);
    let data = FlightDataEncoderBuilder::new()
        .with_max_flight_data_size(usize::MAX)
        .with_flight_descriptor(Some(FlightDescriptor::new_cmd(order.to_string())))
        .build(futures::stream::iter(batches.into_iter().map(Ok)));
    let replies: Vec<_> = c.do_put(data).await?.try_collect().await?;
    Ok(replies
        .iter()
        .map(|r| serde_json::from_slice(&r.app_metadata).unwrap())
        .collect())
}

async fn get(
    c: &mut FlightClient,
    mut order: Value,
) -> Result<(HashMap<String, String>, Vec<RecordBatch>), FlightError> {
    order["v"] = json!(1);
    let mut s = c.do_get(Ticket::new(order.to_string())).await?;
    let mut all = Vec::new();
    while let Some(b) = s.next().await {
        all.push(b?);
    }
    Ok((s.schema().unwrap().metadata().clone().into(), all))
}

/// O código do JEPADB, que começa o texto do erro.
fn code(e: FlightError) -> String {
    let FlightError::Tonic(s) = e else {
        panic!("{e}")
    };
    s.message().split(':').next().unwrap().to_owned()
}

fn encode(shape: &Shape, steps: &[(u32, StepInput)]) -> RecordBatch {
    let data: Vec<StepData> = steps
        .iter()
        .map(|(i, s)| StepData {
            step_index: *i,
            ts_capture_us: s.ts_capture_us,
            patches: s.patches.clone(),
            absent: s.absent.clone(),
            summary: Vec::new(),
            action_in: s.action_in.clone(),
            proprio: None,
            err_rel_max: 0.0,
        })
        .collect();
    steps_to_batch(shape, &step_schema(shape, HashMap::new()), &data).unwrap()
}

fn shape(dtype: Dtype) -> Shape {
    Shape {
        patches: 4,
        dim: DIM,
        dtype,
        scenes: 1,
        action: ACTION_DIM,
        proprio: 0,
    }
}

/// Época pronta e uma trajetória gravada pela rede.
async fn fill(c: &mut FlightClient, dtype: Dtype) -> (u64, u64) {
    let e = action(
        c,
        "register_epoch",
        json!({
            "name": "v-jepa", "dim": DIM, "grid": [2, 2], "dtype": dtype.name(),
            "context_encoder": {"weights_sha256": "a".repeat(64), "license": "MIT"},
            "preprocess_sha256": "0".repeat(64),
        }),
    )
    .await
    .unwrap();
    let epoch = e["epoch"].as_u64().unwrap();
    let who = json!({"epoch": epoch, "person": "teste", "why": "época de teste"});
    assert_eq!(
        action(c, "approve_epoch", who).await.unwrap()["state"],
        "active"
    );
    let t = json!({"source": "cam", "key": "t0", "without_people": true});
    let t = action(c, "open_trajectory", t).await.unwrap();
    let steps = inputs(&world(1), 0, dtype);
    let parts = steps.chunks(15).map(|p| encode(&shape(dtype), p)).collect();
    let order = json!({
        "op": "append", "epoch": epoch,
        "trajectory": t["trajectory"], "writer_token": t["writer_token"],
        "weights_sha256": "a".repeat(64),
    });
    let acks = put(c, order, parts).await.unwrap();
    assert_eq!(acks.last().unwrap()["next_step"], STEPS);
    (epoch, t["trajectory"].as_u64().unwrap())
}

#[tokio::test(flavor = "multi_thread")]
async fn jepa_0009_r1_grava_e_le_nos_tres_tipos() {
    for dtype in [Dtype::F16, Dtype::Bf16, Dtype::F32] {
        let s = start(ServerOptions::default()).await;
        let mut c = s.client().await;
        let (epoch, t) = fill(&mut c, dtype).await;
        let order = json!({"op": "read", "epoch": epoch, "trajectory": t, "from": 3});
        let (meta, all) = get(&mut c, order.clone()).await.unwrap();
        assert_eq!(meta["jepadb.dtype"], dtype.name());
        assert_eq!(meta["jepadb.epoch"], epoch.to_string());
        let sent = encode(&shape(dtype), &inputs(&world(1), 0, dtype)[3..]);
        let rows: usize = all.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, STEPS as usize - 3);
        let got = arrow_select(&all);
        for column in ["step_index", "ts_capture_us", "action_in"] {
            assert_eq!(&got[column], &sent[column], "{column}");
        }
        if dtype == Dtype::Bf16 {
            let (a, b) = (
                got["patches"].as_fixed_size_list(),
                sent["patches"].as_fixed_size_list(),
            );
            // O buraco de captura volta nulo.
            assert!(got["patches"].is_null(8));
            let n = a.values().as_primitive::<UInt16Type>();
            assert_eq!(n, b.values().as_primitive::<UInt16Type>());
        }
        // O que não foi pedido não vem nem como coluna vazia.
        let mut light = order;
        light["patches"] = json!(false);
        let (_, all) = get(&mut c, light).await.unwrap();
        assert!(all[0].column_by_name("patches").is_none());
        assert_eq!(&all[0]["summary"], &got["summary"]);
    }
}

/// Os lotes recebidos num só.
fn arrow_select(all: &[RecordBatch]) -> RecordBatch {
    assert_eq!(all.len(), 1, "40 passos pequenos cabem em uma mensagem");
    all[0].clone()
}

#[tokio::test(flavor = "multi_thread")]
async fn jepa_0009_r8_jepa_0009_r9_sem_senha_nada_passa() {
    let s = start(ServerOptions::default()).await;
    let wrong = format!("Bearer {}", "0".repeat(64));
    for a in [None, Some("Bearer "), Some(wrong.as_str()), Some(&s.token)] {
        let mut c = s.client_with(a).await;
        let e = action(&mut c, "status", json!({})).await.unwrap_err();
        let text = e.to_string();
        assert!(!text.contains(&s.token), "{text}");
        assert_eq!(code(e), "JEPA_E_AUTH");
        let e = get(&mut c, json!({"op": "read"})).await.unwrap_err();
        assert_eq!(code(e), "JEPA_E_AUTH");
        let b = vec![encode(
            &shape(Dtype::F32),
            &inputs(&world(1), 0, Dtype::F32)[..1],
        )];
        let e = put(&mut c, json!({"op": "append"}), b).await.unwrap_err();
        assert_eq!(code(e), "JEPA_E_AUTH");
        assert!(c.list_actions().await.is_err());
    }
    // Com a senha, o que não existe nesta versão é dito pelo nome.
    let mut c = s.client().await;
    for (name, body) in [("status", r#"{"v":2}"#), ("voar", r#"{"v":1}"#)] {
        let e = c.do_action(Action::new(name, body)).await.map(drop);
        assert_eq!(code(e.unwrap_err()), "JEPA_E_UNSUPPORTED");
    }
    // Fora da própria máquina, sem certificado, nem sobe.
    for out in ["0.0.0.0:0", "[::]:0"] {
        let e = bind(out.parse().unwrap(), None).await.unwrap_err();
        assert!(e.to_string().contains("TLS"), "{e}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn jepa_0009_r6_replay_pela_rede_em_mensagens_pequenas() {
    // Uma janela tem pouco mais de 700 bytes: cada lote chega em pedaços.
    let small = ServerOptions {
        max_message_bytes: 2000,
        ..ServerOptions::default()
    };
    let s = start(small).await;
    let mut c = s.client().await;
    let (epoch, t) = {
        // Gravar pede mensagens maiores que este teto: entra direto no banco.
        let e = epoch(&s.db, "a", "bf16").unwrap();
        let t = trajectory(&s.db, 0).unwrap();
        append(&s.db, e, t, &inputs(&world(1), 0, Dtype::Bf16)).unwrap();
        healthy(&s.db, e, t.0, STEPS).unwrap();
        (e, t.0)
    };
    let order = json!({
        "op": "replay", "epoch": epoch, "window": 4, "context": 2, "batch_size": 8,
        "seed": 3, "batches": 3,
    });
    let (meta, all) = get(&mut c, order.clone()).await.unwrap();
    assert_eq!(meta["jepadb.batch_size"], "8");
    assert!(all.len() > 3, "{}", all.len());
    let mut of_batch = [0; 3];
    for b in &all {
        let p = b["patches"].as_fixed_size_list();
        assert_eq!(p.value_length() as usize, 4 * 4 * DIM);
        for (i, k) in b["batch"]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .enumerate()
        {
            of_batch[*k as usize] += 1;
            assert_eq!(b["trajectory"].as_primitive::<UInt64Type>().value(i), t);
            assert!(b["first_step"].as_primitive::<UInt32Type>().value(i) <= STEPS - 4);
        }
    }
    assert_eq!(of_batch, [8; 3]);
    // Com o LSN que a resposta disse, repete igual.
    let mut again = order.clone();
    again["lsn"] = json!(meta["jepadb.lsn"].parse::<u64>().unwrap());
    let (_, again) = get(&mut c, again).await.unwrap();
    let columns = |all: &[RecordBatch]| -> Vec<Vec<ArrayRef>> {
        all.iter().map(|b| b.columns().to_vec()).collect()
    };
    assert!(columns(&again) == columns(&all), "os lotes mudaram");

    // Uma janela que não cabe na mensagem é recusada, e diz o tamanho.
    let mut big = order;
    big["window"] = json!(20);
    big["patches"] = json!(true);
    assert_eq!(
        code(get(&mut c, big).await.unwrap_err()),
        "JEPA_E_TOO_LARGE"
    );
}

/// Quem pede lotes sem fim e não lê não faz o servidor trabalhar sem parar: a
/// entrega para no que cabe no canal e na janela do HTTP/2.
#[tokio::test(flavor = "multi_thread")]
async fn jepa_0009_r10_cliente_que_nao_le_e_excesso_de_chamadas() {
    let few = ServerOptions {
        max_calls: 2,
        ..ServerOptions::default()
    };
    let s = start(few).await;
    let (e, t) = {
        let e = epoch(&s.db, "a", "f32").unwrap();
        let t = trajectory(&s.db, 0).unwrap();
        append(&s.db, e, t, &inputs(&world(1), 0, Dtype::F32)).unwrap();
        healthy(&s.db, e, t.0, STEPS).unwrap();
        (e, t.0)
    };
    // 1 MiB por lote, sem dizer quantos.
    let order = json!({
        "v": 1, "op": "replay", "epoch": e, "window": 16, "context": 8,
        "batch_size": 512, "seed": 3,
    });
    let mut c = s.client().await;
    let mut slow = c.do_get(Ticket::new(order.to_string())).await.unwrap();
    slow.next().await.unwrap().unwrap();
    let drawn = || {
        let snap = s.db.engine().snapshot();
        let n = snap.deliveries(jepa_types::Lsn(0)).map(|d| d.batches);
        n.sum::<u32>()
    };
    tokio::time::sleep(Duration::from_millis(600)).await;
    let before = drawn();
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert_eq!(drawn(), before, "continuou sorteando sem ninguém ler");

    // A chamada parada ocupa uma vaga; a segunda ocupa a outra; a terceira ouve que
    // está cheio, e não fica pendurada.
    let mut c2 = s.client().await;
    let held = c2.do_get(Ticket::new(order.to_string())).await.unwrap();
    let mut c3 = s.client().await;
    let full = action(&mut c3, "status", json!({})).await.unwrap_err();
    assert_eq!(code(full), "JEPA_E_BUSY");
    drop((slow, held));
    for _ in 0..100 {
        if action(&mut c3, "status", json!({})).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    action(&mut c3, "status", json!({})).await.unwrap();

    let read = json!({"op": "read", "epoch": e, "trajectory": t, "from": 0, "to": 70_000});
    assert!(get(&mut c3, read).await.is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn medidas_conferencia_e_situacao_pela_rede() {
    let mut s = start(ServerOptions::default()).await;
    let mut c = s.client().await;
    let (epoch, t) = fill(&mut c, Dtype::F16).await;
    let bundle = json!({"epoch": epoch, "predictor_sha256": "c".repeat(64)});
    let bundle = action(&mut c, "register_bundle", bundle).await.unwrap();
    let rows = |name: &str| {
        let cols: Vec<(&str, ArrayRef)> = vec![
            ("trajectory", Arc::new(UInt64Array::from(vec![t; 4]))),
            ("step_index", Arc::new(UInt32Array::from(vec![4, 5, 6, 9]))),
            (
                name,
                Arc::new(Float32Array::from(vec![
                    Some(0.5),
                    None,
                    Some(0.1),
                    Some(2.0),
                ])),
            ),
        ];
        RecordBatch::try_from_iter_with_nullable(cols.into_iter().map(|(n, c)| (n, c, true)))
            .unwrap()
    };
    let order = json!({"op": "annotate", "epoch": epoch, "bundle": bundle["bundle"]});
    let done = put(&mut c, order.clone(), vec![rows("surprise")])
        .await
        .unwrap();
    assert_eq!(done[0]["steps"], 4);
    let e = put(&mut c, order, vec![rows("surpresa")]).await;
    assert_eq!(code(e.unwrap_err()), "JEPA_E_INVALID");
    let got = jepa_replay::signals_in(
        &s.db.engine().snapshot(),
        s.db.engine().log(),
        jepa_catalog::TrackKey {
            epoch: jepa_types::EpochId(epoch as u32),
            role: jepa_types::Role::Shared,
            trajectory: jepa_types::TrajectoryId(t),
        },
        &jepa_catalog::SignalKey {
            bundle: jepa_types::BundleId(bundle["bundle"].as_u64().unwrap() as u32),
            horizon: 1,
            mask_policy: "none".into(),
        },
        4..10,
    )
    .unwrap();
    let surprise: Vec<f32> = got.iter().map(|s| s.surprise).collect();
    assert_eq!((surprise[0], surprise[2], surprise[5]), (0.5, 0.1, 2.0));
    assert!(surprise[1].is_nan() && surprise[3].is_nan());

    let v = action(&mut c, "verify", json!({})).await.unwrap();
    assert_eq!(
        (v["ok"].clone(), v["steps"].clone()),
        (json!(true), json!(STEPS))
    );
    let st = action(&mut c, "status", json!({})).await.unwrap();
    assert_eq!(st["steps_by_health"]["unknown"], STEPS);

    // Desliga com cliente conectado, e o que foi confirmado volta.
    s.stop.take().unwrap().send(()).unwrap();
    drop(c);
    tokio::time::timeout(Duration::from_secs(5), &mut s.done)
        .await
        .expect("o servidor não desligou")
        .unwrap();
    let Running { db, dir, .. } = s;
    Arc::try_unwrap(db).unwrap().close().unwrap();
    let db = open(Env::os(), dir.path()).unwrap();
    assert_eq!(db.status()["steps"], STEPS);
}

/// Com a fila cheia o servidor diz que se espere, e o que não foi confirmado se
/// manda de novo: todos os passos chegam, uma vez cada.
#[tokio::test(flavor = "multi_thread")]
async fn jepa_0009_r4_fila_cheia_avisa_e_nada_se_perde() {
    // Cabem uns poucos passos, e cada grupo demora a sair.
    let tiny = IngestConfig {
        queue_max_bytes: 1500,
        commit_interval_ms: 120,
        ..IngestConfig::default()
    };
    let s = start_with(ServerOptions::default(), tiny).await;
    let mut c = s.client().await;
    let e = epoch(&s.db, "a", "f16").unwrap();
    let t = json!({"source": "cam", "key": "t0", "without_people": true});
    let t = action(&mut c, "open_trajectory", t).await.unwrap();
    let order = json!({
        "op": "append", "epoch": e, "trajectory": t["trajectory"],
        "writer_token": t["writer_token"], "weights_sha256": "a".repeat(64),
    });
    let steps = inputs(&world(1), 0, Dtype::F16);
    let (mut next, mut busy) = (0, 0);
    while next < steps.len() {
        let parts = steps[next..].chunks(3);
        let parts = parts.map(|p| encode(&shape(Dtype::F16), p)).collect();
        match put(&mut c, order.clone(), parts).await {
            Ok(acks) => next = acks.last().unwrap()["next_step"].as_u64().unwrap() as usize,
            Err(e) => {
                let text = e.to_string();
                assert_eq!(code(e), "JEPA_E_BUSY");
                assert!(text.contains(" ms"), "{text}");
                busy += 1;
                // Quem perdeu as respostas pergunta até onde foi.
                let st = s.db.engine().snapshot();
                next = st.trajectories().next().unwrap().next_step as usize;
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    }
    assert!(busy > 0, "a fila nunca encheu: o teste não exercitou nada");
    let read = json!({"op": "read", "epoch": e, "trajectory": t["trajectory"], "from": 0});
    let (_, all) = get(&mut c, read).await.unwrap();
    let sent = encode(&shape(Dtype::F16), &steps);
    assert_eq!(&all[0]["step_index"], &sent["step_index"]);
    assert_eq!(&all[0]["action_in"], &sent["action_in"]);
}

/// Quem grava e deixa a conexão aberta, à espera da confirmação, fica sabendo na hora
/// que a gravação foi recusada. Não pode esperar o próximo passo para saber.
#[tokio::test(flavor = "multi_thread")]
async fn jepa_0001_r6_quem_espera_com_a_conexao_aberta_recebe_o_erro() {
    let slow = IngestConfig {
        max_block_delay_ms: 300,
        ..IngestConfig::default()
    };
    let s = start_with(ServerOptions::default(), slow).await;
    let mut c = s.client().await;
    let e = epoch(&s.db, "a", "f16").unwrap();
    let open = json!({"source": "cam", "key": "t0", "without_people": true});
    let t = action(&mut c, "open_trajectory", open.clone())
        .await
        .unwrap();
    let order = json!({
        "v": 1, "op": "append", "epoch": e, "trajectory": t["trajectory"],
        "writer_token": t["writer_token"], "weights_sha256": "a".repeat(64),
    });
    let first = encode(&shape(Dtype::F16), &inputs(&world(1), 0, Dtype::F16)[..2]);
    // O primeiro lote vai, e a conexão fica aberta.
    let batches = futures::stream::iter([Ok(first)]).chain(futures::stream::pending());
    let data = FlightDataEncoderBuilder::new()
        .with_flight_descriptor(Some(FlightDescriptor::new_cmd(order.to_string())))
        .build(batches);
    let mut other = s.client().await;
    let (_, answer) = tokio::join!(
        async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            action(&mut other, "open_trajectory", open).await.unwrap()
        },
        tokio::time::timeout(Duration::from_secs(5), async {
            let mut replies = c.do_put(data).await?;
            replies.try_next().await
        })
    );
    let e = answer.expect("a resposta nunca veio").unwrap_err();
    assert_eq!(code(e), "JEPA_E_FENCED");
}

/// A época passa pelo conjunto de referência mandado como lote Arrow: uma saída
/// que varia é aprovada, e uma colapsada é reprovada e não recebe dado.
#[tokio::test(flavor = "multi_thread")]
async fn epoca_conferida_pelo_conjunto_de_referencia() {
    let s = start(ServerOptions::default()).await;
    let mut c = s.client().await;
    let w = world(60);
    for (weights, collapsed, state) in [("a", false, "active"), ("b", true, "registered")] {
        let o = json!({
            "name": "e", "dim": DIM, "grid": [2, 2], "dtype": "f32",
            "context_encoder": {"weights_sha256": weights.repeat(64), "license": "MIT"},
            "preprocess_sha256": "0".repeat(64),
        });
        let e = action(&mut c, "register_epoch", o).await.unwrap();
        let steps: Vec<(u32, StepInput)> = (0..60)
            .flat_map(|k| inputs(&w, k, Dtype::F32).into_iter().skip(20).take(8))
            .map(|(i, mut s)| {
                if collapsed {
                    // Toda entrada dá a mesma saída.
                    s.patches = 0.5f32.to_le_bytes().repeat(4 * DIM);
                }
                s.action_in = None;
                (i, s)
            })
            .collect();
        let no_action = Shape {
            action: 0,
            ..shape(Dtype::F32)
        };
        let order = json!({"op": "check_epoch", "epoch": e["epoch"]});
        let done = put(&mut c, order, vec![encode(&no_action, &steps)])
            .await
            .unwrap();
        assert_eq!(done[0]["state"], state, "{}", done[0]);
        assert_eq!(done[0]["check"]["passed"], !collapsed);
    }
    let b = vec![encode(
        &shape(Dtype::F32),
        &inputs(&world(1), 0, Dtype::F32)[..1],
    )];
    let t = json!({"source": "cam", "key": "t0"});
    let t = action(&mut c, "open_trajectory", t).await.unwrap();
    let order = json!({
        "op": "append", "epoch": 2, "trajectory": 1, "writer_token": t["writer_token"],
        "weights_sha256": "b".repeat(64),
    });
    assert_eq!(
        code(put(&mut c, order, b).await.unwrap_err()),
        "JEPA_E_INVALID"
    );
}

/// O caminho de quem decide ao vivo: manda o vetor de agora, e recebe os parecidos
/// com o que se fez depois.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn jepa_0009_r14_busca_pela_rede() {
    let s = start(ServerOptions {
        max_message_bytes: 64 << 10,
        ..ServerOptions::default()
    })
    .await;
    let mut c = s.client().await;
    let (epoch, t) = fill(&mut c, Dtype::Bf16).await;
    let ok = json!({
        "epoch": epoch, "trajectory": t, "from": 0, "to": STEPS,
        "health": "healthy", "person": "teste", "why": "dado de teste",
    });
    action(&mut c, "set_health", ok).await.unwrap();
    let read = json!({"op": "read", "epoch": epoch, "trajectory": t, "from": 16, "patches": false});
    let (_, steps) = get(&mut c, read).await.unwrap();
    let summary = steps[0]["summary"].as_fixed_size_list();
    let summary = summary.values().as_primitive::<UInt16Type>().values();
    let now: Vec<f32> = summary[..DIM]
        .iter()
        .map(|b| f32::from_bits(u32::from(*b) << 16))
        .collect();

    let ask = |more: Value| {
        let mut v = json!({
            "op": "search", "epoch": epoch, "weights_sha256": "a".repeat(64),
            "vector": now, "k": 2, "horizon": 4,
        });
        for (k, x) in more.as_object().unwrap() {
            v[k] = x.clone();
        }
        v
    };
    let (meta, all) = get(&mut c, ask(json!({}))).await.unwrap();
    assert_eq!(meta["jepadb.complete"], "true");
    assert_eq!(
        (&meta["jepadb.window"][..], &meta["jepadb.dim"][..]),
        ("5", "8")
    );
    let b = arrow_select(&all);
    // O índice do servidor guarda um passo em cada 16: o 0, o 16 e o 32.
    assert_eq!(meta["jepadb.scanned"], "3");
    assert_eq!(b["first_step"].as_primitive::<UInt32Type>().value(0), 16);
    assert_eq!(b["steps"].as_primitive::<UInt32Type>().value(0), 5);
    assert!(b.column_by_name("patches").is_none());
    let got = b["summary"].as_fixed_size_list();
    let got = got.values().as_primitive::<UInt16Type>().values();
    assert_eq!(got[..5 * DIM], summary[..5 * DIM]);

    // Com os patches, e em mensagens pequenas, vêm os mesmos.
    let (_, parts) = get(&mut c, ask(json!({"patches": true}))).await.unwrap();
    let firsts = |all: &[RecordBatch]| -> Vec<u32> {
        let of = |b: &RecordBatch| {
            b["first_step"]
                .as_primitive::<UInt32Type>()
                .values()
                .to_vec()
        };
        all.iter().flat_map(of).collect()
    };
    assert_eq!(firsts(&parts), firsts(&all));
    assert!(parts[0].column_by_name("patches").is_some());

    // Nada parecido é uma resposta vazia, com as colunas, e não um erro.
    let none = ask(json!({"except_trajectories": [t]}));
    let (meta, all) = get(&mut c, none).await.unwrap();
    assert_eq!(all.iter().map(|b| b.num_rows()).sum::<usize>(), 0);
    assert_eq!(meta["jepadb.admitted"], "0");

    for (wrong, want) in [
        (
            json!({"weights_sha256": "b".repeat(64)}),
            "JEPA_E_SPACE_MISMATCH",
        ),
        (json!({"vectors": [now]}), "JEPA_E_INVALID"),
        (
            json!({"horizon": 2000, "patches": true}),
            "JEPA_E_TOO_LARGE",
        ),
    ] {
        let e = get(&mut c, ask(wrong)).await.unwrap_err();
        assert_eq!(code(e), want);
    }
    // Um pedido maior que o teto nem chega a ser lido.
    let big = ask(json!({"vector": vec![0.5; 64 << 10]}));
    let e = get(&mut c, big).await.unwrap_err();
    assert_eq!(code(e), "JEPA_E_TOO_LARGE");
    let st = action(&mut c, "status", json!({})).await.unwrap();
    assert_eq!(st["search"]["vectors"], 3);
}
