//! O banco das medidas, e o servidor de verdade com um cliente ligado a ele.
#![allow(dead_code)]

use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::FlightClient;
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
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

pub const DIM: usize = 1024;
pub const SIDE: usize = 16;
pub const ACTION: usize = 7;
pub const TRIPS: u64 = 12;
pub const STEPS: u32 = 160;

pub type Any<T> = Result<T, Box<dyn std::error::Error>>;

pub fn order<T: serde::de::DeserializeOwned>(mut v: Value) -> Any<T> {
    v["v"] = json!(1);
    Ok(parse(v.to_string().as_bytes())?)
}

/// 12 trajetos de 160 passos, 256 *patches* de 1024 números em `bf16`: 1 GB.
pub fn fill(db: &Database, encrypted: bool) -> Any<u32> {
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

/// Um banco novo com esse dado. Com chave, tudo cifrado; sem, tudo em claro.
pub fn bank(dir: &Path, key: Option<[u8; 32]>) -> Any<(Arc<Database>, u32)> {
    let engine = Options {
        master_key: key.map(MasterKey::new),
        ..Options::default()
    };
    let db = Database::open(Env::os(), dir, engine, DbOptions::default())?.0;
    let epoch = fill(&db, key.is_some())?;
    Ok((Arc::new(db), epoch))
}

/// O cache de arquivos do sistema, solto. Precisa ser root.
pub fn drop_cache() -> bool {
    std::fs::write("/proc/sys/vm/drop_caches", "3").is_ok()
}

pub struct Running {
    pub client: FlightClient,
    pub url: String,
    pub token: String,
    stop: oneshot::Sender<()>,
    served: JoinHandle<jepa_types::Result<()>>,
}

impl Running {
    /// Por TCP, na mesma máquina, sem TLS.
    pub async fn start(db: &Arc<Database>, dir: &Path) -> Any<Self> {
        let auth = Auth::open(&Env::os(), dir)?;
        let token = std::fs::read_to_string(dir.join(TOKEN_FILE))?;
        let listener = bind("127.0.0.1:0".parse()?, None).await?;
        let url = format!("http://{}", listener.local_addr()?);
        let (stop, stopped) = oneshot::channel::<()>();
        let options = ServerOptions::default();
        let limit = options.max_message_bytes * 2;
        let served = tokio::spawn(serve(listener, db.clone(), auth, options, None, async {
            let _ = stopped.await;
        }));
        let channel = tonic::transport::Channel::from_shared(url.clone())?
            // Com a janela de fábrica, de 64 KB, mede-se o cliente, e não o servidor.
            .initial_stream_window_size(16 << 20)
            .initial_connection_window_size(64 << 20)
            .connect()
            .await?;
        let c = FlightServiceClient::new(channel).max_decoding_message_size(limit);
        let mut client = FlightClient::new_from_inner(c);
        client.add_header("authorization", &format!("Bearer {token}"))?;
        Ok(Self {
            client,
            url,
            token,
            stop,
            served,
        })
    }

    pub async fn stop(self) -> Any<()> {
        drop(self.client);
        let _ = self.stop.send(());
        self.served.await??;
        Ok(())
    }
}
