//! Quanto custa gravar, do primeiro passo mandado à trajetória fechada, e onde o
//! tempo vai. O cliente faz o que faz o de Python: abre a trajetória, manda os
//! passos em mensagens de até 128 ou 8 MB, espera a confirmação de todos e a fecha.
//!
//! ```bash
//! cargo run --release -p jepa-server --example medir_gravacao -- /pasta/no/disco
//! ```
//!
//! Os tamanhos são os de `experimentos/arquivos`. A linha "arquivo com `fsync`"
//! grava os mesmos bytes, um arquivo por trajetória, no mesmo disco: é o chão.

use arrow_array::RecordBatch;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::{Action, FlightClient, FlightDescriptor};
use futures::{StreamExt, TryStreamExt};
use jepa_engine::Options;
use jepa_server::arrow::{step_schema, steps_to_batch, Shape};
use jepa_server::auth::{Auth, TOKEN_FILE};
use jepa_server::db::{Database, DbOptions};
use jepa_server::service::{bind, serve, ServerOptions};
use jepa_testkit::Rng;
use jepa_types::io::{DirEntry, File, Fs, OpenMode, OsFs};
use jepa_types::{Dtype, Env, StepData};
use jepa_wal::MasterKey;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Instant;
use tonic::transport::Channel;

type Any<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

// --- O disco, com cronômetro ---

/// Quantas vezes, e quantos microssegundos ao todo.
#[derive(Debug, Default)]
struct Spent(AtomicU64, AtomicU64);

impl Spent {
    fn time<T>(&self, f: impl FnOnce() -> T) -> T {
        let t = Instant::now();
        let r = f();
        self.0.fetch_add(1, Relaxed);
        self.1.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        r
    }

    fn take(&self) -> (u64, f64) {
        (
            self.0.swap(0, Relaxed),
            self.1.swap(0, Relaxed) as f64 / 1e6,
        )
    }
}

#[derive(Debug, Default)]
struct Disk {
    write: Spent,
    sync_blocks: Spent,
    sync_log: Spent,
    sync_rest: Spent,
}

#[derive(Debug)]
struct Timed(Arc<Disk>);

#[derive(Debug)]
struct TimedFile(Arc<Disk>, Box<dyn File>, Kind);

#[derive(Debug, Clone, Copy)]
enum Kind {
    Blocks,
    Log,
    Rest,
}

impl Disk {
    fn sync(&self, k: Kind) -> &Spent {
        match k {
            Kind::Blocks => &self.sync_blocks,
            Kind::Log => &self.sync_log,
            Kind::Rest => &self.sync_rest,
        }
    }
}

impl Fs for Timed {
    fn open(&self, path: &Path, mode: OpenMode) -> io::Result<Box<dyn File>> {
        let has = |s: &str| path.components().any(|c| c.as_os_str() == s);
        let kind = match () {
            () if has("shards") => Kind::Blocks,
            () if has("log") => Kind::Log,
            () => Kind::Rest,
        };
        let f = OsFs.open(path, mode)?;
        Ok(Box::new(TimedFile(self.0.clone(), f, kind)))
    }
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        OsFs.create_dir_all(path)
    }
    fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        OsFs.read_dir(path)
    }
    fn exists(&self, path: &Path) -> io::Result<bool> {
        OsFs.exists(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        OsFs.rename(from, to)
    }
    fn remove_file(&self, path: &Path) -> io::Result<()> {
        OsFs.remove_file(path)
    }
    fn sync_dir(&self, path: &Path) -> io::Result<()> {
        self.0.sync_rest.time(|| OsFs.sync_dir(path))
    }
}

impl File for TimedFile {
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> io::Result<usize> {
        self.1.read_at(pos, buf)
    }
    fn write_at(&self, pos: u64, buf: &[u8]) -> io::Result<usize> {
        self.0.write.time(|| self.1.write_at(pos, buf))
    }
    fn len(&self) -> io::Result<u64> {
        self.1.len()
    }
    fn set_len(&self, len: u64) -> io::Result<()> {
        self.1.set_len(len)
    }
    fn sync(&self) -> io::Result<()> {
        self.0.sync(self.2).time(|| self.1.sync())
    }
    fn try_lock(&self) -> io::Result<bool> {
        self.1.try_lock()
    }
}

// --- O cliente ---

#[derive(Clone, Copy)]
struct Size {
    name: &'static str,
    grid: usize,
    dim: usize,
    steps: usize,
}

const SMALL: Size = Size {
    name: "pequeno",
    grid: 6,
    dim: 64,
    steps: 200,
};
const LARGE: Size = Size {
    name: "grande",
    grid: 16,
    dim: 384,
    steps: 100,
};

impl Size {
    fn shape(&self) -> Shape {
        Shape {
            dtype: Dtype::F16,
            patches: self.grid * self.grid,
            dim: self.dim,
            scenes: 1,
            action: 2,
            proprio: 0,
        }
    }

    fn step_bytes(&self) -> usize {
        self.grid * self.grid * self.dim * 2
    }

    /// As mensagens de uma trajetória, como o cliente de Python as corta.
    fn messages(&self) -> Any<Vec<RecordBatch>> {
        let shape = self.shape();
        let schema = step_schema(&shape, HashMap::new());
        let mut rng = Rng::new(7);
        let data: Vec<StepData> = (0..self.steps as u32)
            .map(|i| StepData {
                step_index: i,
                ts_capture_us: i as i64,
                // Entre 1 e 2, todos diferentes: o que importa é o tamanho.
                patches: (0..self.step_bytes() / 2)
                    .flat_map(|_| ((rng.next_u64() as u16 & 0x3ff) | 0x3c00).to_le_bytes())
                    .collect(),
                absent: vec![false; shape.patches],
                // O resumo é o banco que calcula.
                summary: Vec::new(),
                action_in: Some(vec![0.5; 2]),
                proprio: None,
                err_rel_max: 0.0,
            })
            .collect();
        let each = (8 << 20) / self.step_bytes();
        data.chunks(each.clamp(1, 128))
            .map(|c| Ok(steps_to_batch(&shape, &schema, c)?))
            .collect()
    }
}

#[derive(Clone)]
struct Client {
    channel: Channel,
    token: String,
    epoch: u64,
    encrypted: bool,
}

impl Client {
    fn flight(&self) -> Any<FlightClient> {
        let mut c = FlightClient::new(self.channel.clone());
        c.add_header("authorization", &format!("Bearer {}", self.token))?;
        Ok(c)
    }

    async fn act(&self, name: &str, mut body: Value) -> Any<Value> {
        body["v"] = json!(1);
        let a = Action::new(name.to_owned(), body.to_string());
        let all: Vec<_> = self.flight()?.do_action(a).await?.try_collect().await?;
        Ok(serde_json::from_slice(&all[0])?)
    }

    /// Uma trajetória inteira, até estar fechada no disco.
    async fn record(&self, key: String, messages: &[RecordBatch]) -> Any<()> {
        let t = self
            .act(
                "open_trajectory",
                json!({"source": "cam", "key": key, "without_people": !self.encrypted}),
            )
            .await?;
        let who = json!({"trajectory": t["trajectory"], "writer_token": t["writer_token"]});
        let mut head = json!({"v": 1, "op": "append", "epoch": self.epoch,
                              "weights_sha256": "a".repeat(64)});
        for (k, v) in who.as_object().into_iter().flatten() {
            head[k] = v.clone();
        }
        let sent: Vec<Result<RecordBatch, FlightError>> =
            messages.iter().cloned().map(Ok).collect();
        let data = FlightDataEncoderBuilder::new()
            .with_flight_descriptor(Some(FlightDescriptor::new_cmd(head.to_string())))
            .with_max_flight_data_size(usize::MAX)
            .build(futures::stream::iter(sent));
        let acks: Vec<_> = self.flight()?.do_put(data).await?.try_collect().await?;
        let last: Value = serde_json::from_slice(&acks.last().ok_or("sem resposta")?.app_metadata)?;
        let steps: usize = messages.iter().map(RecordBatch::num_rows).sum();
        if last["next_step"] != json!(steps) {
            return Err(format!("faltou confirmar: {last}").into());
        }
        self.act("close_trajectory", who).await?;
        Ok(())
    }
}

// --- As medidas ---

/// Um arquivo por trajetória, garantido no disco antes do próximo.
fn files(root: &Path, size: Size, n: usize) -> Any<f64> {
    let dir = tempfile::tempdir_in(root)?;
    let bytes = vec![7u8; size.step_bytes() * size.steps];
    let t = Instant::now();
    for k in 0..n {
        let f = OsFs.open(&dir.path().join(k.to_string()), OpenMode::CreateNew)?;
        f.write_all_at(0, &bytes)?;
        f.sync()?;
    }
    Ok(t.elapsed().as_secs_f64())
}

fn report(name: &str, size: Size, n: usize, secs: f64) {
    let mb = (n * size.steps * size.step_bytes()) as f64 / 1e6;
    println!(
        "   {:<8} {name:<30} {n:>4} trajetórias em {secs:>6.2} s   {:>6.1} por segundo   {:>6.1} MB/s",
        size.name,
        n as f64 / secs,
        mb / secs
    );
}

async fn bank(root: &Path, size: Size, key: Option<MasterKey>, runs: &[(usize, usize)]) -> Any<()> {
    let dir = tempfile::tempdir_in(root)?;
    let dir = dir.path();
    let disk = Arc::new(Disk::default());
    let env = Env {
        fs: Arc::new(Timed(disk.clone())),
        ..Env::os()
    };
    let encrypted = key.is_some();
    let engine = Options {
        master_key: key,
        ..Options::default()
    };
    let db = Arc::new(Database::open(env.clone(), dir, engine, DbOptions::default())?.0);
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
    let channel = Channel::from_shared(url)?
        .tcp_nodelay(true)
        .connect()
        .await?;
    let _ = FlightServiceClient::new(channel.clone());
    let mut c = Client {
        channel,
        token,
        epoch: 0,
        encrypted,
    };
    let e = c
        .act(
            "register_epoch",
            json!({
                "name": "medida", "dim": size.dim, "grid": [size.grid, size.grid], "dtype": "f16",
                "context_encoder": {"weights_sha256": "a".repeat(64), "license": "MIT"},
                "preprocess_sha256": "0".repeat(64),
            }),
        )
        .await?;
    c.epoch = e["epoch"].as_u64().ok_or("sem época")?;
    c.act(
        "approve_epoch",
        json!({"epoch": c.epoch, "person": "medida", "why": "dado sorteado"}),
    )
    .await?;
    let messages = Arc::new(size.messages()?);
    // A primeira cria o arquivo de blocos e aquece a conexão.
    c.record("aquecer".into(), &messages).await?;
    for &(together, n) in runs {
        for d in [
            &disk.write,
            &disk.sync_blocks,
            &disk.sync_log,
            &disk.sync_rest,
        ] {
            d.take();
        }
        let before = db.status()["lsn"].as_u64().unwrap_or(0);
        let t = Instant::now();
        futures::stream::iter(0..n)
            .map(|k| {
                let (c, m) = (c.clone(), messages.clone());
                tokio::spawn(async move { c.record(format!("{together}-{k}"), &m).await })
            })
            .buffer_unordered(together)
            .map(|r| r.map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?)
            .try_collect::<Vec<()>>()
            .await?;
        let secs = t.elapsed().as_secs_f64();
        let what = if encrypted { "cifrado" } else { "em claro" };
        report(&format!("{what}, {together} de cada vez"), size, n, secs);
        let records = db.status()["lsn"].as_u64().unwrap_or(0) - before;
        let show = |d: &Spent| {
            let (k, s) = d.take();
            format!("{k} em {s:.2} s")
        };
        println!(
            "            {records} registros no log; escrever {}; fsync dos blocos {}; do log {}; outros {}",
            show(&disk.write),
            show(&disk.sync_blocks),
            show(&disk.sync_log),
            show(&disk.sync_rest),
        );
    }
    let _ = stop.send(());
    served.await??;
    Ok(())
}

#[tokio::main]
async fn main() -> Any<()> {
    let root = std::env::args().nth(1).ok_or("diga uma pasta no disco")?;
    let root = Path::new(&root);
    let key = || Some(MasterKey::new([3; 32]));
    report("arquivo com `fsync`", SMALL, 400, files(root, SMALL, 400)?);
    bank(root, SMALL, None, &[(1, 100), (8, 400), (32, 400)]).await?;
    bank(root, SMALL, key(), &[(1, 100), (8, 400)]).await?;
    report("arquivo com `fsync`", LARGE, 48, files(root, LARGE, 48)?);
    bank(root, LARGE, None, &[(1, 48), (8, 48)]).await?;
    bank(root, LARGE, key(), &[(1, 48), (8, 48)]).await?;
    Ok(())
}
