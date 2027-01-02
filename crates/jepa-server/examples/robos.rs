//! Robôs gravando pela rede, no passo de referência: 256 *patches* de 1.024 números em
//! `f16`, 512 KiB, 10 vezes por segundo, cifrados. O servidor é outro processo, e o
//! tempo conta do envio à resposta, **no cliente**. No fim o servidor é morto com
//! `kill -9`, sobe de novo, e cada passo confirmado é lido pela rede e comparado.
//!
//! ```bash
//! cargo run --release -p jepa-server --example robos -- /pasta/no/disco minutos [robôs] [treino]
//! ```
//!
//! Com `treino`, um treinador pede lotes de 4 janelas de 16 passos sem parar, ao mesmo
//! tempo. Nada se apaga durante a medida: 20 robôs ocupam 6,3 GB por minuto.

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int64Type, UInt32Type};
use arrow_array::{Array, RecordBatch};
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::{Action, FlightClient, FlightDescriptor, Ticket};
use futures::TryStreamExt;
use half::f16;
use jepa_server::api::{parse, RegisterEpoch};
use jepa_server::arrow::{step_schema, steps_to_batch, Shape};
use jepa_server::auth::TOKEN_FILE;
use jepa_server::cli::{self, ENDPOINT_FILE};
use jepa_server::service::ServerOptions;
use jepa_testkit::Rng;
use jepa_types::{Env, StepData};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::time::{sleep, sleep_until, Instant};

const PERIOD: Duration = Duration::from_millis(100);
const DIM: usize = 1024;
const SIDE: usize = 16;
/// Quadros inventados de antemão. Cada passo leva uma marca só dele.
const FRAMES: usize = 128;

type Any<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct Film(Vec<Vec<u8>>);

impl Film {
    fn new() -> Self {
        let mut rng = Rng::new(7);
        let mut z: Vec<f32> = (0..SIDE * SIDE * DIM)
            .map(|_| rng.normal() as f32)
            .collect();
        let frames = (0..FRAMES).map(|_| {
            for x in &mut z {
                *x = 0.8 * *x + 0.6 * rng.normal() as f32;
            }
            z.iter()
                .flat_map(|x| f16::from_f32(*x).to_le_bytes())
                .collect()
        });
        Self(frames.collect())
    }

    fn step(&self, robot: u32, i: u32) -> StepData {
        let mut patches = self.0[(robot * 31 + i) as usize % FRAMES].clone();
        // `f16` só conta certo até 2.048, e por isso o passo vai em dois números.
        let mark = [robot, i / 1000, i % 1000].map(|x| x as f32);
        for (k, m) in mark.iter().enumerate() {
            patches[k * 2..k * 2 + 2].copy_from_slice(&f16::from_f32(*m).to_le_bytes());
        }
        StepData {
            step_index: i,
            ts_capture_us: i64::from(i) * 100_000,
            patches,
            action_in: Some(mark.to_vec()),
            ..StepData::default()
        }
    }
}

fn epoch_order() -> Value {
    json!({
        "v": 1, "name": "referência", "dim": DIM, "grid": [SIDE, SIDE], "dtype": "f16",
        "context_encoder": {"weights_sha256": "a".repeat(64), "license": "MIT"},
        "preprocess_sha256": "0".repeat(64),
    })
}

/// O servidor de verdade, em outro processo.
struct Server {
    child: Child,
    url: String,
    token: String,
}

impl Server {
    async fn start(dir: &Path) -> Any<Self> {
        let _ = std::fs::remove_file(dir.join(ENDPOINT_FILE));
        let child = Command::new(std::env::current_exe()?)
            .arg(dir)
            .arg("servidor")
            .stdout(Stdio::null())
            .spawn()?;
        let url = loop {
            if let Ok(s) = std::fs::read_to_string(dir.join(ENDPOINT_FILE)) {
                break s.trim().replace("grpc://", "http://");
            }
            sleep(Duration::from_millis(5)).await;
        };
        let token = std::fs::read_to_string(dir.join(TOKEN_FILE))?;
        Ok(Self { child, url, token })
    }

    async fn client(&self) -> Any<FlightClient> {
        let channel = tonic::transport::Channel::from_shared(self.url.clone())?
            .connect()
            .await?;
        let limit = ServerOptions::default().max_message_bytes * 2;
        let c = FlightServiceClient::new(channel).max_decoding_message_size(limit);
        let mut c = FlightClient::new_from_inner(c);
        c.add_header("authorization", &format!("Bearer {}", self.token.trim()))?;
        Ok(c)
    }

    /// Segundos de processador e memória em MB.
    fn usage(&self) -> (f64, f64) {
        let of = |f: &str| {
            std::fs::read_to_string(format!("/proc/{}/{f}", self.child.id())).unwrap_or_default()
        };
        let stat = of("stat");
        let f: Vec<&str> = stat
            .rsplit(')')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .collect();
        // 100 por segundo em todo Linux comum.
        let ticks = |k: usize| f.get(k).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
        let status = of("status");
        let kb = status.lines().find_map(|l| l.strip_prefix("VmRSS:"));
        let kb = kb.and_then(|l| l.trim().trim_end_matches(" kB").parse::<f64>().ok());
        ((ticks(11) + ticks(12)) / 100.0, kb.unwrap_or(0.0) / 1024.0)
    }
}

async fn action(c: &mut FlightClient, name: &str, mut body: Value) -> Any<Value> {
    body["v"] = json!(1);
    let a = Action::new(name, body.to_string());
    let all: Vec<_> = c.do_action(a).await?.try_collect().await?;
    Ok(serde_json::from_slice(&all[0])?)
}

#[derive(Default)]
struct Tally {
    done: AtomicU64,
    waits: Mutex<Vec<f64>>,
    /// Maior atraso do próprio gerador, em ms.
    late: AtomicU64,
    /// Bytes de lotes que o treinador recebeu.
    trained: AtomicU64,
}

/// Um robô: um passo a cada 100 ms, na hora certa, sem esperar a resposta do anterior.
/// Devolve a trajetória e até onde o servidor confirmou, quando a conexão cai.
async fn robot(
    n: u32,
    of: u32,
    mut c: FlightClient,
    film: Arc<Film>,
    shape: Shape,
    epoch: u64,
    tally: Arc<Tally>,
) -> Any<(u64, u32)> {
    let t = json!({"source": format!("robô {n}"), "key": "0"});
    let t = action(&mut c, "open_trajectory", t).await?;
    let order = json!({
        "v": 1, "op": "append", "epoch": epoch, "trajectory": t["trajectory"],
        "writer_token": t["writer_token"], "weights_sha256": "a".repeat(64),
    });
    // Espalhados no tempo, como robôs de verdade.
    let start = Instant::now() + PERIOD * n / of;
    let sent = Arc::new(Mutex::new(VecDeque::new()));
    let schema = step_schema(&shape, HashMap::new());
    let (times, lateness) = (sent.clone(), tally.clone());
    let steps = futures::stream::unfold(0u32, move |i| {
        let (film, schema, times, tally) = (
            film.clone(),
            schema.clone(),
            times.clone(),
            lateness.clone(),
        );
        async move {
            let batch = steps_to_batch(&shape, &schema, &[film.step(n, i)]);
            let when = start + PERIOD * i;
            sleep_until(when).await;
            let late = when.elapsed().as_millis() as u64;
            tally.late.fetch_max(late, Relaxed);
            times.lock().unwrap().push_back(Instant::now());
            let batch =
                batch.map_err(|e| arrow_flight::error::FlightError::ExternalError(e.into()));
            Some((batch, i + 1))
        }
    });
    let data = FlightDataEncoderBuilder::new()
        .with_max_flight_data_size(usize::MAX)
        .with_flight_descriptor(Some(FlightDescriptor::new_cmd(order.to_string())))
        .build(steps);
    let mut acks = c.do_put(data).await?;
    let mut done = 0u32;
    while let Ok(Some(r)) = acks.try_next().await {
        let v: Value = serde_json::from_slice(&r.app_metadata)?;
        let next = v["next_step"].as_u64().unwrap_or(0) as u32;
        let mut sent = sent.lock().unwrap();
        let mut waits = tally.waits.lock().unwrap();
        for _ in done..next {
            let at: Instant = sent.pop_front().expect("só se confirma o que foi mandado");
            waits.push(at.elapsed().as_secs_f64() * 1e3);
        }
        tally.done.fetch_add(u64::from(next - done), Relaxed);
        done = next;
    }
    Ok((t["trajectory"].as_u64().unwrap_or(0), done))
}

/// Pede lotes de treino até o servidor sair do ar.
async fn trainer(mut c: FlightClient, epoch: u64, tally: Arc<Tally>, stop: Arc<AtomicBool>) {
    while !stop.load(Relaxed) {
        // O começo não tem janela avaliada, e o pedido novo enxerga o que chegou depois.
        let order = json!({
            "v": 1, "op": "replay", "epoch": epoch, "window": 16, "context": 8,
            "batch_size": 4, "seed": 1, "batches": 64,
        });
        let Ok(mut s) = c.do_get(Ticket::new(order.to_string())).await else {
            sleep(Duration::from_secs(1)).await;
            continue;
        };
        while let Ok(Some(b)) = s.try_next().await {
            let size = b.columns().iter().map(|c| c.to_data());
            let size: usize = size.filter_map(|d| d.get_slice_memory_size().ok()).sum();
            tally.trained.fetch_add(size as u64, Relaxed);
        }
    }
}

fn percentile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    let at = ((v.len().max(1) - 1) as f64 * q).round() as usize;
    v.get(at).copied().unwrap_or(f64::NAN)
}

/// Quantas linhas do lote são iguais ao que o robô mandou.
fn equal(b: &RecordBatch, film: &Film, robot: u32) -> u64 {
    let index = b["step_index"].as_primitive::<UInt32Type>();
    let ts = b["ts_capture_us"].as_primitive::<Int64Type>();
    let (patches, actions) = (
        b["patches"].as_fixed_size_list(),
        b["action_in"].as_fixed_size_list(),
    );
    (0..b.num_rows())
        .filter(|&k| {
            let want = film.step(robot, index.value(k));
            let data = patches.value(k).to_data();
            let (at, len) = (data.offset() * 2, data.len() * 2);
            let action = actions.value(k);
            data.buffers()[0].as_slice()[at..at + len] == want.patches[..]
                && ts.value(k) == want.ts_capture_us
                && action.as_primitive::<Float32Type>().values()[..]
                    == want.action_in.as_deref().unwrap_or_default()[..]
        })
        .count() as u64
}

async fn measure(dir: &Path, minutes: f64, robots: u32, train: bool) -> Any<()> {
    let film = Arc::new(Film::new());
    let mut server = Server::start(dir).await?;
    let mut c = server.client().await?;
    let order = epoch_order();
    let spec = parse::<RegisterEpoch>(order.to_string().as_bytes())?.spec()?;
    let shape = Shape::new(&spec, 3, 0);
    let epoch = action(&mut c, "register_epoch", order).await?["epoch"]
        .as_u64()
        .unwrap_or(0);
    let who = json!({"epoch": epoch, "person": "medida", "why": "dado sorteado"});
    action(&mut c, "approve_epoch", who).await?;

    println!("{robots} robôs pela rede, {minutes} minutos, treino ao mesmo tempo: {train}\n");
    println!("| Minuto | Passos/s | Do envio à resposta, p50 / p99 / maior (ms) | Maior atraso do gerador (ms) | Servidor: processador (núcleos) | Servidor: memória (MB) | Lotes de treino (MB/s) |");
    println!("|---|---|---|---|---|---|---|");
    let (tally, stop) = (Arc::new(Tally::default()), Arc::new(AtomicBool::new(false)));
    let mut all = Vec::new();
    for n in 0..robots {
        let c = server.client().await?;
        let r = robot(n, robots, c, film.clone(), shape, epoch, tally.clone());
        all.push(tokio::spawn(r));
    }
    let training = match train {
        true => Some(tokio::spawn(trainer(
            server.client().await?,
            epoch,
            tally.clone(),
            stop.clone(),
        ))),
        false => None,
    };
    let (start, ticks) = (Instant::now(), (minutes * 2.0).round() as u32);
    let (mut at, mut cpu) = (start, server.usage().0);
    for tick in 1..=ticks {
        sleep_until(start + Duration::from_secs(30) * tick).await;
        let secs = at.elapsed().as_secs_f64();
        let mut w = std::mem::take(&mut *tally.waits.lock().unwrap());
        let (now, memory) = server.usage();
        println!(
            "| {:.1} | {:.1} | {:.0} / {:.0} / {:.0} | {} | {:.2} | {memory:.0} | {:.0} |",
            start.elapsed().as_secs_f64() / 60.0,
            tally.done.swap(0, Relaxed) as f64 / secs,
            percentile(&mut w, 0.5),
            percentile(&mut w, 0.99),
            percentile(&mut w, 1.0),
            tally.late.swap(0, Relaxed),
            (now - cpu) / secs,
            tally.trained.swap(0, Relaxed) as f64 / secs / 1e6,
        );
        (at, cpu) = (Instant::now(), now);
    }

    // Com todos ainda gravando.
    stop.store(true, Relaxed);
    server.child.kill()?;
    server.child.wait()?;
    let mut confirmed = Vec::new();
    for r in all {
        confirmed.push(r.await??);
    }
    if let Some(t) = training {
        t.await?;
    }
    let total: u64 = confirmed.iter().map(|c| u64::from(c.1)).sum();
    println!("\nservidor morto com todos gravando. Confirmados: {total} passos");

    let t = Instant::now();
    let mut server = Server::start(dir).await?;
    println!("no ar de novo em {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let mut c = server.client().await?;
    let (t, mut same, mut rows) = (Instant::now(), 0, 0);
    for (n, (trajectory, end)) in (0..).zip(&confirmed) {
        let order = json!({
            "v": 1, "op": "read", "epoch": epoch, "trajectory": trajectory, "from": 0, "to": end,
        });
        let mut s = c.do_get(Ticket::new(order.to_string())).await?;
        while let Some(b) = s.try_next().await? {
            rows += b.num_rows() as u64;
            same += equal(&b, &film, n);
        }
    }
    println!(
        "lidos pela rede e comparados: {rows} passos em {:.0} s; faltam {}; diferentes: {}",
        t.elapsed().as_secs_f64(),
        total - rows,
        rows - same
    );
    server.child.kill()?;
    server.child.wait()?;
    assert!(total > 0 && rows == total && same == total);
    Ok(())
}

fn main() -> Any<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "uso: robos /pasta/no/disco minutos [robôs] [treino]";
    let dir = Path::new(args.first().ok_or(usage)?).to_owned();
    if args.last().is_some_and(|a| a == "servidor") {
        let serve = ["serve", &args[0], "--listen", "127.0.0.1:0"].map(str::to_owned);
        std::process::exit(cli::run(&Env::os(), serve, &mut std::io::stdout()));
    }
    let dir = dir.join("robos");
    assert!(!dir.exists(), "{} já existe", dir.display());
    std::fs::create_dir_all(&dir)?;
    let minutes = args.get(1).ok_or(usage)?.parse()?;
    let robots = args.get(2).and_then(|n| n.parse().ok()).unwrap_or(20);
    let train = args.iter().any(|a| a == "treino");
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(measure(&dir, minutes, robots, train))
}
