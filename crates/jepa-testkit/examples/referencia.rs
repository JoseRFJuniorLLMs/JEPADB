//! A meta de ingestão da SPEC-010: 20 fluxos de referência a 10 passos por segundo,
//! 105 MB/s, e no fim o processo é morto e **cada passo confirmado** é relido e
//! comparado com o que foi mandado.
//!
//! Um passo são 256 *patches* de 1.024 números em `f16`, 512 KiB, cifrados. Uma
//! hora disso são 378 GB. Para caber em disco menor, cada robô guarda só os últimos
//! trajetos de um minuto: os velhos são apagados e o espaço deles é liberado
//! enquanto a gravação segue. Com o vigia ligado e o índice de busca em dia.
//!
//! ```bash
//! cargo run --release -p jepa-testkit --example referencia -- /pasta/no/disco minutos guardar [robôs]
//! ```

use half::f16;
use jepa_catalog::{Actor, Event, Origin, SourceSpec, TrackKey, TrajectorySpec};
use jepa_engine::{Engine, Options};
use jepa_index_vector::{IndexOptions, VectorIndex};
use jepa_ingest::watchdog::{check_reference, WatchdogWorker};
use jepa_ingest::{Ingest, IngestConfig, IngestWorker, TrackSpec, Watchdog, WatchdogConfig};
use jepa_testkit::Rng;
use jepa_types::*;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const HZ: u64 = 10;
/// Um trajeto: um minuto.
const TRIP: u64 = 60 * HZ;
const DIM: usize = 1024;
const PATCHES: usize = 256;
/// Quadros inventados de antemão: sortear 52 milhões de números por segundo
/// ocuparia a máquina no lugar do banco. Cada passo leva uma marca só dele.
const FRAMES: usize = 128;
const WEIGHTS: [u8; 32] = [1; 32];

/// Quantos robôs. Mais que os 20 da meta servem para achar o limite da máquina.
static ROBOTS: OnceLock<u64> = OnceLock::new();

fn robots() -> u64 {
    *ROBOTS.get().unwrap_or(&20)
}

/// O passo do minuto em que o robô começa: cada um troca de trajeto em outro momento.
fn offset(robot: u64) -> u64 {
    robot * TRIP / robots()
}

struct Film(Vec<Vec<u8>>);

impl Film {
    fn new() -> Self {
        let mut rng = Rng::new(7);
        let mut z: Vec<f32> = (0..PATCHES * DIM).map(|_| rng.normal() as f32).collect();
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

    fn step(&self, robot: u64, trip: u64, i: u64) -> StepInput {
        let mut patches = self.0[(robot * 31 + trip * 7 + i) as usize % FRAMES].clone();
        let mark = [robot, trip, i].map(|x| x as f32);
        for (k, m) in mark.iter().enumerate() {
            patches[k * 2..k * 2 + 2].copy_from_slice(&f16::from_f32(*m).to_le_bytes());
        }
        StepInput {
            patches,
            ts_capture_us: ((trip * TRIP + i) * 1_000_000 / HZ) as i64,
            action_in: Some(mark.to_vec()),
            ..StepInput::default()
        }
    }
}

fn space() -> EpochSpec {
    let encoder = EncoderId {
        weights_sha256: WEIGHTS,
        license: "MIT".into(),
        ema_of: None,
    };
    EpochSpec {
        context_encoder: encoder.clone(),
        target_encoder: encoder,
        preprocess_sha256: [2; 32],
        normalization: Normalization::None,
        latent_dim: DIM as u32,
        grid: (16, 16),
        tubelet: (1, 16, 16),
        dtype: Dtype::F16,
        metric: Metric::Cosine,
        lossy_allowed: false,
    }
}

fn options() -> Options {
    let mut o = Options::default();
    // Com 10 minutos, o padrão, o apagado ficaria no disco tempo demais para o disco
    // desta medida.
    o.storage.gc_grace_s = 20;
    o
}

fn memory_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = s
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:")?.trim().strip_suffix(" kB"));
    let kb = kb.and_then(|k| k.trim().parse::<f64>().ok());
    kb.unwrap_or(f64::NAN) / 1024.0
}

/// Segundos de processador gastos por este processo.
fn cpu_s() -> f64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let after = s.rsplit(')').next().unwrap_or_default();
    let f: Vec<&str> = after.split_whitespace().collect();
    let ticks = |k: usize| f.get(k).and_then(|x| x.parse::<f64>().ok());
    // 100 por segundo em todo Linux comum.
    (ticks(11).unwrap_or(f64::NAN) + ticks(12).unwrap_or(f64::NAN)) / 100.0
}

fn disk_gb(dir: &Path) -> f64 {
    let all = std::fs::read_dir(dir).into_iter().flatten().flatten();
    all.map(|e| match e.metadata() {
        Ok(m) if m.is_dir() => disk_gb(&e.path()),
        Ok(m) => m.len() as f64 / 1e9,
        Err(_) => 0.0,
    })
    .sum()
}

fn percentile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(((v.len().max(1) - 1) as f64 * q).round() as usize)
        .copied()
        .unwrap_or(f64::NAN)
}

fn name(robot: u64, trip: u64) -> (String, String) {
    (format!("robô {robot}"), format!("{trip}"))
}

fn trajectory(db: &Engine, robot: u64, trip: u64) -> Result<TrajectoryId> {
    let (source, key) = name(robot, trip);
    db.update(|d| {
        let source = d.source(&SourceSpec {
            name: source,
            domain: "referência".into(),
            without_people: false,
        })?;
        d.trajectory(&TrajectorySpec {
            source,
            key,
            origin: Origin::Simulated,
            media: None,
        })
    })
}

/// O que os robôs contam desde a última linha da tabela.
#[derive(Default)]
struct Tally {
    done: AtomicU64,
    waits: Mutex<Vec<f64>>,
    /// Maior atraso do próprio gerador. Se passar de alguns milissegundos, quem não
    /// deu conta foi a máquina, e não só o banco.
    late: AtomicU64,
}

/// Um robô: um passo a cada 100 ms, na hora certa, e outra linha que espera cada
/// resposta. Avisa na saída o que foi confirmado.
fn robot(
    n: u64,
    film: &Film,
    db: &Engine,
    ingest: &Arc<Ingest>,
    epoch: EpochId,
    tally: &Tally,
) -> Result<()> {
    // Espalhados no tempo, como robôs de verdade.
    let start = Instant::now() + Duration::from_millis(n * 1000 / HZ / robots());
    let offset = offset(n);
    let (tx, rx) = mpsc::channel::<(u64, Instant, _)>();
    std::thread::scope(|s| {
        s.spawn(move || {
            for (trip, sent, ticket) in rx {
                let ticket: jepa_ingest::Ticket = ticket;
                match ticket.wait(Duration::from_secs(120)) {
                    Some(Ok(ack)) => {
                        let ms = sent.elapsed().as_secs_f64() * 1e3;
                        tally.waits.lock().unwrap().push(ms);
                        tally.done.fetch_add(1, Relaxed);
                        // Uma linha por bloco basta: a confirmação vale até o fim.
                        if ack.steps.end % 16 == 0 || ack.steps.end as u64 == TRIP {
                            println!("ok {n} {trip} {}", ack.steps.end);
                        }
                    }
                    other => println!("erro {n} {trip} {other:?}"),
                }
            }
        });
        let mut out = None;
        for i in 0.. {
            let (trip, step) = ((i + offset) / TRIP, (i + offset) % TRIP);
            let first = if trip == 0 { offset } else { 0 };
            if step == first {
                let t = trajectory(db, n, trip)?;
                out = Some(ingest.writer(t)?.track(&TrackSpec {
                    action_dim: 3,
                    ..TrackSpec::new(epoch, Role::Shared, WEIGHTS)
                })?);
            }
            let input = film.step(n, trip, step);
            let when = start + Duration::from_millis(i * 1000 / HZ);
            match when.checked_duration_since(Instant::now()) {
                Some(d) => std::thread::sleep(d),
                None => {
                    tally
                        .late
                        .fetch_max(when.elapsed().as_millis() as u64, Relaxed);
                }
            }
            let (track, sent) = (out.as_ref().expect("aberta acima"), Instant::now());
            let ticket = loop {
                match track.submit((step - first) as u32, std::slice::from_ref(&input)) {
                    Err(Error::Busy { retry_after_ms }) => {
                        std::thread::sleep(Duration::from_millis(retry_after_ms))
                    }
                    other => break other?,
                }
            };
            let _ = tx.send((trip, sent, ticket));
        }
        Ok(())
    })
}

/// O processo que vai ser morto.
fn child(dir: &Path, keep: u64) -> Result<()> {
    let (db, _) = Engine::open(Env::os(), dir, options())?;
    let db = Arc::new(db);
    let film = Film::new();
    let config = WatchdogConfig::default();
    let epoch = db.update(|d| d.epoch("referência", &space()))?;
    let reference = (0..FRAMES as u64).map(|i| film.step(0, 0, i)).collect();
    // Mais pedaços de cada quadro, para a amostra ter o tamanho da de uma janela.
    let many = WatchdogConfig {
        patches_per_step: config.window_for(DIM) / FRAMES,
        ..config.clone()
    };
    let check = check_reference(
        &many,
        db.snapshot().epoch_or(epoch)?,
        &[(Role::Shared, reference)],
    )?;
    assert!(check.passed, "{check:?}");
    db.update(|d| d.push(Event::EpochChecked(check)))?;
    let ingest = Ingest::new(db.clone(), Env::os(), IngestConfig::default())?;
    let _committer = IngestWorker::start(ingest.clone()).expect("abre a linha");
    let watchdog = Arc::new(Watchdog::new(config, Env::os().clock));
    let patrol = WatchdogWorker::start(watchdog, db.clone(), Duration::from_secs(1));
    let patrol = patrol.expect("abre a linha");

    let tally = Tally::default();
    println!("| Minuto | Passos/s | Resposta p50 / p99 / maior (ms) | Maior atraso do gerador (ms) | Processador (núcleos) | Memória (MB) | Disco (GB) | À espera do vigia | Índice, o novo (ms) | Compactar e coletar (ms) |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    std::thread::scope(|s| -> Result<()> {
        for n in 0..robots() {
            let (film, db, ingest, tally) = (&film, &db, &ingest, &tally);
            s.spawn(move || {
                if let Err(e) = robot(n, film, db, ingest, epoch, tally) {
                    println!("erro {n} 0 {e}");
                }
            });
        }
        let mut index = VectorIndex::new(IndexOptions {
            step_stride: 1,
            threads: 1,
        })?;
        let start = Instant::now();
        let (mut last, mut cpu, mut at) = (0, cpu_s(), Instant::now());
        let (mut slow_index, mut slow_compact) = (0.0f64, 0.0f64);
        for tick in 1.. {
            std::thread::sleep(Duration::from_secs(5 * tick).saturating_sub(start.elapsed()));
            // Os trajetos velhos de cada robô.
            for n in 0..robots() {
                let now = (start.elapsed().as_secs() * HZ + offset(n)) / TRIP;
                let Some(old) = now.checked_sub(keep) else {
                    continue;
                };
                let t = trajectory(&db, n, old)?;
                if !db.snapshot().trajectory_or(t).is_ok_and(|t| t.erased) {
                    println!("apaga {n} {old}");
                    db.erase(t, &Actor::Person("retenção".into()))?;
                }
            }
            let t = Instant::now();
            let c = db.compact(0.8)?;
            assert!(c.unreadable.is_empty(), "{c:?}");
            slow_compact = slow_compact.max(t.elapsed().as_secs_f64() * 1e3);
            let t = Instant::now();
            index.catch_up(&db.snapshot(), db.log(), &*db)?;
            slow_index = slow_index.max(t.elapsed().as_secs_f64() * 1e3);
            if tick % 6 == 0 {
                let (now, secs) = (tally.done.load(Relaxed), at.elapsed().as_secs_f64());
                let mut w = std::mem::take(&mut *tally.waits.lock().unwrap());
                println!(
                    "| {:.1} | {:.1} | {:.0} / {:.0} / {:.0} | {} | {:.2} | {:.0} | {:.1} | {} | {slow_index:.0} | {slow_compact:.0} |",
                    start.elapsed().as_secs_f64() / 60.0,
                    (now - last) as f64 / secs,
                    percentile(&mut w, 0.5),
                    percentile(&mut w, 0.99),
                    percentile(&mut w, 1.0),
                    tally.late.swap(0, Relaxed),
                    (cpu_s() - cpu) / secs,
                    memory_mb(),
                    disk_gb(dir),
                    patrol.status().total.pending_steps,
                );
                (last, cpu, at) = (now, cpu_s(), Instant::now());
                (slow_index, slow_compact) = (0.0, 0.0);
            }
        }
        Ok(())
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = || Error::Invalid("uso: referencia /pasta/no/disco minutos guardar [robôs]".into());
    let number = |k: usize| args.get(k).and_then(|x| x.parse::<f64>().ok());
    let dir = PathBuf::from(args.first().ok_or_else(usage)?).join("referencia");
    let (minutes, keep) = (number(1).ok_or_else(usage)?, number(2).ok_or_else(usage)?);
    if let Some(n) = number(3) {
        let _ = ROBOTS.set(n as u64);
    }
    if args.last().is_some_and(|a| a == "filho") {
        return child(&dir, keep as u64);
    }
    assert!(!dir.exists(), "{} já existe", dir.display());
    assert!(
        keep >= 2.0,
        "apagar o trajeto de agora há pouco pegaria passo a caminho"
    );
    println!(
        "{} robôs, {minutes} minutos, guardando {keep} trajetos de cada um\n",
        robots()
    );

    let io = |e: std::io::Error| Error::io("o processo filho", &e);
    let mut child = Command::new(std::env::current_exe().map_err(io)?)
        .args(&args)
        .arg("filho")
        .stdout(Stdio::piped())
        .spawn()
        .map_err(io)?;
    let out = BufReader::new(child.stdout.take().expect("pedida acima"));
    let heard = std::thread::spawn(move || {
        let mut acked: BTreeMap<(u64, u64), u64> = BTreeMap::new();
        let (mut erased, mut errors) = (BTreeSet::new(), Vec::new());
        for l in out.lines().map_while(std::result::Result::ok) {
            let f: Vec<&str> = l.split(' ').collect();
            let n = |k: usize| f.get(k).and_then(|x| x.parse::<u64>().ok());
            match (f[0], n(1), n(2), n(3)) {
                // A última linha pode ter saído pela metade, e então diz menos.
                ("ok", Some(r), Some(t), Some(end)) => {
                    let e = acked.entry((r, t)).or_default();
                    *e = end.max(*e);
                }
                ("apaga", Some(r), Some(t), _) => drop(erased.insert((r, t))),
                ("erro", ..) => errors.push(l),
                _ => println!("{l}"),
            }
        }
        (acked, erased, errors)
    });
    std::thread::sleep(Duration::from_secs_f64(minutes * 60.0));
    child.kill().map_err(io)?;
    child.wait().map_err(io)?;
    let (acked, erased, errors) = heard.join().expect("a leitura não entra em pânico");
    let total: u64 = acked.values().sum();
    println!(
        "\nprocesso morto. Confirmados: {total} passos em {} trajetos; {} apagados; {} erros",
        acked.len(),
        erased.len(),
        errors.len()
    );
    errors.iter().take(5).for_each(|e| println!("  {e}"));
    println!("no disco: {:.1} GB", disk_gb(&dir));

    let t = Instant::now();
    let (db, r) = Engine::open(Env::os(), &dir, options())?;
    println!(
        "reabrir: {:.0} ms; cauda cortada do log: {:?}; blocos sem nome cortados: {:.1} MB",
        t.elapsed().as_secs_f64() * 1e3,
        r.tail_cut.is_some(),
        r.storage.cut_bytes as f64 / 1e6
    );
    assert!(r.storage.damaged.is_empty(), "{:?}", r.storage.damaged);

    let film = Film::new();
    let snap = db.snapshot();
    let (t, mut read, mut lost, mut wrong) = (Instant::now(), 0u64, 0u64, 0u64);
    for (&(n, trip), &end) in acked.iter().filter(|(k, _)| !erased.contains(k)) {
        let id = trajectory(&db, n, trip)?;
        let track = TrackKey {
            epoch: EpochId(1),
            role: Role::Shared,
            trajectory: id,
        };
        let has = snap.track(&track).map_or(0, |k| k.end as u64);
        lost += end.saturating_sub(has);
        let first = if trip == 0 { offset(n) } else { 0 };
        for b in snap.blocks_in(track, 0..end.min(has) as u32) {
            for s in db.read_steps(&b.block, b.block.steps(), Want::ALL)? {
                let want = film.step(n, trip, first + s.step_index as u64);
                let ok = s.patches == want.patches
                    && s.action_in == want.action_in
                    && s.ts_capture_us == want.ts_capture_us;
                wrong += u64::from(!ok);
                read += 1;
            }
        }
    }
    println!(
        "relidos e comparados: {read} passos em {:.0} s; confirmados que faltam: {lost}; diferentes: {wrong}",
        t.elapsed().as_secs_f64()
    );
    assert!(lost == 0 && wrong == 0 && read > 0 && errors.is_empty());
    Ok(())
}
