//! Todo limiar é um parâmetro com nome, e o valor que as specs dizem é o do código.

use jepa_engine::Options as Engine;
use jepa_index_vector::IndexOptions;
use jepa_ingest::{IngestConfig, WatchdogConfig};
use jepa_replay::ReplayPolicy;
use jepa_server::db::DbOptions;
use jepa_server::service::ServerOptions;
use jepa_storage::Options as Storage;
use jepa_wal::LogOptions;
use std::collections::BTreeMap;
use std::path::Path;

/// "8.192, e nunca menos", "256 MiB", "0,05 × d", "1 GiB". `None`: não é número.
fn number(cell: &str) -> Option<f64> {
    let digits: String = cell
        .chars()
        .take_while(|c| c.is_ascii_digit() || ".,".contains(*c))
        .collect();
    let unit = cell[digits.len()..].trim_start();
    let n = digits.trim_end_matches(['.', ',']).replace('.', "");
    let n: f64 = n.replace(',', ".").parse().ok()?;
    let scale = [("KiB", 10), ("MiB", 20), ("GiB", 30)];
    let of = scale.iter().find(|(u, _)| unit.starts_with(u));
    Some(n * of.map_or(1.0, |(_, s)| (1u64 << s) as f64))
}

#[test]
fn numeros_como_as_specs_escrevem() {
    for (text, want) in [
        ("8.192, e nunca menos", Some(8192.0)),
        ("0,05 × d: abaixo", Some(0.05)),
        ("256 MiB", Some(268_435_456.0)),
        ("2 lotes", Some(2.0)),
        ("do cliente", None),
    ] {
        assert_eq!(number(text), want, "{text}");
    }
}

/// O que o código usa quando ninguém diz nada. Os campos são abertos um a um: um
/// parâmetro novo não compila aqui até ganhar nome, e o teste falha até ele entrar
/// numa spec.
fn defaults() -> BTreeMap<&'static str, f64> {
    let Engine {
        master_key: _,
        log: LogOptions { segment_max_bytes },
        storage:
            Storage {
                shard_max_bytes,
                max_open_files,
                gc_grace_s,
            },
        checkpoint_every,
        checkpoints_kept,
        background: _,
    } = Engine::default();
    let ServerOptions {
        max_message_bytes,
        max_calls,
        stream_buffer,
    } = ServerOptions::default();
    let DbOptions {
        ingest:
            IngestConfig {
                queue_max_bytes,
                max_block_steps,
                max_block_bytes,
                max_block_delay_ms,
                commit_interval_ms,
                max_group_bytes,
            },
        busy_wait,
        max_read_steps,
        deliveries_per_record,
        read_threads: _,
        tables_kept,
        index: IndexOptions {
            step_stride,
            threads: _,
        },
        watchdog:
            WatchdogConfig {
                window_vectors,
                min_samples_per_dim,
                patches_per_step,
                max_stretch,
                repeat_tolerance,
                still,
                non_finite_quarantine,
                rank_suspect,
                rank_quarantine,
                spread_suspect,
                norm_suspect,
                norm_quarantine,
                norm_floor,
                constant,
                baseline_windows,
                reference_rank,
                idle_ms,
                short_vectors,
            },
        watchdog_pause,
        compact_pause,
        compact_min_dead,
        background: _,
    } = DbOptions::default();
    let replay = ReplayPolicy::jepadb(16, 8);
    assert_eq!(replay.max_weight, None);
    BTreeMap::from([
        ("log.segment_max_bytes", segment_max_bytes as f64),
        ("storage.shard_max_bytes", shard_max_bytes as f64),
        ("storage.max_open_files", max_open_files as f64),
        ("storage.gc_grace_s", gc_grace_s as f64),
        ("catalog.checkpoint_every_events", checkpoint_every as f64),
        ("catalog.checkpoints_kept", checkpoints_kept as f64),
        ("server.max_message_bytes", max_message_bytes as f64),
        ("server.max_calls", max_calls as f64),
        ("server.stream_buffer", stream_buffer as f64),
        ("server.busy_wait_ms", busy_wait.as_millis() as f64),
        ("server.max_read_steps", max_read_steps as f64),
        ("server.deliveries_per_record", deliveries_per_record as f64),
        ("server.tables_kept", tables_kept as f64),
        (
            "server.watchdog_pause_ms",
            watchdog_pause.as_millis() as f64,
        ),
        ("server.compact_pause_s", compact_pause.as_secs() as f64),
        ("server.compact_min_dead", compact_min_dead),
        ("ingest.queue_max_bytes", queue_max_bytes as f64),
        ("ingest.max_block_steps", max_block_steps as f64),
        ("ingest.max_block_bytes", max_block_bytes as f64),
        ("ingest.max_block_delay_ms", max_block_delay_ms as f64),
        ("ingest.commit_interval_ms", commit_interval_ms as f64),
        ("ingest.max_group_bytes", max_group_bytes as f64),
        ("index.step_stride", step_stride as f64),
        ("watchdog.window_vectors", window_vectors as f64),
        ("watchdog.min_samples", min_samples_per_dim as f64),
        ("watchdog.patches_per_step", patches_per_step as f64),
        ("watchdog.max_stretch", max_stretch as f64),
        ("watchdog.repeat_tolerance", repeat_tolerance),
        ("watchdog.still", still),
        ("watchdog.non_finite_quarantine", non_finite_quarantine),
        ("watchdog.rank_suspect", rank_suspect),
        ("watchdog.rank_quarantine", rank_quarantine),
        ("watchdog.spread_suspect", spread_suspect),
        ("watchdog.norm_suspect", norm_suspect),
        ("watchdog.norm_quarantine", norm_quarantine),
        ("watchdog.norm_floor", norm_floor),
        ("watchdog.constant", constant),
        ("watchdog.baseline_windows", baseline_windows as f64),
        ("watchdog.reference_rank", reference_rank),
        ("watchdog.idle_ms", idle_ms as f64),
        ("watchdog.short_vectors", short_vectors as f64),
        ("replay.omega", replay.omega),
        ("replay.floor", replay.floor),
        ("replay.clip_quantile", replay.clip_quantile),
        ("replay.source_boost", replay.source_boost),
        ("replay.recent_windows", replay.recent_windows as f64),
        ("replay.beta", replay.beta),
    ])
}

/// Os que não são um número fixo, ou que esperam uma fase parada.
const OTHERS: [&str; 7] = [
    "index.threads",
    "server.listen",
    "server.read_threads",
    "replay.window_len",
    "replay.context_len",
    "replay.policy",
    "replay.max_weight",
];

#[test]
fn jepa_0000_r5_as_specs_e_o_codigo_dizem_os_mesmos_valores() {
    let specs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/specs");
    let mut written: BTreeMap<String, (String, String)> = BTreeMap::new();
    for f in std::fs::read_dir(specs).unwrap() {
        let f = f.unwrap();
        let name = f.file_name().to_string_lossy().into_owned();
        if !name.ends_with(".md") {
            continue;
        }
        for line in std::fs::read_to_string(f.path()).unwrap().lines() {
            let cells: Vec<&str> = line.split('|').map(str::trim).collect();
            let [_, names, value, ..] = cells[..] else {
                continue;
            };
            // `grupo.nome`, um ou mais, em uma linha de tabela.
            for p in names.split(", ").filter_map(|n| n.strip_prefix('`')) {
                let Some(p) = p.strip_suffix('`') else {
                    continue;
                };
                let group = p.split('.').next().unwrap();
                let groups = [
                    "ingest", "storage", "watchdog", "replay", "log", "catalog", "server", "index",
                ];
                if p.contains('.') && groups.contains(&group) {
                    let old = written.insert(p.into(), (value.into(), name.clone()));
                    assert!(old.is_none(), "{p} está em duas linhas: {old:?} e {name}");
                }
            }
        }
    }
    let mut wrong = Vec::new();
    let code = defaults();
    for (p, have) in &code {
        match written.get(*p) {
            None => wrong.push(format!("{p} = {have} não está em nenhuma spec")),
            Some((text, spec)) => {
                let said = number(text);
                // O código guarda alguns em f32.
                if said.is_none_or(|s| (s - have).abs() > 1e-6 * have.abs()) {
                    wrong.push(format!("{p}: o código usa {have}, e {spec} diz {text:?}"));
                }
            }
        }
    }
    for (p, (_, spec)) in &written {
        if !code.contains_key(p.as_str()) && !OTHERS.contains(&p.as_str()) {
            wrong.push(format!("{p} está em {spec}, e o código não tem"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
