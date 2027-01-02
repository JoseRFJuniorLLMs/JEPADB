//! Um banco pequeno, com trajetórias do mundo sintético, mandado por ordens JSON
//! como um cliente mandaria.
#![allow(dead_code)]

use jepa_index_vector::IndexOptions;
use jepa_ingest::IngestConfig;
use jepa_server::api::{
    parse, Append, Hash, OpenTrajectory, Read, RegisterEpoch, Replay, SetHealth,
};
use jepa_server::db::{Database, DbOptions};
use jepa_testkit::{World, WorldSpec, ACTION_DIM};
use jepa_types::{Dtype, Env, Lsn, Result, StepInput};
use serde_json::{json, Value};
use std::path::Path;

pub const DIM: usize = 8;
pub const STEPS: u32 = 40;

pub fn world(trajectories: usize) -> World {
    let spec = WorldSpec {
        grid: (2, 2),
        latent_dim: DIM,
        trajectories,
        steps: (STEPS as usize, STEPS as usize),
        ..WorldSpec::default()
    };
    World::new(spec, 5)
}

pub fn open(env: Env, dir: &Path) -> Result<Database> {
    let engine = jepa_engine::Options {
        background: false,
        checkpoint_every: 5,
        ..Default::default()
    };
    let options = DbOptions {
        ingest: IngestConfig {
            max_block_steps: 7,
            ..IngestConfig::default()
        },
        read_threads: 2,
        // Os acervos de teste são curtos: um passo em cada 16 quase não deixa nada.
        index: IndexOptions {
            step_stride: 2,
            threads: 2,
        },
        deliveries_per_record: 3,
        background: false,
        ..DbOptions::default()
    };
    Ok(Database::open(env, dir, engine, options)?.0)
}

pub fn order<T: serde::de::DeserializeOwned>(mut v: Value) -> T {
    v["v"] = json!(1);
    parse(v.to_string().as_bytes()).unwrap()
}

pub fn epoch_order(weights: &str, dtype: &str) -> RegisterEpoch {
    order(json!({
        "name": "teste",
        "context_encoder": {"weights_sha256": weights.repeat(64), "license": "MIT"},
        "preprocess_sha256": "0".repeat(64),
        "dim": DIM, "grid": [2, 2], "dtype": dtype,
    }))
}

/// Registra a época e responde por ela.
pub fn epoch(db: &Database, weights: &str, dtype: &str) -> Result<u32> {
    let e = db.register_epoch(epoch_order(weights, dtype))?;
    let id = e["epoch"].as_u64().unwrap() as u32;
    if e["state"] == "registered" {
        db.approve_epoch(&order(
            json!({"epoch": id, "person": "teste", "why": "época de teste"}),
        ))?;
    }
    Ok(id)
}

pub fn trajectory(db: &Database, k: usize) -> Result<(u64, u64)> {
    let o: OpenTrajectory = order(json!({
        "source": format!("camera-{}", k % 2),
        "without_people": k.is_multiple_of(2),
        "key": format!("t{k}"),
        "media": format!("t{k}.mp4"),
    }));
    let t = db.open_trajectory(&o)?;
    Ok((
        t["trajectory"].as_u64().unwrap(),
        t["writer_token"].as_u64().unwrap(),
    ))
}

/// Os passos do mundo, com um buraco de captura no meio.
pub fn inputs(w: &World, k: usize, dtype: Dtype) -> Vec<(u32, StepInput)> {
    let t = w.trajectory(k);
    (0..)
        .zip(&t.steps)
        .map(|(i, s)| {
            let mut s = s.to_input(dtype);
            if i == 11 {
                s.patches.clear();
                s.absent = vec![true; 4];
                s.summary = None;
                s.action_in = None;
            }
            if i == 12 {
                s.action_in = None;
            }
            (i, s)
        })
        .collect()
}

/// Até onde a gravação foi.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Done {
    pub next_step: u32,
    pub lsn: Lsn,
}

/// A ordem de gravar, com os pesos da época.
pub fn append_order(
    db: &Database,
    epoch: u32,
    (trajectory, token): (u64, u64),
    more: Value,
) -> Append {
    let s = db.engine().snapshot();
    let spec = &s.epoch(jepa_types::EpochId(epoch)).unwrap().spec;
    let mut v = json!({
        "trajectory": trajectory, "writer_token": token, "epoch": epoch,
        "weights_sha256": Hash(spec.target_encoder.weights_sha256),
    });
    merge(&mut v, more);
    order(v)
}

/// Grava e espera o disco.
pub fn append_with(db: &Database, o: &Append, steps: &[(u32, StepInput)]) -> Result<Done> {
    let shape = db.shape(o.epoch, ACTION_DIM, 0)?;
    let track = db.open_track(o, &shape, steps[0].0)?;
    let ack = db.wait(&db.submit(&track, steps.to_vec())?)?;
    Ok(Done {
        next_step: ack.steps.end,
        lsn: ack.lsn,
    })
}

pub fn append(
    db: &Database,
    epoch: u32,
    who: (u64, u64),
    steps: &[(u32, StepInput)],
) -> Result<Done> {
    append_with(db, &append_order(db, epoch, who, json!({})), steps)
}

pub fn healthy(db: &Database, epoch: u32, trajectory: u64, to: u32) -> Result<()> {
    let o: SetHealth = order(json!({
        "epoch": epoch, "trajectory": trajectory, "from": 0, "to": to,
        "health": "healthy", "person": "teste", "why": "dado de teste",
    }));
    db.set_health(&o).map(drop)
}

pub fn read_order(epoch: u32, trajectory: u64, more: Value) -> Read {
    let mut v = json!({"epoch": epoch, "trajectory": trajectory, "from": 0});
    merge(&mut v, more);
    order(v)
}

pub fn replay_order(epoch: u32, more: Value) -> Replay {
    let mut v = json!({"epoch": epoch, "window": 4, "context": 2, "batch_size": 6, "seed": 9, "batches": 5});
    merge(&mut v, more);
    order(v)
}

fn merge(v: &mut Value, more: Value) {
    for (k, x) in more.as_object().unwrap() {
        v[k] = x.clone();
    }
}
