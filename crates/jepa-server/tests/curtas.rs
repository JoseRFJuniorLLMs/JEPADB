//! Vídeos curtos, um por fonte, com o vigia rodando de verdade: do envio ao treino.

mod comum;

use comum::*;
use jepa_ingest::WatchdogConfig;
use jepa_server::db::{Database, DbOptions};
use jepa_types::{Dtype, Env, Role, StepInput};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

/// Passos de cada vídeo. Sozinho precisaria de 8: 4 vetores para cada uma das 8
/// dimensões, e 4 vetores por passo.
const SHORT: usize = 5;

fn video(db: &Database, e: u32, k: usize, steps: &[StepInput]) {
    let t = db
        .open_trajectory(&order(json!({"source": format!("vídeo-{k}"), "key": "a"})))
        .unwrap();
    let who = ["trajectory", "writer_token"].map(|f| t[f].as_u64().unwrap());
    let steps: Vec<_> = (0..).zip(steps.iter().cloned()).collect();
    append(db, e, (who[0], who[1]), &steps).unwrap();
}

/// Espera o `status` do vigia dizer o que se quer.
fn wait(db: &Database, done: impl Fn(&Value) -> bool) -> Value {
    let since = Instant::now();
    loop {
        let s = db.status()["watchdog"].clone();
        if done(&s) {
            return s;
        }
        assert!(since.elapsed() < Duration::from_secs(60), "{s}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn jepa_0006_r11_video_curto_chega_ao_treino_e_o_status_diz_quem_espera() {
    let dir = tempfile::tempdir().unwrap();
    let options = DbOptions {
        watchdog: WatchdogConfig {
            idle_ms: 30,
            ..WatchdogConfig::default()
        },
        watchdog_pause: Duration::from_millis(5),
        ..DbOptions::default()
    };
    let env = Env::os();
    let db = Database::open(env, dir.path(), Default::default(), options)
        .unwrap()
        .0;
    let w = world(60);
    let steps = |k: usize| -> Vec<StepInput> {
        let t = w.trajectory(k);
        t.steps.iter().map(|s| s.to_input(Dtype::F16)).collect()
    };
    let e = db.register_epoch(epoch_order("a", "f16")).unwrap()["epoch"]
        .as_u64()
        .unwrap() as u32;
    let scenes = (0..60).flat_map(|k| steps(k).into_iter().step_by(8));
    let info = db
        .check_epoch(e, &[(Role::Shared, scenes.collect())])
        .unwrap();
    assert_eq!(info["check"]["passed"], true, "{info}");

    // Um só: não há com que comparar. O `status` e o erro do treino dizem o que falta.
    video(&db, e, 0, &steps(0)[..SHORT]);
    let s = wait(&db, |s| s["waiting"][0]["reason"] == "short");
    let w0 = &s["waiting"][0];
    assert_eq!(
        (&s["waiting_sources"], &s["pending_steps"]),
        (&json!(1), &json!(SHORT))
    );
    assert_eq!(
        (&w0["source"], &w0["steps"]),
        (&json!("vídeo-0"), &json!(SHORT))
    );
    assert_eq!((&w0["epoch"], &w0["role"]), (&json!(e), &json!("shared")));
    let vectors = w0["vectors"].as_u64().unwrap();
    assert_eq!(w0["missing_steps"], (32 - vectors).div_ceil(4));
    assert!(w0["why"]
        .as_str()
        .unwrap()
        .contains("qualquer outra da mesma época"));
    let order = replay_order(e, json!({"batches": 3}));
    let text = db.replay(&order).unwrap_err().to_string();
    assert!(text.contains("5 passos ainda esperam o vigia"), "{text}");
    assert!(text.contains("faltam pelo menos"), "{text}");

    // Com os outros, todos chegam.
    for k in 1..40 {
        video(&db, e, k, &steps(k)[..SHORT]);
    }
    let all = 40 * SHORT as u64;
    wait(&db, |_| db.status()["steps_by_health"]["unknown"].is_null());
    let s = db.status();
    let of = |h: &str| s["steps_by_health"][h].as_u64().unwrap_or(0);
    assert!(of("healthy") + of("suspect") >= all * 9 / 10, "{s}");
    wait(&db, |s| {
        s["waiting"] == json!([]) && s["pending_steps"] == 0
    });
    let mut r = db.replay(&order).unwrap();
    assert_eq!(db.next_batch(&mut r).unwrap().unwrap().len(), 6);
}
