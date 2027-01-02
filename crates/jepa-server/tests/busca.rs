//! A busca do servidor, sem rede, contra a conta direta sobre o que se lê do banco.

mod comum;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, UInt32Type, UInt64Type};
use arrow_array::{Array, RecordBatch};
use comum::*;
use jepa_catalog::{Event, TrackKey};
use jepa_server::db::Database;
use jepa_server::search::{FoundRow, Search};
use jepa_testkit::{Machine, ACTION_DIM};
use jepa_types::{Dtype, Env, EpochId, Result, Role, StepData, TrajectoryId};
use serde_json::{json, Value};
use std::path::Path;

const DIR: &str = "/banco";
/// O passo sem nenhum *patch* que `inputs` põe em toda trajetória.
const GAP: u32 = 11;

fn order_of(epoch: u32, vector: &[f32], more: Value) -> Search {
    let mut v = json!({
        "epoch": epoch, "weights_sha256": "a".repeat(64), "vector": vector, "horizon": 5,
    });
    for (k, x) in more.as_object().unwrap() {
        v[k] = x.clone();
    }
    order(v)
}

fn run(db: &Database, o: &Search) -> Result<(Vec<FoundRow>, RecordBatch)> {
    let mut f = db.search(o)?;
    let mut rows = Vec::new();
    while let Some(r) = db.next_found(&mut f, 3)? {
        rows.extend(r);
    }
    let batch = f.schema.batch(&rows)?;
    // O caminho da rede, que escreve direto na mensagem, dá o mesmo.
    for per_message in [1, 4] {
        let mut f2 = db.search(o)?;
        let mut got = Vec::new();
        while let Some(parts) = db.next_found_messages(&mut f2, per_message)? {
            got.extend(parts);
        }
        let want = rows.chunks(per_message).map(|r| f2.schema.batch(r));
        assert!(got == want.collect::<Result<Vec<_>>>()?, "{per_message}");
    }
    assert_eq!(f.result.hits.len(), rows.len());
    assert_eq!(batch.schema_ref(), f.schema.schema());
    // É por esta conta que o servidor corta as mensagens.
    let bytes: usize = batch
        .columns()
        .iter()
        .map(|c| c.to_data().get_slice_memory_size().unwrap())
        .sum();
    let most = f.schema.row_bytes() * rows.len();
    assert!(rows.is_empty() || bytes <= most, "{bytes} > {most}");
    Ok((rows, batch))
}

fn places(rows: &[FoundRow]) -> Vec<(u64, u32)> {
    rows.iter()
        .map(|r| (r.hit.at.trajectory.0, r.hit.at.step))
        .collect()
}

/// Cinco trajetórias em `f32`. A 3 fica sem avaliação do passo 20 em diante, e a 4
/// inteira.
fn filled(db: &Database) -> (u32, Vec<u64>) {
    let w = world(5);
    let e = epoch(db, "a", "f32").unwrap();
    let ids = (0..5).map(|k| {
        let t = trajectory(db, k).unwrap();
        append(db, e, t, &inputs(&w, k, Dtype::F32)).unwrap();
        if k < 4 {
            healthy(db, e, t.0, if k == 3 { 20 } else { STEPS }).unwrap();
        }
        t.0
    });
    (e, ids.collect())
}

fn all_steps(db: &Database, epoch: u32, t: u64) -> Vec<StepData> {
    let r = db.read(&read_order(epoch, t, json!({}))).unwrap();
    db.read_part(&r, r.steps.clone()).unwrap()
}

fn floats(s: &StepData) -> Vec<f32> {
    s.summary
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum()
    };
    1.0 - dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

#[test]
fn jepa_0009_r14_acha_os_mesmos_da_conta_direta_e_traz_o_que_veio_depois() {
    let m = Machine::new(1);
    let db = open(m.env(), Path::new(DIR)).unwrap();
    let (e, ids) = filled(&db);
    let steps: Vec<Vec<StepData>> = ids.iter().map(|t| all_steps(&db, e, *t)).collect();
    let end = [STEPS, STEPS, STEPS, 20, 0];

    for (k, at) in [(0usize, 8usize), (2, 30), (4, 21)] {
        let q = floats(&steps[k][at]);
        // O índice guarda os passos pares, e cada trajetória tem um buraco.
        let mut want: Vec<(f64, u64, u32)> = Vec::new();
        for (i, all) in steps.iter().enumerate() {
            for s in all.iter().filter(|s| s.step_index < end[i]) {
                if s.step_index % 2 == 0 && s.step_index != GAP {
                    want.push((cosine(&q, &floats(s)), ids[i], s.step_index));
                }
            }
        }
        want.sort_by(|a, b| a.partial_cmp(b).unwrap());
        want.truncate(12);
        let o = order_of(e, &q, json!({"k": 12, "min_gap": 0, "patches": true}));
        let (rows, _) = run(&db, &o).unwrap();
        assert_eq!(rows.len(), 12);
        for (r, w) in rows.iter().zip(&want) {
            assert_eq!((r.hit.at.trajectory.0, r.hit.at.step), (w.1, w.2));
            assert!((r.hit.distance - w.0).abs() < 1e-12);
            let i = ids.iter().position(|t| *t == w.1).unwrap();
            let (from, stop) = (w.2, w.2 + 6);
            let (to, why) = if (from..stop).contains(&GAP) {
                (GAP, "gap")
            } else if stop > end[i] {
                (end[i], "end")
            } else {
                (stop, "horizon")
            };
            assert_eq!(r.stop, why, "{w:?}");
            assert_eq!(r.steps, steps[i][from as usize..to as usize], "{w:?}");
        }
    }

    // Sem dizer `min_gap`, dois achados da mesma trajetória não se sobrepõem.
    let (rows, _) = run(&db, &order_of(e, &floats(&steps[0][8]), json!({}))).unwrap();
    let mut at = places(&rows);
    assert_eq!(at[0], (ids[0], 8));
    at.sort_unstable();
    for p in at.windows(2) {
        assert!(p[0].0 != p[1].0 || p[1].1 - p[0].1 >= 5, "{p:?}");
    }
    assert!(rows
        .iter()
        .all(|r| r.steps.iter().all(|s| s.patches.is_empty())));

    // Depois de fechar e abrir, a resposta é a mesma.
    let q = floats(&steps[1][14]);
    let o = order_of(e, &q, json!({"k": 9}));
    let before = run(&db, &o).unwrap();
    db.close().unwrap();
    let db = open(m.env(), Path::new(DIR)).unwrap();
    assert_eq!(db.status()["search"]["state"], "empty");
    assert!(run(&db, &o).unwrap() == before);
    let st = db.status();
    assert_eq!(st["search"]["state"], "ready");
    assert_eq!(st["search"]["vectors"], 5 * STEPS / 2);
    assert_eq!(st["search"]["unread_steps"], 0);
}

#[test]
fn jepa_0009_r14_a_busca_ve_na_hora_o_que_acabou_de_ser_aprovado() {
    let m = Machine::new(2);
    let db = open(m.env(), Path::new(DIR)).unwrap();
    let w = world(2);
    let e = epoch(&db, "a", "f32").unwrap();
    let t = trajectory(&db, 0).unwrap();
    let steps = inputs(&w, 0, Dtype::F32);
    append(&db, e, t, &steps[..10]).unwrap();
    let q = floats(&all_steps(&db, e, t.0)[4]);
    let o = order_of(e, &q, json!({"min_gap": 0, "k": 50}));
    assert_eq!(run(&db, &o).unwrap().0, []);
    healthy(&db, e, t.0, 10).unwrap();
    assert_eq!(run(&db, &o).unwrap().0.len(), 5);
    append(&db, e, t, &steps[10..20]).unwrap();
    assert_eq!(run(&db, &o).unwrap().0.len(), 5, "ninguém avaliou os novos");
    let rest = json!({
        "epoch": e, "trajectory": t.0, "from": 10, "to": 20,
        "health": "healthy", "person": "teste", "why": "dado de teste",
    });
    db.set_health(&order(rest)).unwrap();
    assert_eq!(run(&db, &o).unwrap().0.len(), 10);
}

#[test]
fn jepa_0009_r14_filtros_e_o_que_se_recusa() {
    let m = Machine::new(3);
    let db = open(m.env(), Path::new(DIR)).unwrap();
    let (e, ids) = filled(&db);
    let q = floats(&all_steps(&db, e, ids[0])[8]);
    let from = |more: Value| -> Vec<u64> {
        let mut more = more;
        more["k"] = json!(200);
        more["min_gap"] = json!(0);
        let (rows, _) = run(&db, &order_of(e, &q, more)).unwrap();
        let mut t: Vec<u64> = places(&rows).iter().map(|p| p.0).collect();
        t.sort_unstable();
        t.dedup();
        t
    };
    assert_eq!(from(json!({})), ids[..4]);
    // As fontes se alternam: 0, 2 e 4 são da primeira.
    assert_eq!(from(json!({"sources": ["camera-0"]})), [ids[0], ids[2]]);
    assert_eq!(
        from(json!({"except_trajectories": [ids[0], ids[3]]})),
        ids[1..3]
    );
    assert_eq!(from(json!({"diagnostic": true})), ids[..]);
    let only =
        json!({"diagnostic": true, "sources": ["camera-0"], "except_trajectories": [ids[2]]});
    assert_eq!(from(only), [ids[0], ids[4]]);

    let code =
        |vector: &[f32], more: Value| run(&db, &order_of(e, vector, more)).unwrap_err().code();
    // Vetor do modelo errado tem a mesma forma: quem o pega é o hash.
    let other = json!({"weights_sha256": "b".repeat(64)});
    assert_eq!(code(&q, other), "JEPA_E_SPACE_MISMATCH");
    assert_eq!(code(&q[1..], json!({})), "JEPA_E_SPACE_MISMATCH");
    assert_eq!(code(&[0.0; DIM], json!({})), "JEPA_E_INVALID");
    assert_eq!(code(&q, json!({"k": 0})), "JEPA_E_INVALID");
    assert_eq!(code(&q, json!({"role": "target"})), "JEPA_E_SPACE_MISMATCH");
    assert_eq!(code(&q, json!({"epoch": 9})), "JEPA_E_NOT_FOUND");
    assert_eq!(
        code(&q, json!({"sources": ["ninguém"]})),
        "JEPA_E_NOT_FOUND"
    );
    // O teto é de 65.536 passos, contados pelo pedido e não pelo que se acha.
    run(&db, &order_of(e, &q, json!({"k": 1000, "horizon": 64}))).unwrap();
    for big in [
        json!({"k": 1000, "horizon": 65}),
        json!({"k": u32::MAX}),
        json!({"horizon": u32::MAX}),
    ] {
        assert_eq!(code(&q, big), "JEPA_E_TOO_LARGE");
    }
}

#[test]
fn jepa_0009_r14_colunas_enchimento_e_medidas() {
    let m = Machine::new(4);
    let db = open(m.env(), Path::new(DIR)).unwrap();
    let (e, ids) = filled(&db);
    let critic = json!({"epoch": e, "critic_sha256": "c".repeat(64)});
    let bundle = db.register_bundle(&order(critic)).unwrap()["bundle"].clone();
    let key = json!({"bundle": bundle, "horizon": 0});
    let mut a = key.clone();
    a["epoch"] = json!(e);
    let cost = |c: f32| jepa_catalog::Signal {
        cost: c,
        ..jepa_catalog::Signal::NONE
    };
    db.annotate(
        &order(a),
        [(ids[0], 9, cost(-2.5)), (ids[0], 10, cost(4.0))],
    )
    .unwrap();

    let q = floats(&all_steps(&db, e, ids[0])[8]);
    let o = order_of(e, &q, json!({"k": 2, "signals": key, "patches": true}));
    let (rows, b) = run(&db, &o).unwrap();
    // O passo 8, o 9 e o 10; o 11 é buraco.
    assert_eq!((rows[0].steps.len(), rows[0].stop), (3, "gap"));
    assert_eq!(
        b["trajectory"].as_primitive::<UInt64Type>().value(0),
        ids[0]
    );
    assert_eq!(b["first_step"].as_primitive::<UInt32Type>().value(0), 8);
    assert_eq!(b["steps"].as_primitive::<UInt32Type>().value(0), 3);
    assert_eq!(b["stop"].as_string::<i32>().value(0), "gap");
    assert!(b["distance"].as_primitive::<Float64Type>().value(0) < 1e-9);
    let absent = b["absent"].as_fixed_size_list();
    let absent: Vec<bool> = absent.values().as_boolean().values().iter().collect();
    assert_eq!(absent[..12], [false; 12]);
    assert_eq!(
        absent[12..24],
        [true; 12],
        "enchimento não pode parecer dado"
    );
    let list = |c: &str| -> Vec<f32> {
        let l = b[c].as_fixed_size_list();
        l.values().as_primitive::<Float32Type>().values().to_vec()
    };
    let costs = list("cost");
    assert_eq!(costs.len(), 12);
    assert_eq!(costs[1..3], [-2.5, 4.0]);
    assert!(costs[0].is_nan() && costs[3..].iter().all(|c| c.is_nan()));
    assert!(list("surprise").iter().all(|c| c.is_nan()));
    // A ação do passo 9 é a que saiu do 8.
    let action = list("action_in");
    let want = rows[0].steps[1].action_in.as_ref().unwrap();
    assert_eq!(&action[ACTION_DIM..2 * ACTION_DIM], &want[..]);
}

/// Estraga no disco o bloco que tem este passo.
fn damage(db: &Database, dir: &Path, epoch: u32, t: u64, step: u32) {
    use std::os::unix::fs::FileExt;
    let s = db.engine().snapshot();
    let key = jepa_catalog::TrackKey {
        epoch: jepa_types::EpochId(epoch),
        role: jepa_types::Role::Shared,
        trajectory: jepa_types::TrajectoryId(t),
    };
    let b = s.block_at(key, step).unwrap().block.addr;
    let name: String = b.shard.0.iter().map(|x| format!("{x:02x}")).collect();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for f in std::fs::read_dir(d).unwrap().map(|f| f.unwrap().path()) {
            if f.is_dir() {
                stack.push(f);
            } else if f.to_string_lossy().contains(&name) {
                let f = std::fs::OpenOptions::new().write(true).open(f).unwrap();
                f.write_all_at(&[0xA5; 200], b.offset + 40).unwrap();
                return;
            }
        }
    }
    panic!("não achei o shard {name}");
}

#[test]
fn jepa_0012_r10_bloco_estragado_nao_para_a_busca_nem_some_calado() {
    for before_first_search in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(Env::os(), dir.path()).unwrap();
        let (e, ids) = filled(&db);
        let q = floats(&all_steps(&db, e, ids[0])[8]);
        let o = order_of(e, &q, json!({"k": 60, "min_gap": 0, "horizon": 0}));
        if before_first_search {
            // O índice nunca viu o bloco: faltam achados, e a resposta diz.
            damage(&db, dir.path(), e, ids[0], 8);
            let f = db.search(&o).unwrap();
            assert!(!f.result.complete);
            assert_eq!(f.schema.schema().metadata()["jepadb.complete"], "false");
            let (rows, _) = run(&db, &o).unwrap();
            assert!(!places(&rows).contains(&(ids[0], 8)));
            assert!(places(&rows).contains(&(ids[0], 30)) && rows.len() > 40);
            let st = db.status();
            assert!(st["search"]["unread_steps"].as_u64().unwrap() > 0, "{st}");
            let why = st["search"]["first_error"].as_str().unwrap();
            assert!(why.starts_with("JEPA_E_CORRUPT"), "{why}");
        } else {
            // O índice conhece o passo, e o trecho não se lê mais.
            let whole = run(&db, &o).unwrap().0;
            damage(&db, dir.path(), e, ids[0], 8);
            let (rows, b) = run(&db, &o).unwrap();
            assert_eq!(places(&rows), places(&whole));
            assert_eq!((rows[0].stop, rows[0].steps.len()), ("unreadable", 0));
            assert_eq!(b["steps"].as_primitive::<UInt32Type>().value(0), 0);
            let bad = rows.iter().filter(|r| r.stop == "unreadable").count();
            assert!((1..8).contains(&bad), "{bad}");
        }
    }
}

/// Com dois *encoders*, cada papel tem os seus pesos e os seus vetores.
#[test]
fn jepa_0009_r14_cada_papel_tem_os_seus_pesos() {
    let m = Machine::new(3);
    let db = open(m.env(), Path::new(DIR)).unwrap();
    let e = db.register_epoch(order(json!({
        "name": "dois papéis",
        "context_encoder": {"weights_sha256": "a".repeat(64), "license": "MIT"},
        "target_encoder": {"weights_sha256": "b".repeat(64), "license": "MIT"},
        "preprocess_sha256": "0".repeat(64),
        "dim": DIM, "grid": [2, 2], "dtype": "f32",
    })));
    let e = e.unwrap()["epoch"].as_u64().unwrap() as u32;
    db.approve_epoch(&order(
        json!({"epoch": e, "person": "teste", "why": "época de teste"}),
    ))
    .unwrap();
    let t = trajectory(&db, 0).unwrap();
    // O contexto viu um mundo, e o alvo, outro: os vetores não se confundem.
    for (role, weights, seen) in [("context", "a", 0), ("target", "b", 1)] {
        let more = json!({"role": role, "weights_sha256": weights.repeat(64)});
        let steps = inputs(&world(2), seen, Dtype::F32);
        append_with(&db, &append_order(&db, e, t, more), &steps).unwrap();
        db.set_health(&order(json!({
            "epoch": e, "role": role, "trajectory": t.0, "from": 0, "to": STEPS,
            "health": "healthy", "person": "teste", "why": "dado de teste",
        })))
        .unwrap();
    }
    for (role, weights, other) in [("context", "a", "b"), ("target", "b", "a")] {
        let r = db.read(&read_order(e, t.0, json!({"role": role}))).unwrap();
        let steps = db.read_part(&r, r.steps.clone()).unwrap();
        let ask = |w: &str| {
            let more = json!({
            "role": role, "weights_sha256": w.repeat(64), "k": 1, "patches": true,
            });
            order_of(e, &floats(&steps[20]), more)
        };
        let (rows, _) = run(&db, &ask(weights)).unwrap();
        assert_eq!(places(&rows), [(t.0, 20)], "{role}");
        assert_eq!(rows[0].steps, steps[20..26], "{role}");
        let e = run(&db, &ask(other)).unwrap_err();
        assert!(matches!(e, jepa_types::Error::SpaceMismatch(_)), "{e}");
    }

    // Outra época cobre os mesmos passos, o contexto se aposenta, e os vetores dele
    // não ficam na memória.
    let new = epoch(&db, "c", "f32").unwrap();
    append(&db, new, t, &inputs(&world(1), 0, Dtype::F32)).unwrap();
    let track = TrackKey {
        epoch: EpochId(e),
        role: Role::Context,
        trajectory: TrajectoryId(t.0),
    };
    let covered_by = (EpochId(new), Role::Shared);
    db.engine()
        .update(|d| d.push(Event::TrackRetired { track, covered_by }))
        .unwrap();
    let vectors = || db.status()["search"]["vectors"].clone();
    assert_eq!(vectors(), 40);
    db.refresh_index().unwrap();
    // Saem os 20 do contexto, e entram os 20 da época nova.
    assert_eq!(vectors(), 40);
    let bytes = db.status()["search"]["vector_bytes"].as_u64().unwrap();
    assert_eq!(bytes, 40 * 4 * DIM as u64);
}

/// Apagar vale também para o que já tinha começado, e solta a memória do índice.
#[test]
fn jepa_0008_r12_apagar_para_a_leitura_e_a_busca_em_andamento() {
    let m = Machine::new(3);
    let db = open(m.env(), Path::new(DIR)).unwrap();
    let (e, ids) = filled(&db);
    // A 0 está em claro, e a 1, cifrada.
    for (gone, left) in [(ids[0], 80), (ids[1], 60)] {
        let q = floats(&all_steps(&db, e, gone)[8]);
        let o = order_of(e, &q, json!({"k": 200, "min_gap": 0, "horizon": 2}));
        let mut found = db.search(&o).unwrap();
        let reading = db.read(&read_order(e, gone, json!({}))).unwrap();
        let before = db.status()["search"]["vector_bytes"].as_u64().unwrap();
        let erase = json!({"trajectory": gone, "person": "teste"});
        db.erase_trajectory(&order(erase)).unwrap();

        // Sem nenhuma busca no meio, os vetores já saíram.
        let st = db.status();
        let after = st["search"]["vector_bytes"].as_u64().unwrap();
        assert!(after < before, "{before} {after}");
        assert_eq!(st["search"]["vectors"], left, "{st}");

        let r = db.read_part(&reading, reading.steps.clone());
        assert!(matches!(r, Err(jepa_types::Error::Shredded(_))), "{r:?}");
        let mut seen = 0;
        while let Some(rows) = db.next_found(&mut found, 7).unwrap() {
            for r in rows {
                let ours = r.hit.at.trajectory.0 == gone;
                seen += usize::from(ours);
                assert_eq!(r.steps.is_empty(), ours, "{:?}", r.hit);
                assert_eq!(r.stop == "unreadable", ours, "{:?}", r.hit);
            }
        }
        assert!(seen > 10, "{seen}");
        assert!(run(&db, &o)
            .unwrap()
            .0
            .iter()
            .all(|r| r.hit.at.trajectory.0 != gone));
    }
}
