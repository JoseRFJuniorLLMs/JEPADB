//! As ordens, sem rede: o que se promete a quem grava, lê e treina.

mod comum;

use comum::*;
use jepa_server::db::Database;
use jepa_server::windows::{Content, WindowRow};
use jepa_testkit::{crash_everywhere, CrashPlan, Machine};
use jepa_types::{Dtype, Result};
use serde_json::json;
use std::path::Path;

const DIR: &str = "/banco";

fn machine(seed: u64) -> (Machine, Database) {
    let m = Machine::new(seed);
    let db = open(m.env(), Path::new(DIR)).unwrap();
    (m, db)
}

fn batches(db: &Database, o: &jepa_server::api::Replay) -> Result<Vec<Vec<WindowRow>>> {
    let mut r = db.replay(o)?;
    let mut out = Vec::new();
    while let Some(b) = db.next_batch(&mut r)? {
        out.push(b);
    }
    Ok(out)
}

/// Quatro trajetórias gravadas e aprovadas para o replay.
fn filled(db: &Database) -> (u32, Vec<u64>) {
    let w = world(4);
    let e = epoch(db, "a", "f16").unwrap();
    let ids = (0..4).map(|k| {
        let t = trajectory(db, k).unwrap();
        append(db, e, t, &inputs(&w, k, Dtype::F16)).unwrap();
        healthy(db, e, t.0, STEPS).unwrap();
        t.0
    });
    (e, ids.collect())
}

/// Em toda queda possível durante a gravação: o que foi respondido volta, e mandar
/// tudo de novo é aceito sem duplicar nem trocar nada.
#[test]
fn jepa_0009_r2_jepa_0009_r3_queda_na_gravacao_e_reenvio() {
    let w = world(2);
    let steps: Vec<_> = (0..2).map(|k| inputs(&w, k, Dtype::Bf16)).collect();
    // O que o cliente sabe estar gravado.
    type Known = [u32; 2];
    let write = |m: &Machine, known: &mut Known| -> Result<()> {
        let db = open(m.env(), Path::new(DIR))?;
        let e = epoch(&db, "a", "bf16")?;
        for (k, all) in steps.iter().enumerate() {
            let t = trajectory(&db, k)?;
            // Pedaços que não batem com o tamanho do bloco.
            for part in all[..24].chunks(10) {
                known[k] = append(&db, e, t, part)?.next_step;
            }
        }
        Ok(())
    };
    let plan = CrashPlan {
        stride: 3,
        ..CrashPlan::default()
    };
    let done = crash_everywhere(
        &plan,
        |m| {
            let mut known = [0; 2];
            let _ = write(m, &mut known);
            known
        },
        |m, known: &Known| {
            let fail = |e: jepa_types::Error| e.to_string();
            let db = open(m.env(), Path::new(DIR)).map_err(fail)?;
            let e = epoch(&db, "a", "bf16").map_err(fail)?;
            for (k, all) in steps.iter().enumerate() {
                let t = trajectory(&db, k).map_err(fail)?;
                let stored = db
                    .read(&read_order(e, t.0, json!({})))
                    .map_or(0, |r| r.steps.end);
                if stored < known[k] {
                    return Err(format!("confirmado até {}, voltou até {stored}", known[k]));
                }
                let ack = append(&db, e, t, &all[..24]).map_err(fail)?;
                if ack.next_step != 24 {
                    return Err(format!("reenvio parou em {}", ack.next_step));
                }
                let r = db.read(&read_order(e, t.0, json!({}))).map_err(fail)?;
                let got = db.read_part(&r, r.steps.clone()).map_err(fail)?;
                for (d, (i, s)) in got.iter().zip(&all[..24]) {
                    if d.step_index != *i || d.patches != s.patches && !s.patches.is_empty() {
                        return Err(format!("o passo {i} voltou diferente"));
                    }
                }
            }
            let v = db.verify().map_err(fail)?;
            if !v.is_ok() {
                return Err(format!("{:?}", v.problems));
            }
            Ok(())
        },
    )
    .unwrap();
    assert!(done.crashes > 100, "{done:?}");
}

#[test]
fn jepa_0009_r3_passo_igual_e_aceito_e_diferente_e_recusado() {
    let (_m, db) = machine(1);
    let w = world(2);
    let e = epoch(&db, "a", "f16").unwrap();
    for k in 0..2 {
        let t = trajectory(&db, k).unwrap();
        let steps = inputs(&w, k, Dtype::F16);
        let code = |r: Result<_>| r.map(drop).unwrap_err().code();
        append(&db, e, t, &steps[..20]).unwrap();
        // Pela metade do que já está, e mais um tanto.
        let ack = append(&db, e, t, &steps[9..30]).unwrap();
        assert_eq!(ack.next_step, 30);
        let blocks = db.status()["blocks"].clone();
        assert_eq!(append(&db, e, t, &steps[..30]).unwrap(), ack);
        assert_eq!(db.status()["blocks"], blocks);

        for change in 0..4 {
            let mut other = steps[..30].to_vec();
            match change {
                0 => other[17].1.patches[3] ^= 1,
                1 => other[17].1.ts_capture_us += 1,
                2 => other[17].1.action_in.as_mut().unwrap()[0] += 0.5,
                _ => other[17].1.absent = vec![false, true, false, false],
            }
            assert_eq!(
                code(append(&db, e, t, &other)),
                "JEPA_E_CONFLICT",
                "{change}"
            );
        }
        // Com falha no meio, ou pulando um passo, nada entra.
        assert_eq!(code(append(&db, e, t, &steps[32..])), "JEPA_E_INVALID");
        let hole = [steps[30].clone(), steps[32].clone()];
        assert_eq!(code(append(&db, e, t, &hole)), "JEPA_E_INVALID");

        // Outro escritor assume, e o antigo é recusado, também no reenvio.
        let new = trajectory(&db, k).unwrap();
        assert_eq!(new.0, t.0);
        assert_eq!(code(append(&db, e, t, &steps[..30])), "JEPA_E_FENCED");
        assert_eq!(append(&db, e, new, &steps[..40]).unwrap().next_step, 40);
    }
}

/// Um NaN marcado como ausente, e o resumo que o banco calcula, não podem fazer um
/// reenvio igual parecer diferente.
#[test]
fn reenvio_com_nan_marcado_como_ausente() {
    let (_m, db) = machine(2);
    let e = epoch(&db, "a", "f32").unwrap();
    let t = trajectory(&db, 0).unwrap();
    let mut steps = inputs(&world(1), 0, Dtype::F32);
    steps[3].1.patches[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let send = |mark: bool| {
        let o = append_order(&db, e, t, json!({"mark_non_finite_absent": mark}));
        append_with(&db, &o, &steps[..5])
    };
    assert_eq!(send(false).unwrap_err().code(), "JEPA_E_NON_FINITE");
    let ack = send(true).unwrap();
    assert_eq!(send(true).unwrap(), ack);
}

#[test]
fn jepa_0009_r5_leitura_diz_de_onde_veio() {
    let (_m, db) = machine(3);
    let (e, ids) = filled(&db);
    let r = db
        .read(&read_order(e, ids[1], json!({"from": 5, "to": 20})))
        .unwrap();
    let m: std::collections::HashMap<_, _> = r.metadata().into_iter().collect();
    assert_eq!(m["jepadb.epoch"], e.to_string());
    assert_eq!(m["jepadb.role"], "shared");
    assert_eq!(m["jepadb.lsn"], db.engine().snapshot().lsn().0.to_string());
    assert_eq!(m["jepadb.action_dim"], jepa_testkit::ACTION_DIM.to_string());
    assert_eq!(m["jepadb.grid"], "2x2");
    let steps = db.read_part(&r, 5..20).unwrap();
    assert_eq!(steps.len(), 15);
    assert!(steps.iter().all(|s| s.err_rel_max == 0.0));

    let code = |more| {
        db.read(&read_order(e, ids[1], more))
            .map(drop)
            .unwrap_err()
            .code()
    };
    assert_eq!(code(json!({"to": STEPS + 1})), "JEPA_E_NOT_FOUND");
    assert_eq!(code(json!({"trajectory": 99})), "JEPA_E_NOT_FOUND");
    assert_eq!(code(json!({"epoch": 99})), "JEPA_E_NOT_FOUND");
    assert_eq!(code(json!({"role": "target"})), "JEPA_E_NOT_FOUND");
}

/// A mesma semente, no mesmo retrato, dá os mesmos lotes: repetindo, retomando do
/// meio, repartindo entre processos, e depois de gravar mais e reiniciar.
#[test]
fn jepa_0009_r6_a_mesma_semente_repete_os_lotes() {
    let (m, db) = machine(4);
    let (e, _) = filled(&db);
    let lsn = db.engine().snapshot().lsn().0;
    let want = batches(&db, &replay_order(e, json!({"lsn": lsn}))).unwrap();
    assert_eq!(want.len(), 5);
    for (i, b) in want.iter().enumerate() {
        assert_eq!(b.len(), 6);
        for r in b {
            assert_eq!(r.batch, i as u64);
            assert!(r.probability > 0.0 && r.weight == 1.0);
            let Content::Steps(s) = &r.content else {
                panic!("veio mídia")
            };
            assert_eq!(s.len(), 4);
            assert_eq!(s[0].step_index, r.first_step);
            // O buraco de captura não entra em janela.
            assert!(s.iter().all(|s| !s.is_gap()));
        }
    }
    // O retrato de agora já é outro, porque a entrega ficou anotada no log.
    assert!(db.engine().snapshot().lsn().0 > lsn);

    // Mais dados, e outro processo.
    let t = trajectory(&db, 7).unwrap();
    append(&db, e, t, &inputs(&world(8), 7, Dtype::F16)).unwrap();
    healthy(&db, e, t.0, STEPS).unwrap();
    db.close().unwrap();
    let db = open(m.env(), Path::new(DIR)).unwrap();
    let at = |more| {
        let mut o = json!({"lsn": lsn});
        for (k, v) in serde_json::Value::as_object(&more).unwrap() {
            o[k] = v.clone();
        }
        batches(&db, &replay_order(e, o)).unwrap()
    };
    assert_eq!(at(json!({})), want);
    assert_eq!(at(json!({"first_batch": 3, "batches": 2})), want[3..]);
    let odd = at(json!({"first_batch": 1, "stride": 2, "batches": 2}));
    assert_eq!(odd, [want[1].clone(), want[3].clone()]);
    assert_ne!(at(json!({"seed": 10})), want);
    let future = replay_order(e, json!({"lsn": lsn + 1000}));
    assert_eq!(batches(&db, &future).unwrap_err().code(), "JEPA_E_STALE");

    // Toda entrega ficou no log, com a rodada que o cliente disse.
    let run = "ab".repeat(16);
    at(json!({"run": run, "batches": 4}));
    let s = db.engine().snapshot();
    let of_run = s
        .deliveries(jepa_types::Lsn(0))
        .filter(|d| d.run == [0xab; 16]);
    assert_eq!(of_run.map(|d| d.batches).sum::<u32>(), 4);
}

#[test]
fn jepa_0009_r7_modo_de_so_midia_nao_entrega_latente() {
    let (_m, db) = machine(5);
    let (e, _) = filled(&db);
    let all = batches(&db, &replay_order(e, json!({"media_only": true}))).unwrap();
    for r in all.iter().flatten() {
        let Content::Media { uri, .. } = &r.content else {
            panic!("veio latente")
        };
        assert_eq!(*uri, format!("t{}.mp4", r.trajectory - 1));
    }
}

/// Sem nada avaliado, o erro diz que é o vigia que falta, e não que o banco está
/// vazio.
#[test]
fn replay_antes_do_vigia_explica_o_que_falta() {
    let (_m, db) = machine(6);
    let e = epoch(&db, "a", "f16").unwrap();
    let t = trajectory(&db, 0).unwrap();
    append(&db, e, t, &inputs(&world(1), 0, Dtype::F16)).unwrap();
    let why = db
        .replay(&replay_order(e, json!({})))
        .unwrap_err()
        .to_string();
    assert!(why.contains("40 passos ainda esperam o vigia"), "{why}");
}

/// Uma época só recebe dado depois de conferida, e pesos diferentes com o mesmo
/// nome são épocas diferentes.
#[test]
fn jepa_0009_r13_a_epoca_e_o_hash_dos_pesos() {
    let (_m, db) = machine(7);
    let a = db.register_epoch(epoch_order("a", "f16")).unwrap();
    assert_eq!(a["state"], "registered");
    let t = trajectory(&db, 0).unwrap();
    let steps = inputs(&world(1), 0, Dtype::F16);
    let id = a["epoch"].as_u64().unwrap() as u32;
    let e = append(&db, id, t, &steps).unwrap_err();
    assert!(e.to_string().contains("conjunto de referência"), "{e}");
    assert_eq!(epoch(&db, "a", "f16").unwrap(), id);
    assert_ne!(epoch(&db, "b", "f16").unwrap(), id);
}

/// Vetor do modelo errado tem a mesma forma. Só o *hash* dos pesos o denuncia.
#[test]
fn pesos_de_outro_modelo_sao_recusados() {
    let (_m, db) = machine(9);
    let e = epoch(&db, "a", "f16").unwrap();
    let t = trajectory(&db, 0).unwrap();
    let steps = inputs(&world(1), 0, Dtype::F16);
    let o = append_order(&db, e, t, json!({"weights_sha256": "b".repeat(64)}));
    let why = append_with(&db, &o, &steps).unwrap_err();
    assert_eq!(why.code(), "JEPA_E_SPACE_MISMATCH");
    append(&db, e, t, &steps).unwrap();
}

/// As medidas do treinador entram por passo e passam a guiar o sorteio.
#[test]
fn anotacoes_viram_prioridade() {
    let (_m, db) = machine(8);
    let (e, ids) = filled(&db);
    let bundle = db
        .register_bundle(&order(
            json!({"epoch": e, "predictor_sha256": "c".repeat(64)}),
        ))
        .unwrap()["bundle"]
        .clone();
    // Toda a surpresa em uma trajetória só.
    let rows = ids.iter().flat_map(|t| {
        let s = if *t == ids[2] { 1.0 } else { 0.001 };
        (0..STEPS).map(move |i| {
            let signal = jepa_catalog::Signal {
                surprise: s,
                uncertainty: 1.0,
                ..jepa_catalog::Signal::NONE
            };
            (*t, i, signal)
        })
    });
    let o = order(json!({"epoch": e, "bundle": bundle}));
    assert_eq!(db.annotate(&o, rows).unwrap()["steps"], 4 * STEPS);
    let share = |policy: &str| {
        let o = json!({
            "policy": policy, "signals": {"bundle": bundle}, "batches": 40, "patches": false,
        });
        let all = batches(&db, &replay_order(e, o)).unwrap().concat();
        all.iter().filter(|r| r.trajectory == ids[2]).count() as f64 / all.len() as f64
    };
    let (uniform, surprise) = (share("uniform"), share("surprise_only"));
    assert!((uniform - 0.25).abs() < 0.12, "{uniform}");
    assert!(surprise > 0.8, "{surprise}");
}
