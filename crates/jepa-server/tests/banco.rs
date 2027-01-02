//! As ordens, sem rede: o que se promete a quem grava, lê e treina.

mod comum;

use comum::*;
use jepa_catalog::{decode_record, Actor, Event};
use jepa_server::arrow::{step_schema_with, steps_to_batch};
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

/// O caminho da rede, que escreve os *patches* direto na mensagem e reaproveita a
/// memória dela, dá o mesmo que montar o lote pelos passos lidos.
#[test]
fn jepa_0009_r5_as_mensagens_sao_o_lote() {
    for dtype in ["f16", "bf16", "f32"] {
        let (_m, db) = machine(4);
        let w = world(4);
        let e = epoch(&db, "a", dtype).unwrap();
        let kind = Dtype::from_name(dtype).unwrap();
        for k in 0..4 {
            let t = trajectory(&db, k).unwrap();
            let mut steps = inputs(&w, k, kind);
            // *Patches* que faltam, um em cada lugar: têm de sair zerados.
            for (i, s) in &mut steps {
                if s.absent.is_empty() && i.is_multiple_of(3) {
                    s.absent = (0..4).map(|p| p == *i as usize % 4).collect();
                }
            }
            append(&db, e, t, &steps).unwrap();
            healthy(&db, e, t.0, STEPS).unwrap();
        }
        let lsn = db.engine().snapshot().lsn().0;
        for more in [json!({}), json!({"patches": false})] {
            for per_message in [1, 4, 100] {
                let mut o = json!({"lsn": lsn, "batches": 12});
                for (k, v) in more.as_object().unwrap() {
                    o[k] = v.clone();
                }
                let o = replay_order(e, o);
                let want = batches(&db, &o).unwrap();
                let mut r = db.replay(&o).unwrap();
                let mut absent = 0;
                for rows in &want {
                    let got = db.next_messages(&mut r, per_message).unwrap().unwrap();
                    let parts: Vec<_> = rows.chunks(per_message).collect();
                    assert_eq!(got.len(), parts.len());
                    for (got, rows) in got.iter().zip(parts) {
                        assert_eq!(*got, r.schema.batch(rows).unwrap());
                    }
                    for r in rows {
                        let Content::Steps(s) = &r.content else {
                            panic!("veio mídia")
                        };
                        absent += s.iter().flat_map(|s| &s.absent).filter(|a| **a).count();
                    }
                }
                assert!(absent > 10, "{absent}");
                assert!(db.next_messages(&mut r, per_message).unwrap().is_none());
            }
        }
    }
}

/// O mesmo na leitura, com o buraco de captura no meio, e partes que cortam blocos.
#[test]
fn jepa_0009_r5_a_mensagem_da_leitura_sao_os_passos() {
    let (_m, db) = machine(4);
    let (e, ids) = filled(&db);
    for more in [
        json!({}),
        json!({"patches": false}),
        json!({"from": 3, "to": 29}),
    ] {
        let r = db.read(&read_order(e, ids[1], more)).unwrap();
        let schema = step_schema_with(&r.shape, r.patches(), Default::default());
        for size in [1, 5, 40] {
            for from in r.steps.clone().step_by(size) {
                let part = from..(from + size as u32).min(r.steps.end);
                let steps = db.read_part(&r, part.clone()).unwrap();
                let want = steps_to_batch(&r.shape, &schema, &steps).unwrap();
                assert_eq!(db.read_message(&r, part, &schema).unwrap(), want);
            }
        }
    }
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

/// No meio de um treino, um trecho vai para a quarentena e uma trajetória é
/// apagada: a partir daí nada deles sai, e os lotes continuam inteiros e seguidos.
/// Quem retoma o treino em outro processo recebe os mesmos.
#[test]
fn jepa_0006_r9_jepa_0007_r13_o_treino_em_andamento_larga_o_que_saiu() {
    for media_only in [false, true] {
        let (m, db) = machine(40);
        let (e, ids) = filled(&db);
        let lsn = db.engine().snapshot().lsn().0;
        let order = |more: serde_json::Value| {
            let mut o = json!({"lsn": lsn, "batches": 30, "media_only": media_only});
            for (k, v) in more.as_object().unwrap() {
                o[k] = v.clone();
            }
            replay_order(e, o)
        };
        let mut r = db.replay(&order(json!({}))).unwrap();
        let mut got: Vec<Vec<WindowRow>> = Vec::new();
        let more = |db: &Database, r: &mut _, got: &mut Vec<_>, n: usize| {
            got.extend((0..n).map(|_| db.next_batch(r).unwrap().unwrap()));
        };
        // Quatro não é múltiplo de três: há lotes sorteados e ainda não entregues.
        more(&db, &mut r, &mut got, 4);
        let first_table = r.table().id();
        set(&db, e, ids[1], 10..30, "quarantined");
        more(&db, &mut r, &mut got, 7);
        erase(&db, json!({"trajectory": ids[2]})).unwrap();
        more(&db, &mut r, &mut got, 9);
        assert_ne!(r.table().id(), first_table);

        for (i, b) in got.iter().enumerate() {
            assert_eq!(b.len(), 6, "lote {i}");
            for w in b {
                assert_eq!(w.batch, i as u64);
                let bad = w.trajectory == ids[1] && w.first_step < 30 && w.first_step + 4 > 10;
                assert!(i < 4 || !bad, "lote {i}: {w:?}");
                assert!(i < 11 || w.trajectory != ids[2], "lote {i}: {w:?}");
            }
        }
        let used = |t: u64, all: &[Vec<WindowRow>]| all.iter().flatten().any(|w| w.trajectory == t);
        assert!(
            used(ids[1], &got[..4]) && used(ids[2], &got[..11]),
            "a semente não serve"
        );

        // Outro processo, do mesmo lsn: os lotes de depois da última mudança.
        drop(r);
        db.close().unwrap();
        let db = open(m.env(), Path::new(DIR)).unwrap();
        let again = batches(&db, &order(json!({"first_batch": 11, "batches": 9}))).unwrap();
        assert_eq!(again, got[11..]);

        // O trecho volta a servir, e volta a sair.
        set(&db, e, ids[1], 10..30, "recovering");
        set(&db, e, ids[1], 10..30, "healthy");
        let back = batches(&db, &order(json!({"first_batch": 50}))).unwrap();
        assert!(used(ids[1], &back) && !used(ids[2], &back));

        // Sem sobrar nada, o treino para e diz por quê.
        let mut r = db.replay(&order(json!({}))).unwrap();
        db.next_batch(&mut r).unwrap().unwrap();
        for t in [0, 1, 3] {
            erase(&db, json!({"trajectory": ids[t]})).unwrap();
        }
        let e = db.next_batch(&mut r).unwrap_err();
        assert_eq!(e.code(), "JEPA_E_NOT_FOUND");
        assert!(e.to_string().contains("apagado"), "{e}");
    }
}

/// Quem treinou com esta trajetória: a resposta bate com os lotes que saíram, por
/// trecho de passos, e é a mesma depois de apagar a trajetória e de reabrir o banco.
#[test]
fn jepa_0006_r9_o_servidor_diz_que_lotes_levaram_a_trajetoria() {
    let (m, db) = machine(41);
    let (e, ids) = filled(&db);
    let (a, b) = ("a".repeat(32), "b".repeat(32));
    // `a` perde a conexão e repete dois lotes; `b` pega um a cada três. Nos testes se
    // anota de três em três lotes, e um por um quando eles não são seguidos.
    let (mut left, mut groups) = (Vec::new(), Vec::new());
    for (run, first, count, stride) in [(&a, 0, 9, 1), (&a, 7, 8, 1), (&b, 1, 6, 3)] {
        let o = json!({"run": run, "first_batch": first, "batches": count, "stride": stride, "batch_size": 2});
        let got = batches(&db, &replay_order(e, o)).unwrap();
        let numbers: Vec<u64> = got.iter().map(|rows| rows[0].batch).collect();
        let together = if stride == 1 { 3 } else { 1 };
        groups.extend(numbers.chunks(together).map(|g| (run, g.to_vec())));
        left.extend(got.into_iter().flatten().map(|w| (run, w)));
    }
    let check = |db: &Database| {
        let mut nobody = 0;
        for (t, from) in ids
            .iter()
            .flat_map(|t| (0..STEPS).step_by(5).map(move |s| (*t, s)))
        {
            let to = from + 2;
            let o = order(json!({"trajectory": t, "from": from, "to": to}));
            let v = db.trained_on(&o).unwrap();
            let used = |run: &String, batch: &u64| {
                left.iter().any(|(r, w)| {
                    (*r, &w.batch, w.trajectory) == (run, batch, t)
                        && w.first_step < to
                        && from < w.first_step + 4
                })
            };
            let runs = v["runs"].as_array().unwrap();
            nobody += usize::from(runs.is_empty());
            for (run, batch) in (0..25).flat_map(|i| [(&a, i), (&b, i)]) {
                let mut said = runs.iter().filter(|r| r["run"] == **run).flat_map(|r| {
                    let ranges = r["batches"].as_array().unwrap();
                    ranges.iter().map(|x| x[0].as_u64()..x[1].as_u64())
                });
                let mut with_it = groups
                    .iter()
                    .filter(|(r, g)| *r == run && g.iter().any(|b| used(run, b)));
                assert_eq!(
                    said.any(|x| x.contains(&Some(batch))),
                    with_it.any(|(_, g)| g.contains(&batch)),
                    "trajetória {t}, passo {from}, treino {run}, lote {batch}: {v}"
                );
            }
        }
        assert!(nobody > 0, "todo trecho saiu: a semente não serve");
    };
    check(&db);
    let by_name = order(json!({"source": "camera-1", "key": "t1"}));
    let whole = db.trained_on(&by_name).unwrap();
    assert_eq!(whole["trajectory"], ids[1]);
    assert_eq!(whole["runs"][0]["run"], a, "na ordem em que começaram");

    erase(&db, json!({"trajectory": ids[1]})).unwrap();
    check(&db);
    db.close().unwrap();
    let db = open(m.env(), Path::new(DIR)).unwrap();
    check(&db);
    let by_number = order(json!({"trajectory": ids[1]}));
    assert_eq!(db.trained_on(&by_number).unwrap()["runs"], whole["runs"]);

    for (bad, code) in [
        (json!({"trajectory": 99}), "JEPA_E_NOT_FOUND"),
        (
            json!({"source": "camera-1", "key": "t1"}),
            "JEPA_E_NOT_FOUND",
        ),
        (
            json!({"trajectory": ids[0], "from": 3, "to": 3}),
            "JEPA_E_INVALID",
        ),
    ] {
        let e = db.trained_on(&order(bad.clone())).unwrap_err();
        assert_eq!(e.code(), code, "{bad}");
    }
}

fn erase(db: &Database, more: serde_json::Value) -> Result<serde_json::Value> {
    let mut o = more;
    o["person"] = json!("Ana");
    db.erase_trajectory(&order(o))
}

fn set(db: &Database, epoch: u32, trajectory: u64, steps: std::ops::Range<u32>, health: &str) {
    db.set_health(&order(json!({
        "epoch": epoch, "trajectory": trajectory, "from": steps.start, "to": steps.end,
        "health": health, "person": "teste", "why": "teste",
    })))
    .unwrap();
}

/// A ordem de apagar: por nome ou por número, com ou sem o que foi imaginado a
/// partir dela, repetida, e com alguém ainda gravando.
#[test]
fn jepa_0008_r13_apagar_uma_trajetoria() {
    let (m, db) = machine(41);
    let (e, ids) = filled(&db);
    let imagined = |db: &Database, key: &str, from: u64| {
        let o = json!({
            "source": "camera-1", "key": key, "origin": "imagined", "imagined_from": [from, 3],
        });
        let t = db.open_trajectory(&order(o)).unwrap();
        let [id, token] = ["trajectory", "writer_token"].map(|k| t[k].as_u64().unwrap());
        append(db, e, (id, token), &inputs(&world(4), 2, Dtype::F16)).unwrap();
        id
    };
    let child = imagined(&db, "sonho", ids[1]);
    let grandchild = imagined(&db, "sonho do sonho", child);
    let other = imagined(&db, "outro", ids[3]);

    for (bad, code) in [
        (json!({}), "JEPA_E_INVALID"),
        (json!({"source": "camera-1"}), "JEPA_E_INVALID"),
        (
            json!({"trajectory": ids[1], "source": "camera-1", "key": "t1"}),
            "JEPA_E_INVALID",
        ),
        (json!({"trajectory": 999}), "JEPA_E_NOT_FOUND"),
        (
            json!({"source": "camera-1", "key": "t0"}),
            "JEPA_E_NOT_FOUND",
        ),
    ] {
        assert_eq!(erase(&db, bad.clone()).unwrap_err().code(), code, "{bad}");
    }
    let nobody = order(json!({"trajectory": ids[1], "person": " "}));
    assert_eq!(
        db.erase_trajectory(&nobody).unwrap_err().code(),
        "JEPA_E_INVALID"
    );
    assert!(read(&db, e, ids[1]).is_ok(), "nenhuma ordem errada apagou");

    // Ainda há quem grave, com a trilha aberta.
    let late = trajectory(&db, 1).unwrap();
    assert_eq!(late.0, ids[1]);
    let o = append_order(&db, e, late, json!({}));
    let shape = db.shape(e, jepa_testkit::ACTION_DIM, 0).unwrap();
    let track = db.open_track(&o, &shape, STEPS).unwrap();

    // `camera-1` tem pessoas: cifrada, não sobra byte que se leia.
    let asked = m.env().clock.wall_us();
    let v = erase(&db, json!({"source": "camera-1", "key": "t1"})).unwrap();
    assert_eq!(v["trajectory"], ids[1]);
    assert_eq!(v["erased"], json!([ids[1]]));
    assert_eq!(v["imagined_left"], json!([child, grandchild]));
    assert_eq!(v["clear_bytes_left"], 0);
    // O log diz quem mandou e quando.
    let lsn = jepa_types::Lsn(v["lsn"].as_u64().unwrap());
    let (kind, bytes) = db.engine().log().read_one(lsn).unwrap();
    let Event::TrajectoryErased { actor, at_us, .. } = &decode_record(kind, &bytes).unwrap()[0]
    else {
        panic!("o último registro não é o da exclusão")
    };
    assert_eq!(*actor, Actor::Person("Ana".into()));
    assert!((asked..=m.env().clock.wall_us()).contains(at_us));
    let steps = inputs(&world(4), 1, Dtype::F16);
    let more = vec![(STEPS, steps[0].1.clone())];
    assert_eq!(
        db.submit(&track, more).unwrap_err().code(),
        "JEPA_E_SHREDDED"
    );
    assert_eq!(read(&db, e, ids[1]).unwrap_err().code(), "JEPA_E_SHREDDED");

    drop(track);

    // Repetir termina o serviço. Agora só pelo número: o nome sumiu com ela.
    let v = erase(&db, json!({"trajectory": ids[1], "with_imagined": true})).unwrap();
    assert_eq!(v["erased"], json!([child, grandchild, ids[1]]));
    assert_eq!(v["imagined_left"], json!([]));
    let gone = erase(&db, json!({"source": "camera-1", "key": "t1"}));
    assert_eq!(gone.unwrap_err().code(), "JEPA_E_NOT_FOUND");
    assert!(db
        .engine()
        .snapshot()
        .trajectory_or(jepa_types::TrajectoryId(other))
        .is_ok());

    // `camera-0` é declarada sem pessoas: em claro, num arquivo que outra usa.
    let v = erase(&db, json!({"trajectory": ids[0]})).unwrap();
    assert!(v["clear_bytes_left"].as_u64().unwrap() > 0, "{v}");

    // A mesma chave agora é outra trajetória, vazia.
    let new = trajectory(&db, 1).unwrap().0;
    assert!(!ids.contains(&new));
    assert_eq!(db.status()["trajectories"], 4);

    db.close().unwrap();
    let db = open(m.env(), Path::new(DIR)).unwrap();
    for t in [ids[0], ids[1], child, grandchild] {
        assert_eq!(read(&db, e, t).unwrap_err().code(), "JEPA_E_SHREDDED");
    }
    assert!(read(&db, e, ids[2]).is_ok() && read(&db, e, ids[3]).is_ok());
    assert!(db.verify().unwrap().is_ok());

    // Com todas as que usavam os arquivos apagadas, os arquivos somem, e o que
    // estava em claro também.
    erase(&db, json!({"trajectory": ids[2]})).unwrap();
    m.clock.advance_us(3_600_000_000);
    let v = erase(&db, json!({"trajectory": ids[3], "with_imagined": true})).unwrap();
    assert_eq!(v["erased"], json!([other, ids[3]]));
    assert_eq!(v["clear_bytes_left"], 0);
    let v = erase(&db, json!({"trajectory": ids[2]})).unwrap();
    assert_eq!(v["clear_bytes_left"], json!(null), "não há mais como saber");
    assert_eq!(db.status()["block_bytes"], 0);
    let shards = Path::new(DIR).join("shards");
    let mut shards = m.env().fs.read_dir(&shards).unwrap();
    shards.retain(|f| f.len > 0);
    assert!(shards.is_empty(), "{shards:?}");
}

/// Com o servidor no ar, o espaço da que foi apagada volta sozinho, mesmo quando ela
/// divide arquivo com outra que fica.
#[test]
fn o_espaco_da_apagada_volta_sozinho() {
    let m = Machine::new(42);
    let (e, ids) = {
        let db = open(m.env(), Path::new(DIR)).unwrap();
        let r = filled(&db);
        db.close().unwrap();
        r
    };
    let options = jepa_server::db::DbOptions {
        compact_pause: std::time::Duration::from_millis(5),
        compact_min_dead: 0.1,
        ..Default::default()
    };
    let engine = jepa_engine::Options::default();
    let (db, _) = Database::open(m.env(), Path::new(DIR), engine, options).unwrap();
    let before = db.status()["block_bytes"].as_u64().unwrap();
    assert!(erase(&db, json!({"trajectory": ids[0]})).unwrap()["clear_bytes_left"] != 0);
    let since = std::time::Instant::now();
    let done = loop {
        let v = db.status();
        assert_eq!(v["compaction"]["error"], json!(null));
        if v["compaction"]["moved_bytes"] != 0 && v["compaction"]["freed_bytes"] != 0 {
            break v;
        }
        assert!(since.elapsed().as_secs() < 20, "{v}");
        m.clock.advance_us(60_000_000);
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    assert_eq!(done["compaction"]["unreadable"], json!([]));
    assert!(done["block_bytes"].as_u64().unwrap() < before);
    for t in &ids[1..] {
        assert_eq!(read(&db, e, *t).unwrap().len(), STEPS as usize);
    }
    assert!(db.verify().unwrap().is_ok());
    db.close().unwrap();
}

fn read(db: &Database, epoch: u32, trajectory: u64) -> Result<Vec<jepa_types::StepData>> {
    let r = db.read(&read_order(epoch, trajectory, json!({})))?;
    db.read_part(&r, r.steps.clone())
}

#[test]
fn jepa_0009_r7_jepa_0000_r6_modo_de_so_midia_nao_entrega_latente() {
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

/// Abrir é criar e assumir a escrita, e os dois vão em um registro só do log: quem
/// grava trajetórias curtas paga essa espera pelo disco em cada uma.
#[test]
fn abrir_uma_trajetoria_e_um_registro_no_log() {
    let (_m, db) = machine(1);
    // A primeira também cria a fonte.
    trajectory(&db, 0).unwrap();
    let lsn = || db.status()["lsn"].as_u64().unwrap();
    let before = lsn();
    let (id, token) = trajectory(&db, 1).unwrap();
    assert_eq!(lsn(), before + 1);
    // De novo: a mesma, com outro dono.
    let (same, newer) = trajectory(&db, 1).unwrap();
    assert_eq!((same, lsn()), (id, before + 2));
    assert!(newer > token);
}

/// Dois clientes reabrem a mesma trajetória ao mesmo tempo, como depois de uma queda da
/// rede: um dos dois fica com ela, e esse consegue gravar.
#[test]
fn jepa_0001_r6_de_dois_que_abrem_juntos_um_grava() {
    let (_m, db) = machine(9);
    let e = epoch(&db, "a", "f16").unwrap();
    let steps = inputs(&world(1), 0, Dtype::F16);
    trajectory(&db, 0).unwrap();
    for round in 0..300 {
        let start = std::sync::Barrier::new(4);
        let all: Vec<_> = std::thread::scope(|s| {
            let open = || {
                start.wait();
                trajectory(&db, 0).unwrap()
            };
            let all: Vec<_> = (0..4).map(|_| s.spawn(open)).collect();
            all.into_iter().map(|t| t.join().unwrap()).collect()
        });
        let last = all.into_iter().max_by_key(|t| t.1).unwrap();
        append(&db, e, last, &steps[..1]).unwrap_or_else(|e| panic!("rodada {round}: {e}"));
    }
}
