//! O processo de verdade, morto com `kill -9` no meio da gravação, várias vezes, no
//! disco de verdade. Tudo o que ele disse ter gravado está lá.
//!
//! Morrer não é faltar energia: o sistema operacional ainda tem na memória o que
//! o processo escreveu. Quem cobra a falta de energia é `tests/queda.rs`.

mod comum;

use comum::*;
use jepa_catalog::TrackKey;
use jepa_engine::{Engine, Options};
use jepa_types::{Env, Role};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

const PASTA: &str = "JEPA_TESTE_MORTE";

fn opcoes_de_disco() -> Options {
    Options {
        checkpoint_every: 25,
        background: true,
        ..opcoes()
    }
}

/// Não é um teste: é o processo que o outro mata. Diz na saída cada bloco depois
/// de confirmado.
#[test]
#[ignore = "é o processo filho de processo_morto_nao_perde_o_que_confirmou"]
fn filho() {
    let Some(pasta) = std::env::var_os(PASTA) else {
        return;
    };
    let (db, _) = Engine::open(Env::os(), pasta.as_ref(), opcoes_de_disco()).unwrap();
    std::thread::scope(|s| {
        for i in 0..4 {
            let db = &db;
            s.spawn(move || {
                let x = trilha(db, &format!("t{i}"), i % 2 == 0).unwrap();
                let mut de = db.snapshot().trajectory(x.t).unwrap().next_step;
                loop {
                    let c = grava(db, &x, de..de + 3).unwrap();
                    let linha = format!("\nok {} {} {}\n", x.t, de, c.lsn);
                    std::io::stdout().write_all(linha.as_bytes()).unwrap();
                    de += 3;
                }
            });
        }
    });
}

#[test]
fn processo_morto_nao_perde_o_que_confirmou() {
    let d = tempfile::tempdir().unwrap();
    let mut ditos: Vec<(u64, u32, u64)> = Vec::new();
    for vez in 0..8u64 {
        let mut filho = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "filho", "--ignored", "--nocapture"])
            .env(PASTA, d.path())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let saida = BufReader::new(filho.stdout.take().unwrap());
        let (avisa, gravou) = std::sync::mpsc::channel();
        let le = std::thread::spawn(move || {
            saida
                .lines()
                .map_while(Result::ok)
                .inspect(|l| {
                    if l.starts_with("ok ") {
                        let _ = avisa.send(());
                    }
                })
                .filter_map(|l| {
                    let mut p = l.strip_prefix("ok ")?.split(' ');
                    // A última linha pode ter saído pela metade.
                    Some((
                        p.next()?.parse().ok()?,
                        p.next()?.parse().ok()?,
                        p.next()?.parse().ok()?,
                    ))
                })
                .collect::<Vec<(u64, u32, u64)>>()
        });
        // O tempo conta da primeira gravação: em máquina ocupada, o filho pode
        // demorar mais que isto só para abrir o banco.
        let _ = gravou.recv_timeout(Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(20 + vez * 37));
        filho.kill().unwrap();
        filho.wait().unwrap();
        let novos = le.join().unwrap();
        assert!(!novos.is_empty(), "morreu antes de gravar");
        ditos.extend(novos);

        let (db, r) = Engine::open(Env::os(), d.path(), opcoes_de_disco()).unwrap();
        assert!(r.storage.damaged.is_empty() && r.missing_keys.is_empty());
        let s = db.snapshot();
        for (t, passo, lsn) in &ditos {
            let track = TrackKey {
                epoch: jepa_types::EpochId(1),
                role: Role::Shared,
                trajectory: jepa_types::TrajectoryId(*t),
            };
            let b = s
                .block_at(track, *passo)
                .expect("sumiu um bloco confirmado");
            assert_eq!((b.block.first_step, b.lsn.0), (*passo, *lsn));
            confere(&db, &b.block).unwrap();
        }
        sem_problemas(&db).unwrap();
    }
}
