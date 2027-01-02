//! O banco no dia a dia: o que aceita, o que recusa, e o que a conferência acha.

mod comum;

use comum::*;
use jepa_catalog::{CommittedBlock, Event, TrackKey};
use jepa_engine::{Engine, NewBlock, OpenReport, Options};
use jepa_testkit::{Crash, Fault, Machine};
use jepa_types::{BlockReader, Env, Error, Lsn, Want};
use jepa_wal::MasterKey;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn abre_e_conta(env: Env) -> (Engine, OpenReport) {
    Engine::open(env, Path::new(DIR), opcoes()).unwrap()
}

fn arquivos(m: &Machine, pasta: &str) -> Vec<PathBuf> {
    let p = Path::new(DIR).join(pasta);
    let todos = m.disk.files().into_iter().map(|(f, _)| f);
    todos.filter(|f| f.parent() == Some(&p)).collect()
}

#[test]
fn repetir_um_bloco_devolve_a_mesma_confirmacao() {
    let m = Machine::new(1);
    let db = abre(m.env()).unwrap();
    let x = trilha(&db, "t", false).unwrap();
    let n = NewBlock {
        block: bloco(&db, &x, 0..4).unwrap(),
        writer_token: x.token,
    };
    let c = db.commit(vec![n.clone()]).remove(0).unwrap();
    let lsn = db.log().head();
    assert_eq!(db.commit(vec![n.clone()]).remove(0).unwrap(), c);
    assert_eq!(db.log().head(), lsn, "repetir não grava nada");
    // Os mesmos passos com outros bytes não são o mesmo bloco.
    let outro = NewBlock {
        block: bloco(&db, &x, 0..3).unwrap(),
        ..n
    };
    assert_eq!(codigo(db.commit(vec![outro]).remove(0)), "JEPA_E_CONFLICT");
}

#[test]
fn bloco_errado_e_recusado_sem_levar_os_vizinhos() {
    let m = Machine::new(2);
    let db = abre(m.env()).unwrap();
    let clara = trilha(&db, "clara", true).unwrap();
    let cifrada = trilha(&db, "cifrada", false).unwrap();
    let n = |x: &Trilha, passos| NewBlock {
        block: bloco(&db, x, passos).unwrap(),
        writer_token: x.token,
    };
    // Bloco em claro com o número de uma trajetória cifrada, e o contrário.
    let trocado = |de: &Trilha, para: &Trilha| {
        let mut b = jepa_format::BlockBuilder::new(jepa_format::BlockSpec {
            trajectory: para.t,
            bundle: para.bundle,
            action_dim: 1,
            ..jepa_format::BlockSpec::new(para.epoca, &espaco(1), jepa_types::Role::Shared)
        })
        .unwrap();
        b.push(&jepa_types::StepInput {
            patches: vec![0; 96],
            action_in: Some(vec![0.0]),
            ..Default::default()
        })
        .unwrap();
        let block = match db.cipher(de.t).unwrap() {
            Some(c) => b.finish_sealed(&*c, &jepa_types::io::OsEntropy).unwrap(),
            None => b.finish().unwrap(),
        };
        NewBlock {
            block,
            writer_token: para.token,
        }
    };
    let antigo = NewBlock {
        writer_token: clara.token + 1,
        ..n(&clara, 0..4)
    };
    let r = db.commit(vec![
        antigo,
        n(&clara, 0..4),
        trocado(&clara, &cifrada),
        trocado(&cifrada, &clara),
        n(&cifrada, 0..2),
        n(&clara, 5..6), // falta o 4
        n(&clara, 4..6),
    ]);
    let veio: Vec<_> = r
        .iter()
        .map(|r| r.as_ref().map_or_else(|e| e.code(), |_| "ok"))
        .collect();
    let (ok, errado) = ("ok", "JEPA_E_INVALID");
    assert_eq!(veio, ["JEPA_E_FENCED", ok, errado, errado, ok, errado, ok]);
    // Os três aceitos dividem um registro do log.
    let lsns: BTreeSet<_> = r.iter().flatten().map(|c| c.lsn).collect();
    assert_eq!(lsns.len(), 1);
    for c in r.iter().flatten() {
        confere(&db, &c.block).unwrap();
    }

    // De outra dimensão.
    let outra = db.update(|d| {
        d.epoch(
            "outra",
            &jepa_types::EpochSpec {
                latent_dim: 7,
                ..espaco(2)
            },
        )
    });
    let torto = NewBlock {
        block: bloco(
            &db,
            &Trilha {
                epoca: outra.unwrap(),
                ..clara
            },
            6..7,
        )
        .unwrap(),
        writer_token: clara.token,
    };
    assert_eq!(
        codigo(db.commit(vec![torto]).remove(0)),
        "JEPA_E_SPACE_MISMATCH"
    );
}

/// Um endereço que ninguém gravou não entra no catálogo por nenhum caminho.
#[test]
fn jepa_0001_r1_bloco_so_entra_por_quem_o_grava() {
    let m = Machine::new(3);
    let db = abre(m.env()).unwrap();
    let x = trilha(&db, "t", true).unwrap();
    let c = grava(&db, &x, 0..4).unwrap();
    let mut block = c.block;
    block.first_step = 4;
    block.addr.offset += 1 << 20;
    let falso = db.update(|d| {
        d.push(Event::Commit {
            blocks: vec![CommittedBlock {
                block,
                writer_token: x.token,
                gaps: vec![],
                non_finite: 0,
            }],
        })
    });
    assert_eq!(codigo(falso), "JEPA_E_INVALID");
    assert_eq!(db.snapshot().blocks().count(), 1);
}

#[test]
fn jepa_0008_r11_um_segundo_processo_nao_abre() {
    let m = Machine::new(4);
    let db = abre(m.env()).unwrap();
    assert_eq!(codigo(abre(m.env())), "JEPA_E_LOCKED");
    drop(db);
    abre(m.env()).unwrap();

    let d = tempfile::tempdir().unwrap();
    let (db, _) = Engine::open(Env::os(), d.path(), Options::default()).unwrap();
    let outro = Engine::open(Env::os(), d.path(), Options::default());
    assert_eq!(codigo(outro), "JEPA_E_LOCKED");
    drop(db);
    Engine::open(Env::os(), d.path(), Options::default()).unwrap();
}

/// Muitas linhas ao mesmo tempo: tudo volta certo, e os `fsync` se dividem.
#[test]
fn jepa_0001_r4_escritas_simultaneas_dividem_o_disco() {
    let d = tempfile::tempdir().unwrap();
    let opcoes = || Options {
        checkpoint_every: 20,
        background: true,
        ..opcoes()
    };
    let (db, _) = Engine::open(Env::os(), d.path(), opcoes()).unwrap();
    let antes = db.log().head().0;
    let feitos: Vec<_> = std::thread::scope(|s| {
        let linhas: Vec<_> = (0..8u32)
            .map(|i| {
                let db = &db;
                s.spawn(move || {
                    let x = trilha(db, &format!("t{i}"), i % 2 == 0).unwrap();
                    (0..25u32)
                        .map(|k| {
                            let c = grava(db, &x, k * 3..k * 3 + 3).unwrap();
                            // Confirmado já aparece, para quem gravou e para todos.
                            assert!(db.snapshot().lsn() >= c.lsn);
                            confere(db, &c.block).unwrap();
                            c
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        linhas.into_iter().flat_map(|l| l.join().unwrap()).collect()
    });
    assert_eq!(feitos.len(), 200);
    let registros = db.log().head().0 - antes;
    assert!(registros < 208, "{registros} registros para 200 blocos");
    sem_problemas(&db).unwrap();
    db.close().unwrap();

    let (db, r) = Engine::open(Env::os(), d.path(), opcoes()).unwrap();
    assert_eq!((r.catalog.replayed, r.created), (0, false), "{r:?}");
    for c in &feitos {
        confere(&db, &c.block).unwrap();
    }
}

/// Depois de um `fsync` que falhou a escrita para, mesmo que o disco volte a
/// responder que sim; a leitura continua; e reabrir resolve.
#[test]
fn jepa_0008_r4_fsync_que_falha_para_a_escrita_e_nao_a_leitura() {
    let mut parou = 0;
    for op in 1..30 {
        let m = Machine::new(op);
        let db = abre(m.env()).unwrap();
        let x = trilha(&db, "t", true).unwrap();
        let c = grava(&db, &x, 0..4).unwrap();
        m.disk.plan(op, Fault::Error);
        let r = grava(&db, &x, 4..8);
        m.disk.heal();
        confere(&db, &c.block).unwrap();
        if db.read_only().is_some() {
            parou += 1;
            assert!(r.is_err());
            assert_eq!(codigo(grava(&db, &x, 4..8)), "JEPA_E_READ_ONLY");
            assert_eq!(codigo(trilha(&db, "u", true)), "JEPA_E_READ_ONLY");
            confere(&db, &c.block).unwrap();
        }
        drop(db);
        let db = abre(m.env()).unwrap();
        confere(&db, &c.block).unwrap();
        let fim = db.snapshot().trajectory(x.t).unwrap().next_step;
        assert!(fim == 8 || r.is_err(), "confirmou e sumiu");
        grava(&db, &x, fim..fim + 4).unwrap();
        sem_problemas(&db).unwrap();
    }
    assert!(parou >= 2, "só {parou} erros caíram em um fsync");
}

/// O mesmo quando a falha é no arquivo de chaves, ao abrir uma trajetória cifrada.
#[test]
fn jepa_0008_r4_fsync_que_falha_nas_chaves_tambem_para_a_escrita() {
    let mut parou = 0;
    for op in 1..12 {
        let m = Machine::new(op);
        let db = abre(m.env()).unwrap();
        let x = trilha(&db, "t", false).unwrap();
        m.disk.plan(op, Fault::Error);
        let r = trilha(&db, "u", false);
        m.disk.heal();
        if db.read_only().is_some() {
            parou += 1;
            assert!(r.is_err());
            assert_eq!(codigo(grava(&db, &x, 0..4)), "JEPA_E_READ_ONLY");
        } else {
            // Se não parou, continua servindo para tudo.
            trilha(&db, "u", false).unwrap();
            grava(&db, &x, 0..4).unwrap();
        }
        drop(db);
        let db = abre(m.env()).unwrap();
        trilha(&db, "u", false).unwrap();
        sem_problemas(&db).unwrap();
    }
    assert!(parou >= 2, "só {parou} erros caíram em um fsync");
}

/// Sem *checkpoint*, com ele estragado, trocado pelo de outro banco ou de outra
/// história: o catálogo sai igual, e a abertura diz o que recusou.
#[test]
fn jepa_0008_r6_checkpoint_que_nao_confere_nao_e_usado() {
    let vida = |semente: u64, blocos: u32| {
        let m = Machine::new(semente);
        let db = abre(m.env()).unwrap();
        let x = trilha(&db, "t", false).unwrap();
        for k in 0..blocos {
            grava(&db, &x, k * 2..k * 2 + 2).unwrap();
        }
        let h = db.snapshot().state_hash();
        drop(db);
        m.disk.reboot(Crash::Process);
        (m, h)
    };
    let (m, certo) = vida(5, 11);
    let pontos = arquivos(&m, "catalogo");
    assert_eq!(pontos.len(), 2, "guarda dois: {pontos:?}");
    let (db, r) = abre_e_conta(m.env());
    assert_eq!(r.catalog.from_checkpoint, Lsn(12));
    assert!(r.rejected_checkpoints.is_empty() && r.catalog.replayed == 0);
    drop(db);

    // O mais novo estragado, em vários lugares: serve o anterior.
    let novo = pontos.iter().max().unwrap();
    for byte in [0, 5, 20, 40, 95, 96, 400] {
        m.disk.flip_bit(novo, byte, 3).unwrap();
        let (db, r) = abre_e_conta(m.env());
        assert_eq!(r.rejected_checkpoints.len(), 1, "byte {byte}");
        assert_eq!(r.catalog.from_checkpoint, Lsn(9));
        assert_eq!(db.snapshot().state_hash(), certo);
        drop(db);
        // Abrir não grava outro por cima do estragado, e por isso ele volta.
        m.disk.flip_bit(novo, byte, 3).unwrap();
    }

    // O de outro banco, e o de uma cópia deste que seguiu outro caminho: o mesmo
    // número de banco e de registros, com outros blocos (a cifra sorteia).
    for semente in [6, 5] {
        let (outro, h) = vida(semente, 11);
        let (m, certo) = vida(5, 11);
        assert_ne!(h, certo);
        for p in arquivos(&m, "catalogo") {
            m.env().fs.remove_file(&p).unwrap();
        }
        for p in arquivos(&outro, "catalogo") {
            m.env().publish(&p, &outro.disk.peek(&p).unwrap()).unwrap();
        }
        let (db, r) = abre_e_conta(m.env());
        assert_eq!(r.rejected_checkpoints.len(), 2);
        assert_eq!(
            (r.catalog.from_checkpoint, r.catalog.replayed),
            (Lsn::ZERO, 12)
        );
        assert_eq!(db.snapshot().state_hash(), certo);
    }
}

/// Um defeito de cada tipo, e a conferência acha todos, dizendo onde, sem mexer
/// em nada.
#[test]
fn jepa_0008_r9_a_conferencia_acha_cada_defeito() {
    let m = Machine::new(7);
    let db = abre(m.env()).unwrap();
    let clara = trilha(&db, "clara", true).unwrap();
    let cifrada = trilha(&db, "cifrada", false).unwrap();
    let mut blocos = Vec::new();
    for k in 0..6 {
        blocos.push(grava(&db, &clara, k * 4..k * 4 + 4).unwrap().block);
        blocos.push(grava(&db, &cifrada, k * 4..k * 4 + 4).unwrap().block);
    }
    let r = db.verify().unwrap();
    assert!(r.is_ok(), "{r:?}");
    assert_eq!((r.blocks, r.steps, r.keys), (12, 48, 1));
    assert_eq!(r.records, db.log().head().0);
    assert!(r.checkpoints == 2 && r.shards > 1, "{r:?}");

    // Cada bit de um bloco, de uma chave, de um checkpoint e do log.
    let onde = |db: &Engine| -> Vec<String> {
        let r = db.verify().unwrap();
        r.problems.iter().map(|p| p.place.clone()).collect()
    };
    for b in &blocos[..2] {
        let shard = Path::new(DIR).join(format!("shards/{}", b.addr.shard));
        let shard = arquivos(&m, "shards")
            .into_iter()
            .find(|p| p.to_str().unwrap().starts_with(shard.to_str().unwrap()))
            .unwrap();
        for byte in (0..b.addr.len).step_by(37) {
            m.disk.flip_bit(&shard, b.addr.offset + byte, 1).unwrap();
            let achou = onde(&db);
            assert!(
                achou.iter().any(|o| o.contains(&b.addr.block.to_string())),
                "byte {byte} do bloco: {achou:?}"
            );
            assert!(
                db.read_steps(b, b.steps(), Want::ALL).is_err() || confere(&db, b).is_ok(),
                "leu errado sem avisar"
            );
            m.disk.flip_bit(&shard, b.addr.offset + byte, 1).unwrap();
        }
    }
    for (pasta, nome) in [
        ("chaves", "chave"),
        ("catalogo", "catalogo"),
        ("log", "log"),
    ] {
        for f in arquivos(&m, pasta) {
            let n = m.disk.peek(&f).unwrap().len() as u64;
            if f.ends_with("durable.jpd") {
                continue; // Só serve ao abrir, e tem duas cópias.
            }
            for byte in (n / 40..n).step_by(n as usize / 9 + 1) {
                m.disk.flip_bit(&f, byte, 6).unwrap();
                let achou = onde(&db);
                let vaga_usada = pasta != "chaves" || (64..64 + 96).contains(&byte);
                assert!(
                    !vaga_usada || achou.iter().any(|o| o.contains(nome)),
                    "byte {byte} de {}: {achou:?}",
                    f.display()
                );
                m.disk.flip_bit(&f, byte, 6).unwrap();
            }
        }
    }
    assert!(onde(&db).is_empty(), "tudo voltou ao lugar");
}

#[test]
fn outra_chave_mestra_nao_abre_bloco_cifrado() {
    let m = Machine::new(8);
    let db = abre(m.env()).unwrap();
    let x = trilha(&db, "pessoa", false).unwrap();
    let c = grava(&db, &x, 0..4).unwrap();
    drop(db);
    for mestra in [None, Some(MasterKey::new([1; 32]))] {
        let o = Options {
            master_key: mestra,
            ..opcoes()
        };
        let (db, _) = Engine::open(m.env(), Path::new(DIR), o).unwrap();
        let r = db.read_steps(&c.block, 0..4, Want::ALL);
        assert_eq!(codigo(r), "JEPA_E_INVALID");
        assert!(!db.verify().unwrap().is_ok());
    }
    confere(&abre(m.env()).unwrap(), &c.block).unwrap();
}

/// A coleta apaga o que ninguém cita, e espera por quem ainda tem na mão um
/// retrato antigo.
#[test]
fn a_coleta_respeita_quem_ainda_le() {
    let m = Machine::new(9);
    let db = abre(m.env()).unwrap();
    let vai = trilha(&db, "vai", true).unwrap();
    for k in 0..30 {
        grava(&db, &vai, k * 4..k * 4 + 4).unwrap();
    }
    let fica = trilha(&db, "fica", true).unwrap();
    let c = grava(&db, &fica, 0..4).unwrap();
    let antigo = db.snapshot();
    db.erase(vai.t, &quem()).unwrap();
    m.clock.advance_us(60_000_000);
    let shards = arquivos(&m, "shards").len();
    assert!(shards > 2, "{shards}");
    assert!(db.collect().unwrap().removed.is_empty(), "alguém ainda lê");
    drop(antigo);
    let r = db.collect().unwrap();
    // Ficam o que tem o bloco vivo e, talvez, o que ainda recebe blocos.
    assert!(r.removed.len() >= shards - 2, "{r:?}");
    confere(&db, &c.block).unwrap();
    sem_problemas(&db).unwrap();
    let track = TrackKey::of(&c.block);
    assert!(db.snapshot().block_at(track, 0).is_some());
}

/// Um banco sem o arquivo de identidade não vira um banco novo por cima do velho.
#[test]
fn identidade_perdida_nao_e_reinventada() {
    let m = Machine::new(10);
    drop(abre(m.env()).unwrap());
    let id = Path::new(DIR).join("JEPADB");
    m.env().fs.remove_file(&id).unwrap();
    assert!(matches!(abre(m.env()), Err(Error::Corrupt(_))));
}
