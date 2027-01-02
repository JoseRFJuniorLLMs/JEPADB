//! A cópia de segurança: abre como um banco inteiro, com tudo o que estava confirmado,
//! e uma cópia que parou no meio não abre.

mod comum;

use comum::para::{Onde, Para};
use comum::*;
use jepa_catalog::TrackKey;
use jepa_engine::{Backup, Engine, OpenReport, Options};
use jepa_testkit::{crash_everywhere, Crash, CrashPlan, Fault, Faults, Machine};
use jepa_types::{BlockRef, Env, EventLog, Result};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

const COPIA: &str = "/fora/copia";

fn abre_em(env: Env, dir: &Path) -> Result<(Engine, OpenReport)> {
    Engine::open(env, dir, opcoes())
}

fn blocos(db: &Engine) -> Vec<BlockRef> {
    db.snapshot().blocks().map(|b| b.block).collect()
}

/// Trajetórias em claro e cifradas, uma apagada, arquivos compactados, e um arquivo
/// que ainda recebe blocos.
fn vida(db: &Engine) -> Result<Vec<Trilha>> {
    let mut t = Vec::new();
    for (i, nome) in ["a", "b", "c", "sai"].iter().enumerate() {
        t.push(trilha(db, nome, i % 2 == 0)?);
    }
    for r in 0..5 {
        for x in &t {
            grava(db, x, r * 4..r * 4 + 4)?;
        }
    }
    db.erase(t[3].t, &quem())?;
    db.compact(0.2)?;
    grava(db, &t[0], 20..23)?;
    t.pop();
    Ok(t)
}

fn corrente(log: &dyn EventLog) -> Vec<(u64, u16, Vec<u8>)> {
    let mut v = Vec::new();
    log.read_from(jepa_types::Lsn(1), &mut |r| {
        v.push((r.hlc, r.kind, r.payload.to_vec()));
        Ok(())
    })
    .unwrap();
    v
}

/// A cópia abre sem nada a consertar, e tem o que o banco tinha.
fn cobra(db: &Engine, env: Env, dir: &Path, feita: &Backup) -> Engine {
    let (copia, r) = abre_em(env, dir).unwrap();
    assert!(!r.created && r.tail_cut.is_none() && r.unproven_after.is_none());
    assert!(r.rejected_checkpoints.is_empty() && r.missing_keys.is_empty());
    assert_eq!((r.catalog.replayed, &r.storage), (0, &Default::default()));
    assert_eq!(copia.snapshot().lsn(), feita.lsn);
    assert_eq!(copia.id(), db.id());
    assert_eq!(copia.created_us(), db.created_us());
    for b in blocos(&copia) {
        confere(&copia, &b).unwrap();
    }
    sem_problemas(&copia).unwrap();
    copia
}

#[test]
fn jepa_0008_r14_a_copia_e_o_banco_inteiro() {
    let m = Machine::new(41);
    let db = abre(m.env()).unwrap();
    let t = vida(&db).unwrap();
    let feita = db.backup(Path::new(COPIA)).unwrap();
    assert!(feita.damaged.is_empty() && feita.shards > 2, "{feita:?}");
    assert_eq!(feita.blocks, blocos(&db).len() as u64);

    let copia = cobra(&db, m.env(), Path::new(COPIA), &feita);
    assert_eq!(blocos(&copia), blocos(&db));
    assert_eq!(copia.snapshot().state_hash(), db.snapshot().state_hash());
    assert_eq!(corrente(copia.log()), corrente(db.log()));

    // Daqui cada um segue o seu caminho, e quem gravava continua de onde parou.
    grava(&copia, &t[0], 23..26).unwrap();
    grava(&db, &t[1], 20..24).unwrap();
    let nova = trilha(&copia, "só na cópia", false).unwrap();
    grava(&copia, &nova, 0..4).unwrap();
    sem_problemas(&copia).unwrap();
    sem_problemas(&db).unwrap();

    // Restaurar para outra pasta é copiar a cópia.
    let outra = Path::new("/de/volta");
    let feita = copia.backup(outra).unwrap();
    assert_eq!(feita.blocks, copia.snapshot().blocks().count() as u64);
    copia.close().unwrap();
    let volta = cobra(&db, m.env(), outra, &feita);
    assert_eq!(volta.snapshot().trajectory(nova.t).unwrap().next_step, 4);
}

#[test]
fn jepa_0008_r14_banco_vazio_tambem_se_copia() {
    let m = Machine::new(42);
    let db = abre(m.env()).unwrap();
    let feita = db.backup(Path::new(COPIA)).unwrap();
    assert_eq!((feita.lsn.0, feita.blocks), (0, 0));
    let (copia, r) = abre_em(m.env(), Path::new(COPIA)).unwrap();
    assert!(!r.created && r.unproven_after.is_none());
    assert_eq!(copia.id(), db.id());
    grava(&copia, &trilha(&copia, "x", false).unwrap(), 0..4).unwrap();
}

/// O que chega durante a cópia vai nela, e o que é apagado durante a cópia não vai:
/// nem a chave, nem os bytes de quem é gravado em claro.
#[test]
fn jepa_0008_r16_o_apagado_durante_a_copia_nao_fica_nela() {
    for semente in 0..6 {
        // Com a compactação no meio, o arquivo inteiro sai; sem ela, sai um pedaço dele.
        apaga_durante_a_copia(semente, semente % 2 == 0);
    }
}

fn apaga_durante_a_copia(semente: u64, compacta: bool) {
    let m = Machine::new(semente);
    let (env, disco) = Para::novo(m.env());
    let db = abre(env).unwrap();
    let t = vida(&db).unwrap();
    let (clara, cifrada, fica) = (t[0], t[1], t[2]);
    let feita = std::thread::scope(|s| {
        disco.arma(Onde::CriaCopia);
        let copia = s.spawn(|| db.backup(Path::new(COPIA)));
        disco.espera();
        db.erase(clara.t, &quem()).unwrap();
        db.erase(cifrada.t, &quem()).unwrap();
        grava(&db, &fica, 20..24).unwrap();
        if compacta {
            db.compact(0.3).unwrap();
        }
        let nova = trilha(&db, "nova", true).unwrap();
        grava(&db, &nova, 0..4).unwrap();
        assert!(!copia.is_finished());
        disco.segue();
        copia.join().unwrap().unwrap()
    });
    assert_eq!(feita.lsn, db.snapshot().lsn());

    // Falta energia logo depois da resposta: o que ela prometeu já está no disco.
    m.disk.power_off();
    drop(db);
    m.disk.reboot(Crash::Power);

    // Os vetores em claro da apagada não estão em arquivo nenhum da cópia.
    let na_copia = |x: &Trilha, passo| {
        let v: Vec<f32> = vetores(x.t, passo);
        let quais: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let todos = m.disk.files();
        let meus = todos.iter().filter(|(p, _)| p.starts_with(COPIA));
        let tem = |p: &Path| {
            let b = m.disk.peek(p).unwrap();
            b.windows(quais.len()).any(|w| w == quais)
        };
        meus.filter(|(p, _)| tem(p)).count()
    };
    for p in [0, 5, 13, 21] {
        assert_eq!(na_copia(&clara, p), 0, "passo {p} da apagada");
    }
    assert_eq!(na_copia(&fica, 5), 1, "o teste acha o que existe");

    let db = abre(m.env()).unwrap();
    let copia = cobra(&db, m.env(), Path::new(COPIA), &feita);
    assert_eq!(blocos(&copia), blocos(&db));
    for x in [clara, cifrada] {
        assert_eq!(codigo(copia.cipher(x.t).map(drop)), "JEPA_E_SHREDDED");
    }
}

#[test]
fn a_copia_nao_toca_em_pasta_de_outro_nem_em_outro_banco() {
    let m = Machine::new(44);
    let db = abre(m.env()).unwrap();
    vida(&db).unwrap();
    let env = m.env();
    let antes = |p: &str| {
        let f = m.disk.files();
        f.into_iter()
            .filter(|(q, _)| q.starts_with(p))
            .collect::<Vec<_>>()
    };

    env.create_dir(Path::new("/fotos")).unwrap();
    env.publish(Path::new("/fotos/praia.jpg"), b"foto").unwrap();
    let havia = antes("/fotos");
    assert_eq!(codigo(db.backup(Path::new("/fotos"))), "JEPA_E_INVALID");
    assert_eq!(antes("/fotos"), havia);

    for dentro in [DIR.to_owned(), format!("{DIR}/copia")] {
        assert_eq!(codigo(db.backup(Path::new(&dentro))), "JEPA_E_INVALID");
    }

    db.backup(Path::new(COPIA)).unwrap();
    let havia = antes(COPIA);
    assert_eq!(codigo(db.backup(Path::new(COPIA))), "JEPA_E_CONFLICT");
    assert_eq!(antes(COPIA), havia);
    sem_problemas(&abre_em(m.env(), Path::new(COPIA)).unwrap().0).unwrap();
}

/// Um bloco já estragado não impede salvar os outros, e é dito.
#[test]
fn bloco_estragado_vai_como_esta_e_e_dito() {
    let m = Machine::new(45);
    let db = abre(m.env()).unwrap();
    vida(&db).unwrap();
    let ruim = blocos(&db)[3];
    let arquivo = Path::new(DIR)
        .join("shards")
        .join(format!("{}.jps", ruim.addr.shard));
    m.disk
        .flip_bit(&arquivo, ruim.addr.offset + 150, 2)
        .unwrap();
    let feita = db.backup(Path::new(COPIA)).unwrap();
    assert_eq!(feita.damaged.len(), 1, "{feita:?}");
    assert_eq!(feita.damaged[0].0, ruim);
    let (copia, _) = abre_em(m.env(), Path::new(COPIA)).unwrap();
    for b in blocos(&copia) {
        assert_eq!(confere(&copia, &b).is_err(), b == ruim);
    }
}

/// Um arquivo inteiro que se perdeu, no todo ou no fim, ou com o começo ilegível: o
/// resto se salva, e cada bloco perdido é dito uma vez.
#[test]
fn arquivo_perdido_nao_impede_de_salvar_o_resto() {
    for (semente, dano) in [(48, "sumiu"), (49, "só o começo"), (50, "sem começo")] {
        let m = Machine::new(semente);
        let db = abre(m.env()).unwrap();
        vida(&db).unwrap();
        let todos = blocos(&db);
        let shard = todos[3].addr.shard;
        let arquivo = Path::new(DIR).join("shards").join(format!("{shard}.jps"));
        match dano {
            "sumiu" => m.env().fs.remove_file(&arquivo).unwrap(),
            "só o começo" => m.disk.truncate(&arquivo, 4096).unwrap(),
            _ => m.disk.flip_bit(&arquivo, 9, 1).unwrap(),
        }
        // Quem já tinha o arquivo aberto não notaria.
        drop(db);
        let (db, _) = abre_em(m.env(), Path::new(DIR)).unwrap();
        let feita = db.backup(Path::new(COPIA)).unwrap();
        let mut perdidos: Vec<_> = todos.iter().filter(|b| b.addr.shard == shard).collect();
        let mut ditos: Vec<_> = feita.damaged.iter().map(|(b, _)| b).collect();
        perdidos.sort_unstable_by_key(|b| b.addr.offset);
        ditos.sort_unstable_by_key(|b| b.addr.offset);
        assert_eq!(ditos, perdidos, "{dano}");
        let (copia, _) = abre_em(m.env(), Path::new(COPIA)).unwrap();
        for b in todos.iter().filter(|b| b.addr.shard != shard) {
            confere(&copia, b).unwrap();
        }
    }
}

/// O banco parou de aceitar escrita porque o disco falhou: é quando mais se quer copiar.
#[test]
fn copia_um_banco_que_ficou_so_de_leitura() {
    let m = Machine::new(47);
    let db = abre(m.env()).unwrap();
    let t = vida(&db).unwrap();
    m.disk.set_faults(Faults {
        sync_error: 1.0,
        ..Faults::default()
    });
    assert!(grava(&db, &t[1], 20..24).is_err());
    m.disk.set_faults(Faults::default());
    assert_eq!(codigo(grava(&db, &t[1], 20..24)), "JEPA_E_READ_ONLY");
    let feita = db.backup(Path::new(COPIA)).unwrap();
    let copia = cobra(&db, m.env(), Path::new(COPIA), &feita);
    assert_eq!(blocos(&copia), blocos(&db));
    grava(&copia, &t[2], 20..24).unwrap();
}

/// Sem espaço, a cópia devolve o que ocupou, e o banco continua gravando.
#[test]
fn copia_que_nao_cabe_devolve_o_espaco() {
    let m = Machine::new(46);
    let db = abre(m.env()).unwrap();
    let t = vida(&db).unwrap();
    let ocupado = || m.disk.files().iter().map(|(_, n)| n).sum::<u64>();
    let antes = ocupado();
    for sobra in [1_000, 9_000, 30_000, 60_000] {
        m.disk.set_faults(Faults {
            capacity: Some(antes + sobra),
            ..Faults::default()
        });
        assert_eq!(codigo(db.backup(Path::new(COPIA))), "JEPA_E_DISK_FULL");
        assert!(ocupado() < antes + 500, "{} a mais", ocupado() - antes);
        assert!(db.read_only().is_none());
        m.disk.set_faults(Faults::default());
        let e = abre_em(m.env(), Path::new(COPIA)).unwrap_err();
        assert_eq!(e.code(), "JEPA_E_INVALID");
    }
    grava(&db, &t[1], 20..24).unwrap();
    // Com espaço, na mesma pasta, dá certo.
    let feita = db.backup(Path::new(COPIA)).unwrap();
    cobra(&db, m.env(), Path::new(COPIA), &feita);
}

/// Queda, erro e disco cheio em cada operação da cópia: o banco continua inteiro, e a
/// cópia ou abre inteira ou se recusa a abrir. Depois, copiar de novo para a mesma
/// pasta dá certo.
#[test]
fn jepa_0008_r15_copia_interrompida_nao_abre() {
    struct Feito {
        blocos: Vec<BlockRef>,
        copia: Option<Backup>,
    }
    fn trabalho(m: &Machine) -> Feito {
        let mut f = Feito {
            blocos: Vec::new(),
            copia: None,
        };
        let Ok(db) = abre(m.env()) else { return f };
        if vida(&db).is_err() {
            return f;
        }
        f.blocos = blocos(&db);
        f.copia = db.backup(Path::new(COPIA)).ok();
        f
    }
    fn cobra_queda(m: &Machine, f: &Feito) -> std::result::Result<(), String> {
        let e = |e: jepa_types::Error| e.to_string();
        // Caiu antes da cópia: é o que `queda.rs` confere.
        if f.blocos.is_empty() {
            return Ok(());
        }
        let (db, _) = abre_em(m.env(), Path::new(DIR)).map_err(e)?;
        for b in &f.blocos {
            confere(&db, b)?;
        }
        // Uma pasta vazia é a de uma cópia que nem começou.
        let comecou = m
            .disk
            .files()
            .iter()
            .any(|(p, _)| p.starts_with(COPIA) && p.file_name().is_some_and(|n| n != "LOCK"));
        let aberta = comecou.then(|| abre_em(m.env(), Path::new(COPIA)));
        match aberta {
            None if f.copia.is_some() => return Err("a cópia confirmada sumiu".into()),
            Some(Ok((_, r))) if r.created => {
                return Err("criou um banco por cima de uma cópia".into());
            }
            Some(Ok((c, r))) => {
                if !r.storage.damaged.is_empty() || !r.missing_keys.is_empty() {
                    return Err(format!("a cópia abriu faltando coisa: {r:?}"));
                }
                // Ninguém gravou depois dela.
                if blocos(&c) != blocos(&db) {
                    return Err("a cópia abriu com outros blocos".into());
                }
                for b in blocos(&c) {
                    confere(&c, &b)?;
                }
                return sem_problemas(&c);
            }
            Some(Err(x)) if f.copia.is_some() => return Err(format!("a confirmada: {x}")),
            _ => {}
        }
        let feita = db.backup(Path::new(COPIA)).map_err(e)?;
        let (c, _) = abre_em(m.env(), Path::new(COPIA)).map_err(e)?;
        if c.snapshot().lsn() != feita.lsn || blocos(&c) != blocos(&db) {
            return Err("a segunda cópia não é o banco".into());
        }
        sem_problemas(&c)
    }
    for (faults, short_io) in [
        (vec![Fault::Crash], 0.0),
        (vec![Fault::Error, Fault::Full], 0.2),
    ] {
        let p = CrashPlan {
            faults,
            short_io,
            variants: 2,
            ..CrashPlan::default()
        };
        let r = crash_everywhere(&p, trabalho, cobra_queda).unwrap_or_else(|e| panic!("{e}"));
        eprintln!("{r:?}");
        assert!(r.ops > 200, "{r:?}");
    }
}

/// No disco de verdade: gravam, apagam e compactam enquanto se copia, sem parar.
#[test]
fn jepa_0008_r14_copiar_enquanto_gravam_apagam_e_compactam() {
    let pasta = tempfile::tempdir().unwrap();
    let opcoes = || Options {
        background: true,
        ..opcoes()
    };
    let db = Engine::open(Env::os(), &pasta.path().join("banco"), opcoes())
        .unwrap()
        .0;
    let fim = AtomicBool::new(false);
    std::thread::scope(|s| {
        for n in 0..3 {
            let (db, fim) = (&db, &fim);
            s.spawn(move || {
                for v in 0.. {
                    if fim.load(Relaxed) {
                        break;
                    }
                    let x = trilha(db, &format!("{n}/{v}"), v % 2 == 0).unwrap();
                    for r in 0..5 {
                        grava(db, &x, r * 4..r * 4 + 4).unwrap();
                    }
                    if v % 3 != 0 {
                        db.erase(x.t, &quem()).unwrap();
                    }
                }
            });
        }
        s.spawn(|| {
            while !fim.load(Relaxed) {
                db.compact(0.2).unwrap();
            }
        });
        let feito = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for vez in 0..8 {
                let antes = db.snapshot();
                let to = pasta.path().join(format!("copia {vez}"));
                let feita = db.backup(&to).unwrap();
                assert!(feita.damaged.is_empty() && feita.lsn >= antes.lsn());
                let copia = Engine::open(Env::os(), &to, opcoes()).unwrap().0;
                sem_problemas(&copia).unwrap();
                let la = copia.snapshot();
                assert_eq!(la.lsn(), feita.lsn);
                // Tudo o que estava confirmado antes de começar, e não foi apagado.
                for b in antes.blocks() {
                    let t = la.trajectory(b.block.trajectory).unwrap();
                    let k = TrackKey::of(&b.block);
                    assert!(t.erased || la.block_at(k, b.block.first_step).is_some());
                }
                for b in la.blocks() {
                    confere(&copia, &b.block).unwrap();
                }
            }
        }));
        fim.store(true, Relaxed);
        feito.unwrap();
    });
    sem_problemas(&db).unwrap();
}

/// Conferir enquanto gravam: os *checkpoints* antigos saem no meio da conferência, e
/// isso não é estrago.
#[test]
fn conferir_enquanto_gravam_nao_acusa_checkpoint_que_ja_saiu() {
    let pasta = tempfile::tempdir().unwrap();
    let opcoes = Options {
        checkpoint_every: 1,
        checkpoints_kept: 1,
        ..opcoes()
    };
    let db = Engine::open(Env::os(), pasta.path(), opcoes).unwrap().0;
    let x = trilha(&db, "a", true).unwrap();
    for r in 0..100 {
        grava(&db, &x, r * 2..r * 2 + 2).unwrap();
    }
    let fim = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            for r in 100.. {
                if fim.load(Relaxed) {
                    break;
                }
                grava(&db, &x, r * 2..r * 2 + 2).unwrap();
            }
        });
        let problemas: Vec<_> = (0..20)
            .flat_map(|_| db.verify().unwrap().problems)
            .collect();
        fim.store(true, Relaxed);
        assert_eq!(problemas, []);
    });
}
