//! Queda, erro e disco cheio em **cada** operação de disco do banco inteiro. O que
//! foi confirmado volta; o que não foi não aparece pela metade; e o banco sempre
//! reabre e continua gravando.

mod comum;

use comum::*;
use jepa_engine::{Committed, Engine, NewBlock};
use jepa_testkit::{crash_everywhere, Crash, CrashPlan, Fault, Machine};
use jepa_types::{BlockAddr, BlockRef, Result};
use std::path::Path;

/// O que o trabalho recebeu como certo.
#[derive(Debug, Default)]
struct Feito {
    blocos: Vec<Committed>,
    trilhas: Vec<Trilha>,
    /// Pediu para apagar, com ou sem resposta.
    pediu_apagar: Option<Trilha>,
    apagou: bool,
    /// Blocos que a compactação mudou de lugar.
    mudados: u64,
}

/// Uma vida curta com tudo: trajetória em claro e cifrada, grupo com um bloco
/// errado no meio, troca de segmento e de shard, *checkpoint*, exclusão, coleta,
/// fechamento e reabertura. Segue depois de um erro, como um cliente teimoso.
fn trabalho(m: &Machine) -> Feito {
    let mut f = Feito::default();
    for vida in 0..2u32 {
        let Ok(db) = abre(m.env()) else { continue };
        let mut minhas: Vec<Trilha> = Vec::new();
        for (nome, clara) in [("a", true), ("b", false), ("c", false)] {
            if f.pediu_apagar.is_some() && nome == "c" {
                continue;
            }
            if let Ok(x) = trilha(&db, nome, clara) {
                f.trilhas.retain(|y| y.t != x.t);
                f.trilhas.push(x);
                minhas.push(x);
            }
        }
        for _ in 0..3 {
            // Cada um continua de onde o banco diz que parou.
            let s = db.snapshot();
            let mut grupo = Vec::new();
            for x in &minhas {
                let de = s.trajectory(x.t).map_or(0, |t| t.next_step);
                let Ok(block) = bloco(&db, x, de..de + 4) else {
                    continue;
                };
                // Um escritor antigo no meio do grupo: só ele é recusado.
                grupo.push(NewBlock {
                    block: block.clone(),
                    writer_token: x.token + 9,
                });
                grupo.push(NewBlock {
                    block,
                    writer_token: x.token,
                });
            }
            for (i, r) in db.commit(grupo).into_iter().enumerate() {
                if let Ok(c) = r {
                    assert!(i % 2 == 1, "o escritor antigo gravou");
                    f.blocos.push(c);
                }
            }
        }
        if vida == 0 {
            if let Some(x) = minhas.iter().find(|x| x.t.0 == 3) {
                f.pediu_apagar = Some(*x);
                f.apagou = db.erase(x.t, &quem()).is_ok();
            }
            m.clock.advance_us(20_000_000);
            f.mudados += db.compact(0.1).map_or(0, |c| c.moved_blocks);
        }
        let _ = db.close();
    }
    f
}

fn cobra(m: &Machine, f: &Feito) -> std::result::Result<(), String> {
    let e = |e: jepa_types::Error| e.to_string();
    let (db, r) = Engine::open(m.env(), Path::new(DIR), opcoes()).map_err(e)?;
    if !r.storage.damaged.is_empty() || !r.missing_keys.is_empty() {
        return Err(format!("perdeu coisa confirmada: {r:?}"));
    }
    let s = db.snapshot();
    let apagada = f.pediu_apagar.map(|x| x.t);
    for c in &f.blocos {
        if Some(c.block.trajectory) == apagada {
            if f.apagou {
                match db.cipher(c.block.trajectory) {
                    Err(e) if e.code() == "JEPA_E_SHREDDED" => {}
                    outro => return Err(format!("a apagada ainda tem chave: {:?}", outro.is_ok())),
                }
                continue;
            }
            // Sem resposta, pode ter apagado ou não. Pela metade é que não.
            if s.trajectory(c.block.trajectory).is_some_and(|t| t.erased) {
                continue;
            }
        }
        let achado = s
            .block_at(jepa_catalog::TrackKey::of(&c.block), c.block.first_step)
            .ok_or_else(|| format!("sumiu {:?}", c.block))?;
        // A compactação pode ter mudado o lugar, e só ele.
        let no_lugar = BlockRef {
            addr: BlockAddr {
                shard: achado.block.addr.shard,
                offset: achado.block.addr.offset,
                ..c.block.addr
            },
            ..c.block
        };
        if (achado.block, achado.first_lsn) != (no_lugar, c.lsn) {
            return Err(format!("{c:?} virou {achado:?}"));
        }
        confere(&db, &achado.block)?;
    }
    sem_problemas(&db)?;

    // E o banco continua servindo, para quem já escrevia e para quem chega.
    for x in &f.trilhas {
        let t = s.trajectory(x.t).ok_or("sumiu uma trajetória")?;
        if !t.erased {
            let c = grava(
                &db,
                &Trilha {
                    token: t.writer_token,
                    ..*x
                },
                t.next_step..t.next_step + 2,
            );
            confere(&db, &c.map_err(e)?.block)?;
        }
    }
    let novo = (|| -> Result<Committed> { grava(&db, &trilha(&db, "nova", false)?, 0..3) })();
    // A segunda conferência acha a trajetória já começada.
    match novo {
        Ok(c) => confere(&db, &c.block)?,
        Err(jepa_types::Error::Conflict(_)) => {}
        Err(x) => return Err(x.to_string()),
    }
    sem_problemas(&db)
}

fn plano(faults: Vec<Fault>, short_io: f64, variants: u64) -> CrashPlan {
    CrashPlan {
        faults,
        short_io,
        variants,
        ..CrashPlan::default()
    }
}

#[test]
fn o_trabalho_sem_falha_faz_o_que_promete() {
    let m = Machine::new(1);
    let f = trabalho(&m);
    assert_eq!((f.blocos.len(), f.trilhas.len()), (15, 3));
    assert!(f.apagou && f.mudados >= 2, "{} mudados", f.mudados);
    cobra(&m, &f).unwrap();
}

#[test]
fn jepa_0008_r1_r10_queda_em_cada_operacao_do_banco() {
    let p = plano(vec![Fault::Crash], 0.0, 2);
    let r = crash_everywhere(&p, trabalho, cobra).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("{r:?}");
    assert!(r.ops > 200, "{r:?}");
}

#[test]
fn jepa_0008_r3_erro_e_disco_cheio_em_cada_operacao_do_banco() {
    let p = plano(vec![Fault::Error, Fault::Full], 0.2, 1);
    let r = crash_everywhere(&p, trabalho, cobra).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("{r:?}");
}

/// A chave da trajetória apagada não sobrevive em arquivo nenhum, nem com a queda
/// no meio da exclusão (JEPA-0008-R8).
#[test]
fn jepa_0008_r8_exclusao_interrompida_termina_ao_reabrir() {
    let mut no_meio = 0;
    for op in 1..40 {
        for como in [Crash::Process, Crash::Power] {
            let m = Machine::new(op);
            let db = abre(m.env()).unwrap();
            let x = trilha(&db, "pessoa", false).unwrap();
            let c = grava(&db, &x, 0..5).unwrap();
            m.disk.plan(op, Fault::Crash);
            let certo = db.erase(x.t, &quem()).is_ok();
            drop(db);
            m.disk.power_off();
            m.disk.reboot(como);
            m.disk.heal();
            let (db, r) = Engine::open(m.env(), Path::new(DIR), opcoes()).unwrap();
            no_meio += r.erasures_finished.len();
            let erased = db.snapshot().trajectory(x.t).unwrap().erased;
            assert!(erased || !certo, "respondeu que apagou, e voltou");
            assert_eq!(db.cipher(x.t).is_err(), erased);
            assert_eq!(confere(&db, &c.block).is_err(), erased);
            sem_problemas(&db).unwrap();
            db.erase(x.t, &quem()).unwrap();
            assert_eq!(codigo(db.cipher(x.t).map(|_| ())), "JEPA_E_SHREDDED");
        }
    }
    assert!(no_meio > 0, "nenhuma queda caiu entre o evento e a chave");
}

/// O processo morre com algo gravado e ainda não garantido; quem reabre mostra o que
/// achou; e só então falta a energia. O que foi mostrado tem de continuar lá.
#[test]
fn jepa_0008_r7_o_que_a_abertura_mostra_nao_some_depois() {
    let mut a_mais = 0;
    for op in 1..60 {
        let m = Machine::new(op);
        let db = abre(m.env()).unwrap();
        let x = trilha(&db, "a", false).unwrap();
        m.disk.plan(op, Fault::Crash);
        let certos = (0..4)
            .take_while(|k| grava(&db, &x, k * 4..k * 4 + 4).is_ok())
            .count();
        drop(db);
        m.disk.power_off();
        m.disk.reboot(Crash::Process);
        m.disk.heal();

        let db = abre(m.env()).unwrap();
        let mostrou = db.snapshot();
        let blocos: Vec<_> = mostrou.blocks().map(|b| b.block).collect();
        assert!(blocos.len() >= certos, "operação {op}");
        // Mostrou um bloco cuja resposta nunca saiu: é o caso que interessa.
        a_mais += blocos.len() - certos;
        drop((mostrou, db));
        m.disk.power_off();
        m.disk.reboot(Crash::Power);

        let db = abre(m.env()).unwrap();
        let depois = db.snapshot();
        for b in &blocos {
            let achado = depois.block_at(jepa_catalog::TrackKey::of(b), b.first_step);
            assert_eq!(achado.map(|e| e.block), Some(*b), "operação {op}");
            confere(&db, b).unwrap();
        }
    }
    assert!(a_mais > 0, "nenhuma queda deixou registro sem resposta");
}

/// O banco nasce numa pasta funda que ainda não existia, confirma, e falta energia
/// na mesma hora: nenhum nome, de pasta ou de arquivo, pode ter ficado só na memória.
#[test]
fn jepa_0008_r10_os_nomes_novos_sobrevivem_a_falta_de_energia() {
    let funda = Path::new("/dados/do/robô/que/ninguém/criou/banco");
    for semente in 0..20 {
        let m = Machine::new(semente);
        let db = Engine::open(m.env(), funda, opcoes()).unwrap().0;
        let x = trilha(&db, "a", false).unwrap();
        // Passa por shard, segmento e checkpoint novos, todos com nome novo.
        let feitos: Vec<_> = (0..6)
            .map(|k| grava(&db, &x, k * 4..k * 4 + 4).unwrap())
            .collect();
        m.disk.power_off();
        drop(db);
        m.disk.reboot(Crash::Power);
        let (db, r) = Engine::open(m.env(), funda, opcoes()).unwrap();
        assert!(
            !r.created,
            "semente {semente}: o banco sumiu, e nasceu outro"
        );
        for c in &feitos {
            confere(&db, &c.block).unwrap();
        }
        sem_problemas(&db).unwrap();
    }
}
