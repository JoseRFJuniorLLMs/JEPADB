//! Queda, erro e disco cheio em cada operação de disco. O que foi confirmado
//! volta inteiro; o que não foi não atrapalha.

mod comum;

use comum::*;
use jepa_storage::BlockRef;
use jepa_testkit::{crash_everywhere, Crash, CrashPlan, Fault, Faults, Machine};
use std::collections::HashSet;

/// O log como ficou, com o que aconteceu no meio.
#[derive(Debug, Default)]
struct Feito {
    log: Vec<BlockRef>,
}

/// Cinco grupos, com trocas de shard, uma desistência e uma compactação. Para no
/// primeiro erro, como o motor faria, e devolve só o que chegou ao log.
fn trabalho(m: &Machine) -> Feito {
    let mut f = Feito::default();
    let _ = (|| -> jepa_types::Result<()> {
        let s = abre(m.env())?;
        s.recover([])?;
        let mut w = s.writer()?;
        for g in 0..5u32 {
            f.log.extend(grupo(&mut w, g * 3..g * 3 + 3)?);
            if g == 2 {
                w.append(&bloco(90))?;
                w.rollback()?;
            }
        }
        // Compacta os blocos pares: o evento troca os endereços de uma vez.
        let pares: Vec<usize> = (0..f.log.len()).filter(|i| i % 2 == 0).collect();
        let velhos: Vec<BlockRef> = pares.iter().map(|i| f.log[*i]).collect();
        for (i, a) in pares.into_iter().zip(copia(&s, &velhos)?) {
            f.log[i].addr = a;
        }
        w.close()?;
        m.clock.advance_us(20_000_000);
        s.collect(|| f.log.iter().map(|r| r.addr.shard).collect())?;
        Ok(())
    })();
    f
}

/// Reabre, cobra tudo o que está no log, e vê se o banco continua servindo.
fn cobra(m: &Machine, log: &[BlockRef]) -> Result<(), String> {
    let e = |e: jepa_types::Error| e.to_string();
    let s = abre(m.env()).map_err(e)?;
    let r = s.recover(log.to_vec()).map_err(e)?;
    if !r.damaged.is_empty() {
        return Err(format!(
            "disse que perdeu bloco confirmado: {:?}",
            r.damaged
        ));
    }
    if !r.pending.is_empty() && !m.disk.is_down() {
        return Err(format!("não selou: {:?}", r.pending));
    }
    confere(&s, log)?;
    sem_problemas(&s, log)?;
    let meus: HashSet<_> = log.iter().map(|r| r.addr.shard).collect();
    for i in meus.iter() {
        if s.footer(*i).map_err(e)?.is_none() {
            return Err(format!("o shard {i} ficou aberto"));
        }
    }
    s.collect(|| meus.clone()).map_err(e)?;
    if s.shards().map_err(e)?.len() != meus.len() {
        return Err("sobrou arquivo sem dono".into());
    }
    let mut w = s.writer().map_err(e)?;
    let mut mais = log.to_vec();
    mais.extend(grupo(&mut w, 50..54).map_err(e)?);
    confere(&s, &mais)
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
fn jepa_0001_r1_queda_em_cada_operacao_nao_perde_confirmado() {
    let p = plano(vec![Fault::Crash], 0.0, 6);
    let r = crash_everywhere(&p, trabalho, |m, f| cobra(m, &f.log)).unwrap();
    assert!(r.ops > 60 && r.crashes > 700, "{r:?}");
}

#[test]
fn jepa_0008_r5_erro_e_disco_cheio_em_cada_operacao() {
    let p = plano(vec![Fault::Error, Fault::Full], 0.3, 3);
    let r = crash_everywhere(&p, trabalho, |m, f| cobra(m, &f.log)).unwrap();
    assert!(r.crashes > 700, "{r:?}");
}

/// A queda veio entre o bloco no disco e o evento no log: o último grupo não
/// existe, e a abertura corta os bytes dele sem levar os outros.
#[test]
fn jepa_0011_r3_bloco_sem_evento_nao_existe() {
    let p = plano(vec![Fault::Crash], 0.1, 3);
    crash_everywhere(&p, trabalho, |m, f| {
        // Sem a compactação, o log é prefixo de si mesmo um grupo antes.
        let ate = f.log.len().saturating_sub(3);
        if f.log.len() == 15 {
            return Ok(());
        }
        cobra(m, &f.log[..ate])
    })
    .unwrap();
}

/// Compactar é o que se faz quando falta espaço. Se nem as cópias cabem, elas saem na
/// hora, e quem grava continua.
#[test]
fn jepa_0008_r5_copia_que_nao_cabe_nao_ocupa_o_disco() {
    let m = Machine::new(31);
    let s = abre(m.env()).unwrap();
    let mut w = s.writer().unwrap();
    let mut log = Vec::new();
    for g in 0..4u32 {
        log.extend(grupo(&mut w, g * 3..g * 3 + 3).unwrap());
    }
    let ocupado = || m.disk.files().iter().map(|(_, n)| n).sum::<u64>();
    let (antes, arquivos) = (ocupado(), s.shards().unwrap());
    m.disk.set_faults(Faults {
        capacity: Some(antes + 9_000),
        ..Faults::default()
    });
    assert_eq!(copia(&s, &log).unwrap_err().code(), "JEPA_E_DISK_FULL");
    assert_eq!((ocupado(), s.shards().unwrap()), (antes, arquivos));
    assert!(s.broken().is_none());
    log.extend(grupo(&mut w, 20..21).unwrap());
    confere(&s, &log).unwrap();
}

/// Com o disco cheio a escrita para com erro claro, a leitura continua, e com
/// espaço de novo volta a gravar sem reabrir.
#[test]
fn jepa_0008_r5_disco_cheio_recusa_e_depois_volta() {
    for cabem in (30_000..140_000).step_by(3_700) {
        let m = Machine::new(cabem);
        let s = abre(m.env()).unwrap();
        let mut w = s.writer().unwrap();
        m.disk.set_faults(Faults {
            capacity: Some(cabem),
            ..Faults::default()
        });
        let mut log: Vec<BlockRef> = Vec::new();
        let mut recusas = 0;
        for g in 0..30u32 {
            match grupo(&mut w, g * 3..g * 3 + 3) {
                Ok(r) => log.extend(r),
                Err(e) => {
                    assert_eq!(e.code(), "JEPA_E_DISK_FULL", "{e}");
                    recusas += 1;
                    w.rollback().unwrap();
                }
            }
            confere(&s, &log).unwrap();
        }
        assert!(recusas > 0 && !log.is_empty(), "{cabem}: {recusas} recusas");
        assert_eq!(s.broken(), None);
        m.disk.heal();
        log.extend(grupo(&mut w, 90..96).unwrap());
        sem_problemas(&s, &log).unwrap();
        drop((w, s));
        m.disk.reboot(Crash::Power);
        cobra(&m, &log).unwrap();
    }
}

/// A escrita que não coube sai do arquivo na hora, sem esperar a desistência, e o
/// grupo continua com os blocos que entraram.
#[test]
fn jepa_0008_r5_escrita_pela_metade_sai_do_arquivo() {
    let mut pedacos = 0;
    for sobra in (0..12_000).step_by(700) {
        let m = Machine::new(sobra);
        let s = abre(m.env()).unwrap();
        let mut w = s.writer().unwrap();
        let bytes = || s.shards().unwrap().iter().map(|i| i.bytes).sum::<u64>();
        // Os dois vão para o mesmo shard; o 11 é dos grandes.
        w.append(&bloco(5)).unwrap();
        let antes = bytes();
        m.disk.set_faults(Faults {
            capacity: Some(antes + sobra),
            short_io: 0.5,
            ..Faults::default()
        });
        match w.append(&bloco(11)) {
            Ok(()) => continue,
            Err(e) => assert_eq!(e.code(), "JEPA_E_DISK_FULL", "{e}"),
        }
        assert_eq!(bytes(), antes, "sobrou pedaço com {sobra} bytes livres");
        pedacos += 1;
        m.disk.heal();
        let a = w.sync().unwrap();
        assert_eq!(a.len(), 1);
        confere(&s, &[bloco(5).block_ref(a[0])]).unwrap();
    }
    assert!(pedacos > 10, "{pedacos}");
}

/// Abrir com o disco cheio não pode impedir a leitura.
#[test]
fn jepa_0008_r3_disco_cheio_na_abertura_ainda_deixa_ler() {
    let m = Machine::new(11);
    let log = {
        let s = abre(m.env()).unwrap();
        let mut w = s.writer().unwrap();
        let log = grupo(&mut w, 0..6).unwrap();
        w.append(&bloco(7)).unwrap();
        log
    };
    m.disk.reboot(Crash::Process);
    m.disk.set_faults(Faults {
        capacity: Some(0),
        ..Faults::default()
    });
    {
        let s = abre(m.env()).unwrap();
        let r = s.recover(log.clone()).unwrap();
        assert!(r.damaged.is_empty() && !r.pending.is_empty(), "{r:?}");
        confere(&s, &log).unwrap();
    }
    m.disk.heal();
    m.disk.reboot(Crash::Process);
    cobra(&m, &log).unwrap();
}

/// Depois de um `fsync` com erro o sistema pode dizer que sim sem ter gravado. A
/// escrita para, a leitura do que já valia continua, e reabrir resolve.
#[test]
fn jepa_0008_r4_fsync_com_erro_para_a_escrita_e_nao_a_leitura() {
    let m = Machine::new(12);
    let s = abre(m.env()).unwrap();
    let mut w = s.writer().unwrap();
    let log = grupo(&mut w, 0..6).unwrap();
    (6..9).for_each(|i| w.append(&bloco(i)).unwrap());
    m.disk.set_faults(Faults {
        sync_error: 1.0,
        ..Faults::default()
    });
    assert_eq!(w.sync().unwrap_err().code(), "JEPA_E_IO");
    m.disk.heal();
    assert_eq!(w.sync().unwrap_err().code(), "JEPA_E_READ_ONLY");
    assert_eq!(w.append(&bloco(9)).unwrap_err().code(), "JEPA_E_READ_ONLY");
    assert!(s.broken().unwrap().contains("não se sabe"));
    confere(&s, &log).unwrap();
    drop((w, s));
    m.disk.reboot(Crash::Power);
    cobra(&m, &log).unwrap();
}
