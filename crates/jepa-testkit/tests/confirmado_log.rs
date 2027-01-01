//! O que o log respondeu "gravado" tem de estar lá, aconteça o que acontecer
//! depois. Cinco situações pedidas na revisão externa de 01/01/2027, no log.
//! As mesmas cinco, no banco inteiro, estão em `confirmado_motor.rs`.

use jepa_testkit::{Crash, Fault, Machine, Rng};
use jepa_types::{EventLog, Lsn, Result};
use jepa_wal::{Log, LogOptions, OpenReport};
use std::path::{Path, PathBuf};

const DIR: &str = "/log";
const SEEDS: u64 = 60;

fn open(m: &Machine) -> Result<(Log, OpenReport)> {
    let options = LogOptions {
        segment_max_bytes: 1 << 20,
    };
    Log::open(m.env(), Path::new(DIR), [9; 16], options)
}

fn body(seed: u64, i: u64) -> Vec<u8> {
    let mut r = Rng::new(seed ^ (i << 32) ^ 0x5eed);
    let mut v = vec![0; r.between(1, 900) as usize];
    r.fill(&mut v);
    v
}

/// Grava e confirma os registros `from..to`, um `fsync` para cada.
fn write(log: &Log, seed: u64, from: u64, to: u64) {
    for i in from..to {
        let l = log.append(1, &body(seed, i)).unwrap();
        assert_eq!(l, Lsn(i + 1));
        log.sync(l).unwrap();
    }
}

/// Quantos registros há, todos conferidos contra o que foi mandado.
fn read(log: &Log, seed: u64) -> Result<u64> {
    let mut n = 0;
    log.read_from(Lsn(1), &mut |r| {
        assert_eq!(
            r.payload,
            body(seed, n),
            "semente {seed}, registro {}",
            n + 1
        );
        n += 1;
        Ok(())
    })?;
    Ok(n)
}

fn segment(m: &Machine) -> (PathBuf, u64) {
    let all = m.disk.files();
    all.into_iter()
        .rfind(|(p, _)| {
            p.parent() == Some(Path::new(DIR)) && p.extension().is_some_and(|e| e == "jpl")
        })
        .expect("há um segmento")
}

fn mark() -> PathBuf {
    Path::new(DIR).join("durable.jpd")
}

/// 1. A energia cai logo depois da resposta: tudo volta, e nada a mais.
#[test]
fn queda_logo_depois_da_resposta() {
    for seed in 0..SEEDS {
        for crash in [Crash::Process, Crash::Power] {
            let m = Machine::new(seed);
            let n = 1 + seed % 7;
            write(&open(&m).unwrap().0, seed, 0, n);
            m.disk.reboot(crash);
            let (log, report) = open(&m).unwrap();
            assert_eq!(read(&log, seed).unwrap(), n, "semente {seed}, {crash:?}");
            assert!(report.tail_cut.is_none(), "{report:?}");
        }
    }
}

/// Estraga o último registro confirmado, byte a byte, e cobra que ninguém o perca
/// em silêncio: ou o log não abre, ou, se a marca também se estragou, diz depois
/// de que LSN não garante nada. `before` prepara o disco entre a confirmação e o
/// estrago. Devolve quantas vezes o log abriu com esse aviso.
fn last_record_damaged(
    before: impl Fn(&Machine),
    damage_mark: impl Fn(&Machine),
) -> std::result::Result<u64, String> {
    let mut warned = 0;
    for seed in 0..SEEDS {
        let m = Machine::new(seed);
        let (log, _) = open(&m).unwrap();
        write(&log, seed, 0, 5);
        let start = segment(&m).1;
        write(&log, seed, 5, 6);
        drop(log);
        before(&m);
        let (path, end) = segment(&m);
        let at = start + Rng::new(seed).below(end - start);
        m.disk.flip_bit(&path, at, (seed % 8) as u8).unwrap();
        damage_mark(&m);
        match open(&m) {
            // Recusar é a resposta certa: alguém precisa saber.
            Err(e) => assert!(
                matches!(e.code(), "JEPA_E_CORRUPT" | "JEPA_E_FORMAT"),
                "{e}"
            ),
            Ok((log, report)) => {
                let left = read(&log, seed);
                if left
                    .as_ref()
                    .is_ok_and(|n| report.unproven_after == Some(Lsn(*n)))
                {
                    warned += 1;
                } else if left.as_ref().is_ok_and(|n| *n < 6) {
                    return Err(format!(
                        "semente {seed}, byte {} do registro 6: o log abriu com {left:?} dos 6 confirmados, cortando {:?}",
                        at - start,
                        report.tail_cut.map(|c| (c.bytes, c.why)),
                    ));
                }
            }
        }
    }
    Ok(warned)
}

/// 2. O último registro confirmado se estraga, sem falta de energia.
#[test]
fn ultimo_confirmado_estragado() {
    assert_eq!(last_record_damaged(|_| {}, |_| {}), Ok(0));
    let died = |m: &Machine| m.disk.reboot(Crash::Process);
    assert_eq!(last_record_damaged(died, |_| {}), Ok(0));
}

/// 2b. O mesmo, e a energia falta logo depois da resposta. A marca já está no
/// disco, porque vai antes da resposta: recusa sempre, sem dúvida nenhuma.
#[test]
fn ultimo_confirmado_estragado_e_falta_de_energia() {
    let power = |m: &Machine| m.disk.reboot(Crash::Power);
    assert_eq!(last_record_damaged(power, |_| {}), Ok(0));
}

/// 3. O `fsync` falha e o processo morre em seguida. O que já estava confirmado
///    fica; o que a reabertura mostrar resiste à próxima falta de energia.
#[test]
fn fsync_que_falha_e_morte_do_processo() {
    for seed in 0..SEEDS {
        let m = Machine::new(seed);
        let (log, _) = open(&m).unwrap();
        write(&log, seed, 0, 3);
        log.append(1, &body(seed, 3)).unwrap();
        // O `fsync` é a primeira operação de disco do `sync`.
        m.disk.plan(1, Fault::Error);
        log.sync(Lsn(4)).unwrap_err();
        log.sync(Lsn(4))
            .expect_err("depois de um fsync que falhou, o log não confirma mais nada");
        assert_eq!(log.durable(), Lsn(3));
        drop(log);
        m.disk.reboot(Crash::Process);
        let shown = read(&open(&m).unwrap().0, seed).unwrap();
        assert!((3..=4).contains(&shown));
        m.disk.reboot(Crash::Power);
        assert_eq!(
            read(&open(&m).unwrap().0, seed).unwrap(),
            shown,
            "semente {seed}"
        );
    }
}

/// 4. Falta energia, o banco reabre, e falta energia de novo, várias vezes, com e
///    sem escrita no meio.
#[test]
fn reabrir_e_faltar_energia_de_novo() {
    for seed in 0..SEEDS {
        let m = Machine::new(seed);
        let mut n = 0;
        for round in 0..6 {
            let (log, _) = open(&m).unwrap();
            assert_eq!(
                read(&log, seed).unwrap(),
                n,
                "semente {seed}, volta {round}"
            );
            if (seed + round) % 3 != 0 {
                write(&log, seed, n, n + 2);
                n += 2;
            }
            drop(log);
            m.disk.reboot(Crash::Power);
        }
    }
}

/// 5. A marca de durabilidade e o último registro se estragam juntos.
///
/// Não há como distinguir de uma queda no meio da escrita dos dois. Onde o log
/// não recusa, ele avisa.
#[test]
fn marca_e_ultimo_registro_estragados_juntos() {
    let size = |m: &Machine| m.disk.peek(&mark()).expect("a marca existe").len() as u64;
    let mut warned = 0;
    warned += last_record_damaged(
        |_| {},
        |m| {
            m.disk
                .flip_bit(&mark(), m.seed % size(m), (m.seed % 8) as u8)
                .unwrap()
        },
    )
    .unwrap();
    warned += last_record_damaged(
        |_| {},
        |m| m.disk.zero(&mark(), 0, size(m) as usize).unwrap(),
    )
    .unwrap();
    warned += last_record_damaged(
        |_| {},
        |m| m.disk.truncate(&mark(), m.seed % size(m)).unwrap(),
    )
    .unwrap();
    warned += last_record_damaged(
        |_| {},
        |m| {
            m.env().fs.remove_file(&mark()).unwrap();
        },
    )
    .unwrap();
    assert!(warned > 0, "nenhum caso chegou ao aviso");
}
