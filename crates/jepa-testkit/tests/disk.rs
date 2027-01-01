//! O disco simulado tem de se portar como o de verdade quando nada falha, e tem
//! de perder só o que não foi garantido quando falha.

use jepa_testkit::{crash_everywhere, Crash, CrashPlan, Fault, Faults, Machine, Rng};
use jepa_types::io::{File, Fs, OpenMode, OsFs};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

fn p(s: &str) -> PathBuf {
    PathBuf::from(s)
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("jepa-testkit-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Faz as mesmas operações sorteadas num disco de verdade e no simulado, e
/// compara cada resposta.
#[test]
fn sem_falhas_responde_igual_ao_sistema() {
    let tmp = TempDir::new("igual");
    for seed in 0..60 {
        let root = tmp.0.join(seed.to_string());
        std::fs::create_dir_all(&root).unwrap();
        let m = Machine::new(seed);
        m.disk.create_dir_all(Path::new("/r")).unwrap();
        let mut r = Rng::new(seed ^ 0xabc);
        let names = ["a", "b", "c", "d/a", "d/b", "d/e/a"];
        let mut open: Vec<(Box<dyn File>, Box<dyn File>)> = Vec::new();
        for _ in 0..300 {
            let n = *r.pick(&names).unwrap();
            let (real, sim) = (root.join(n), p("/r").join(n));
            let kind = |e: std::io::Error| e.kind();
            match r.below(10) {
                0 | 1 => {
                    let mode = *r
                        .pick(&[
                            OpenMode::Read,
                            OpenMode::ReadWrite,
                            OpenMode::Create,
                            OpenMode::CreateNew,
                        ])
                        .unwrap();
                    match (OsFs.open(&real, mode), m.disk.open(&sim, mode)) {
                        (Ok(a), Ok(b)) => open.push((a, b)),
                        (a, b) => assert_eq!(
                            a.map(|_| ()).map_err(kind),
                            b.map(|_| ()).map_err(kind),
                            "{n} {mode:?}"
                        ),
                    }
                }
                2 => {
                    let d = *r.pick(&["d", "d/e"]).unwrap();
                    OsFs.create_dir_all(&root.join(d)).unwrap();
                    m.disk.create_dir_all(&p("/r").join(d)).unwrap();
                }
                3 => {
                    let to = *r.pick(&names).unwrap();
                    let a = OsFs.rename(&real, &root.join(to));
                    let b = m.disk.rename(&sim, &p("/r").join(to));
                    assert_eq!(a.map_err(kind), b.map_err(kind), "renomear {n} para {to}");
                }
                4 => assert_eq!(
                    OsFs.remove_file(&real).map_err(kind),
                    m.disk.remove_file(&sim).map_err(kind),
                    "apagar {n}"
                ),
                5 => assert_eq!(OsFs.exists(&real).unwrap(), m.disk.exists(&sim).unwrap()),
                _ if open.is_empty() => {}
                k => {
                    let i = r.index(open.len());
                    let (a, b) = &open[i];
                    let pos = r.below(3000);
                    if k == 6 {
                        let len = r.below(4000);
                        assert_eq!(a.set_len(len).is_ok(), b.set_len(len).is_ok());
                    } else if k == 7 {
                        let mut d = vec![0u8; r.index(2000)];
                        r.fill(&mut d);
                        assert_eq!(
                            a.write_all_at(pos, &d).is_ok(),
                            b.write_all_at(pos, &d).is_ok()
                        );
                    } else {
                        let size = r.index(3000);
                        let (mut x, mut y) = (vec![1u8; size], vec![1u8; size]);
                        assert_eq!(
                            a.read_at(pos, &mut x).unwrap(),
                            b.read_at(pos, &mut y).unwrap()
                        );
                        assert_eq!(x, y);
                    }
                    assert_eq!(a.len().unwrap(), b.len().unwrap());
                }
            }
        }
        // No fim, as duas árvores são a mesma.
        for (path, size) in m.disk.files() {
            let real = root.join(path.strip_prefix("/r").unwrap());
            let data = std::fs::read(&real).unwrap();
            assert_eq!(data.len() as u64, size);
            assert_eq!(Some(data), m.disk.peek(&path));
        }
    }
}

#[test]
fn queda_de_energia_so_perde_o_que_nao_foi_garantido() {
    let (mut lost, mut kept, mut torn) = (0, 0, 0);
    for seed in 0..400 {
        let m = Machine::new(seed);
        let f = m.disk.open(&p("/a"), OpenMode::Create).unwrap();
        f.write_all_at(0, &[1; 3000]).unwrap();
        f.sync().unwrap();
        m.disk.sync_dir(&p("/")).unwrap();
        f.write_all_at(3000, &[2; 9000]).unwrap();
        m.disk.power_off();
        assert!(f.write_at(0, &[9]).is_err(), "desligada não escreve");
        m.disk.reboot(Crash::Power);
        assert!(
            f.len().is_err(),
            "o que estava aberto não serve depois de religar"
        );

        let d = m.disk.peek(&p("/a")).unwrap();
        assert_eq!(
            d[..3000],
            [1; 3000],
            "o garantido está inteiro, semente {seed}"
        );
        let rest = &d[3000..];
        assert!(
            rest.iter().all(|b| *b == 2 || *b == 0),
            "nada que ninguém escreveu"
        );
        match rest.iter().filter(|b| **b == 2).count() {
            0 => lost += 1,
            9000 => kept += 1,
            _ => torn += 1,
        }
    }
    assert!(
        lost > 20 && kept > 20 && torn > 20,
        "perdeu {lost}, guardou {kept}, rasgou {torn}"
    );
}

#[test]
fn nome_so_fica_depois_do_sync_da_pasta() {
    let survives = |sync_dir: bool| {
        (0..200)
            .filter(|seed| {
                let m = Machine::new(*seed);
                let f = m.disk.open(&p("/novo"), OpenMode::CreateNew).unwrap();
                f.write_all_at(0, b"x").unwrap();
                if sync_dir {
                    f.sync().unwrap();
                    m.disk.sync_dir(&p("/")).unwrap();
                }
                m.disk.reboot(Crash::Power);
                m.disk.peek(&p("/novo")).as_deref() == Some(b"x")
            })
            .count()
    };
    assert_eq!(survives(true), 200);
    assert!((20..180).contains(&survives(false)));
}

#[test]
fn renomear_e_atomico_na_queda() {
    let (mut old, mut new) = (0, 0);
    for seed in 0..300 {
        let m = Machine::new(seed);
        for (name, data) in [("/a", b"velho"), ("/a.tmp", b"novo!")] {
            let f = m.disk.open(&p(name), OpenMode::Create).unwrap();
            f.write_all_at(0, data).unwrap();
            f.sync().unwrap();
        }
        m.disk.sync_dir(&p("/")).unwrap();
        m.disk.rename(&p("/a.tmp"), &p("/a")).unwrap();
        m.disk.reboot(Crash::Power);
        match m.disk.peek(&p("/a")).as_deref() {
            Some(b"velho") => {
                old += 1;
                assert!(m.disk.peek(&p("/a.tmp")).is_some());
            }
            Some(b"novo!") => {
                new += 1;
                assert!(m.disk.peek(&p("/a.tmp")).is_none());
            }
            x => panic!("semente {seed}: {x:?}"),
        }
    }
    assert!(old > 50 && new > 50, "velho {old}, novo {new}");
}

#[test]
fn queda_do_processo_nao_perde_o_que_foi_escrito() {
    let m = Machine::new(3);
    let f = m.disk.open(&p("/a"), OpenMode::Create).unwrap();
    f.write_all_at(0, b"sem sync").unwrap();
    m.disk.reboot(Crash::Process);
    assert_eq!(m.disk.peek(&p("/a")).unwrap(), b"sem sync");
    // Continua sem garantia: quem reabre e mostra isto sem sincronizar antes pode
    // perdê-lo se faltar energia em seguida.
    let gone = (0..100).filter(|seed| {
        let m = Machine::new(*seed);
        let f = m.disk.open(&p("/a"), OpenMode::Create).unwrap();
        f.write_all_at(0, b"sem sync").unwrap();
        m.disk.reboot(Crash::Process);
        m.disk.reboot(Crash::Power);
        m.disk.peek(&p("/a")).is_none_or(|d| d != b"sem sync")
    });
    assert!(gone.count() > 30);
}

/// Como no Linux: o `sync` que falhou esquece o que faltava, e o seguinte diz que
/// sim. Quem repete o `sync` e confia perde dado.
#[test]
fn sync_que_falha_esquece() {
    let m = Machine::new(5);
    let f = m.disk.open(&p("/a"), OpenMode::Create).unwrap();
    f.sync().unwrap();
    m.disk.sync_dir(&p("/")).unwrap();
    f.write_all_at(0, b"abc").unwrap();
    m.disk.plan(1, Fault::Error);
    assert!(f.sync().is_err());
    assert!(f.sync().is_ok(), "o segundo mente");
    m.disk.reboot(Crash::Power);
    assert_eq!(m.disk.peek(&p("/a")).unwrap(), b"");
}

#[test]
fn disco_cheio_escrita_curta_e_erro_marcado() {
    let m = Machine::new(6);
    let f = m.disk.open(&p("/a"), OpenMode::Create).unwrap();
    m.disk.set_faults(Faults {
        capacity: Some(10),
        ..Faults::default()
    });
    assert_eq!(f.write_at(0, &[1; 16]).unwrap(), 10, "escreve o que cabe");
    assert_eq!(
        f.write_at(10, &[1]).unwrap_err().kind(),
        ErrorKind::StorageFull
    );
    assert_eq!(
        f.write_at(0, &[2; 5]).unwrap(),
        5,
        "por cima do que existe sempre cabe"
    );

    m.disk.heal();
    m.disk.set_faults(Faults {
        short_io: 1.0,
        ..Faults::default()
    });
    let short = (0..50)
        .filter(|_| f.write_at(0, &[3; 100]).unwrap() < 100)
        .count();
    assert!(short > 40);
    f.write_all_at(0, &[4; 100]).unwrap();
    let mut b = [0; 100];
    f.read_exact_at(0, &mut b).unwrap();
    assert_eq!(b, [4; 100], "os métodos que completam, completam");

    m.disk.heal();
    m.disk.plan(2, Fault::Full);
    f.write_all_at(0, &[1; 4]).unwrap();
    f.write_all_at(0, &[1; 4]).unwrap();
    assert!(f.write_all_at(100, &[1; 4]).is_err());
    m.disk.heal();
    f.write_all_at(100, &[1; 4]).unwrap();
}

#[test]
fn estragos_atingem_o_que_estava_garantido() {
    let m = Machine::new(8);
    let f = m.disk.open(&p("/a"), OpenMode::Create).unwrap();
    f.write_all_at(0, &[0xff; 2000]).unwrap();
    f.sync().unwrap();
    m.disk.sync_dir(&p("/")).unwrap();
    m.disk.flip_bit(&p("/a"), 7, 0).unwrap();
    m.disk.zero(&p("/a"), 1000, 100).unwrap();
    m.disk.reboot(Crash::Power);
    let d = m.disk.peek(&p("/a")).unwrap();
    assert_eq!(d[7], 0xfe);
    assert_eq!(d[1000..1100], [0; 100]);
    assert_eq!(d.iter().filter(|b| **b != 0xff).count(), 101);
    assert!(m.disk.flip_bit(&p("/a"), 2000, 0).is_err());
    assert!(m.disk.rot(|q| q == Path::new("/outro")).is_none());
    let r = m.disk.rot(|_| true).unwrap();
    assert_ne!(m.disk.peek(&p("/a")).unwrap(), d, "{r:?}");
}

#[test]
fn a_mesma_semente_conta_a_mesma_historia() {
    let run = |seed| {
        let m = Machine::new(seed);
        m.disk.set_faults(Faults {
            short_io: 0.3,
            write_error: 0.1,
            sync_error: 0.1,
            ..Faults::default()
        });
        let f = m.disk.open(&p("/a"), OpenMode::Create).unwrap();
        for i in 0..200u64 {
            let _ = f.write_at(i * 10, &[i as u8; 64]);
            if i % 7 == 0 {
                let _ = f.sync();
            }
        }
        m.disk.reboot(Crash::Power);
        (m.disk.trace(), m.disk.peek(&p("/a")))
    };
    assert_eq!(run(1), run(1));
    assert_ne!(run(1), run(2));
}

/// Um registro de eventos mínimo: um byte por evento. `careful` faz o que se deve;
/// sem ele, confirma antes do `sync`.
fn tiny_log(m: &Machine, careful: bool) -> u8 {
    let Ok(f) = m.disk.open(&p("/log"), OpenMode::Create) else {
        return 0;
    };
    if m.disk.sync_dir(&p("/")).is_err() {
        return 0;
    }
    let mut ok = 0;
    for i in 1..=6u8 {
        if f.write_all_at(u64::from(i - 1), &[i]).is_err() || (careful && f.sync().is_err()) {
            break;
        }
        ok = i;
    }
    ok
}

fn tiny_check(m: &Machine, confirmed: &u8) -> Result<(), String> {
    let d = m.disk.peek(&p("/log")).unwrap_or_default();
    (1..=*confirmed)
        .all(|i| d.get(usize::from(i) - 1) == Some(&i))
        .then_some(())
        .ok_or_else(|| format!("confirmou {confirmed} e sobrou {d:?}"))
}

/// O próprio teste de queda precisa achar o defeito quando ele existe. Um teste que
/// só passa não prova nada.
#[test]
fn a_varredura_acha_quem_confirma_cedo_demais() {
    let plan = CrashPlan {
        faults: vec![Fault::Crash, Fault::Error, Fault::Full],
        ..CrashPlan::default()
    };
    let r = crash_everywhere(&plan, |m| tiny_log(m, true), tiny_check).unwrap();
    assert_eq!(r.ops, 14, "criar, sync_dir e seis vezes escrever e sync");
    assert_eq!(r.crashes, 14 * 3 * 2 * 4);

    let e = crash_everywhere(&plan, |m| tiny_log(m, false), tiny_check).unwrap_err();
    assert!(e.message.contains("confirmou"), "{e}");
    // Sem conferir de novo depois, a queda só do processo não mostra este defeito.
    let only_process = CrashPlan {
        crashes: vec![Crash::Process],
        crash_in_recovery: false,
        ..plan
    };
    crash_everywhere(&only_process, |m| tiny_log(m, false), tiny_check).unwrap();
}

#[test]
fn trava_e_de_um_so_e_cai_com_a_maquina() {
    let m = Machine::new(1);
    let a = m.disk.open(&p("/t"), OpenMode::Create).unwrap();
    let b = m.disk.open(&p("/t"), OpenMode::ReadWrite).unwrap();
    assert!(a.try_lock().unwrap());
    assert!(!b.try_lock().unwrap());
    drop(a);
    assert!(b.try_lock().unwrap());
    m.disk.reboot(Crash::Process);
    let c = m.disk.open(&p("/t"), OpenMode::ReadWrite).unwrap();
    assert!(c.try_lock().unwrap());
}

/// `Env::publish` é usado para o *checkpoint*: numa queda em qualquer ponto vale o
/// arquivo antigo ou o novo, inteiro.
#[test]
fn publicar_um_arquivo_troca_de_uma_vez() {
    let plan = CrashPlan {
        faults: vec![Fault::Crash, Fault::Error, Fault::Full],
        variants: 16,
        ..CrashPlan::default()
    };
    let path = p("/x/ck");
    crash_everywhere(
        &plan,
        |m| {
            let env = m.env();
            if env.fs.create_dir_all(&p("/x")).is_err() || env.fs.sync_dir(&p("/")).is_err() {
                return 0;
            }
            (1..=3u8)
                .take_while(|i| env.publish(&path, &[*i; 9000]).is_ok())
                .last()
                .unwrap_or(0)
        },
        |m, confirmed| match m.disk.peek(&path) {
            None if *confirmed == 0 => Ok(()),
            Some(d)
                if d.len() == 9000
                    && d.iter().all(|b| *b == d[0])
                    && (*confirmed..=confirmed + 1).contains(&d[0]) =>
            {
                Ok(())
            }
            d => Err(format!(
                "confirmou {confirmed} e achou {:?}",
                d.map(|d| (d.len(), d.first().copied()))
            )),
        },
    )
    .unwrap();
}
