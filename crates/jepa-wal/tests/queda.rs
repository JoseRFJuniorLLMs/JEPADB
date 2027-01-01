//! O log e as chaves contra uma máquina que falha em cada operação de disco.
//!
//! Duas propriedades opostas, cobradas juntas: uma queda **nunca** impede de
//! abrir nem leva o que foi confirmado, e um estrago no que foi confirmado
//! **nunca** passa em silêncio.

use jepa_testkit::{crash_everywhere, Crash, CrashPlan, Fault, Machine, Rng};
use jepa_types::{BlockCipher, EventLog, Lsn, TrajectoryId};
use jepa_wal::{KeyStore, Log, LogOptions, MasterKey};
use std::path::Path;

const ID: [u8; 16] = [5; 16];

fn open(m: &Machine, max: u64) -> jepa_types::Result<Log> {
    let opts = LogOptions {
        segment_max_bytes: max,
    };
    Ok(Log::open(m.env(), Path::new("/banco/dados/log"), ID, opts)?.0)
}

fn body(seed: u64, i: u64) -> Vec<u8> {
    let mut r = Rng::new(seed ^ (i << 20));
    let mut v = vec![0; r.between(0, 700) as usize];
    r.fill(&mut v);
    v
}

/// O que o trabalho mandou gravar, e até onde o log disse que estava no disco.
struct Feito {
    mandados: Vec<Vec<u8>>,
    confirmado: u64,
}

/// Registros em grupos de 1 a 3 por `fsync`, com troca de segmento no caminho.
fn trabalho(m: &Machine, grupos: u64) -> Feito {
    let mut f = Feito {
        mandados: Vec::new(),
        confirmado: 0,
    };
    let Ok(log) = open(m, 2000) else { return f };
    let mut r = Rng::new(m.seed);
    for _ in 0..grupos {
        let mut ultimo = Lsn(0);
        for _ in 0..r.between(1, 3) {
            let p = body(m.seed, f.mandados.len() as u64);
            match log.append(7, &p) {
                Ok(l) => {
                    ultimo = l;
                    f.mandados.push(p);
                    assert_eq!(l.0, f.mandados.len() as u64);
                }
                // Um erro não deixa nada para trás: o próximo pode dar certo.
                Err(_) if m.disk.is_down() => return f,
                Err(_) => {}
            }
        }
        m.clock.advance_us(r.between(1000, 900_000));
        if ultimo > Lsn(0) && log.sync(ultimo).is_ok() {
            f.confirmado = ultimo.0;
        }
    }
    f
}

fn confere(m: &Machine, f: &Feito) -> Result<(), String> {
    let log = open(m, 2000).map_err(|e| format!("não abriu: {e}"))?;
    let mut lidos = Vec::new();
    log.read_from(Lsn(1), &mut |r| {
        lidos.push(r.payload.to_vec());
        Ok(())
    })
    .map_err(|e| format!("não leu: {e}"))?;
    if (lidos.len() as u64) < f.confirmado {
        return Err(format!(
            "confirmou {} registros, sobraram {}",
            f.confirmado,
            lidos.len()
        ));
    }
    // O que a conferência anterior acrescentou vem depois do que foi mandado.
    for (i, (l, e)) in lidos.iter().zip(&f.mandados).enumerate() {
        if l != e && l != b"depois" {
            return Err(format!("o registro {} voltou diferente", i + 1));
        }
        if l != e && (i as u64) < f.confirmado {
            return Err(format!("o registro {} foi trocado", i + 1));
        }
    }
    log.verify().map_err(|e| format!("não confere: {e}"))?;
    let l = log
        .append(7, b"depois")
        .and_then(|l| log.sync(l).map(|()| l))
        .map_err(|e| format!("não grava depois de voltar: {e}"))?;
    if l.0 != lidos.len() as u64 + 1 {
        return Err(format!("deu o LSN {l} depois de {} registros", lidos.len()));
    }
    Ok(())
}

#[test]
fn jepa_0001_r1_queda_em_cada_operacao_do_log() {
    let plano = CrashPlan {
        faults: vec![Fault::Crash, Fault::Error, Fault::Full],
        ..Default::default()
    };
    let r = crash_everywhere(&plano, |m| trabalho(m, 14), confere).unwrap();
    assert!(r.crashes > 1000, "{r:?}");
}

#[test]
fn queda_com_escrita_e_leitura_pela_metade() {
    let plano = CrashPlan {
        seed: 100,
        variants: 6,
        short_io: 0.3,
        ..Default::default()
    };
    crash_everywhere(&plano, |m| trabalho(m, 8), confere).unwrap();
}

/// Um bit trocado no disco depois de confirmado: abrir recusa, ou a leitura
/// recusa. O único lugar em que um estrago pode passar é a marca de durabilidade,
/// que não guarda dado, e a quarentena.
#[test]
fn bit_trocado_no_confirmado_nunca_passa_em_silencio() {
    let mut vistos = 0;
    for seed in 0..400 {
        let m = Machine::new(seed);
        let f = trabalho(&m, 12);
        assert_eq!(f.confirmado, f.mandados.len() as u64);
        let dano = m
            .disk
            .rot(|p| p.extension().is_some_and(|e| e == "jpl"))
            .unwrap();
        let lido = open(&m, 2000).and_then(|log| {
            let mut n = 0;
            log.read_from(Lsn(1), &mut |r| {
                assert_eq!(r.payload, f.mandados[n], "semente {seed}: {dano:?}");
                n += 1;
                Ok(())
            })?;
            Ok(n)
        });
        match lido {
            Err(e) => {
                assert!(
                    matches!(e.code(), "JEPA_E_CORRUPT" | "JEPA_E_FORMAT"),
                    "{e}"
                );
                vistos += 1;
            }
            Ok(n) => panic!("semente {seed}: {dano:?} e leu {n} registros sem reclamar"),
        }
    }
    assert_eq!(vistos, 400);
}

fn chaves(m: &Machine) -> jepa_types::Result<KeyStore> {
    let mestra = m.seed.is_multiple_of(2).then(|| MasterKey::new([1; 32]));
    Ok(KeyStore::open(m.env(), Path::new("/chaves"), ID, mestra)?.0)
}

#[derive(Default)]
struct Chaves {
    /// Trajetória, texto cifrado com a chave dela.
    criadas: Vec<(u64, Vec<u8>)>,
    destruidas: Vec<u64>,
    /// A que estava sendo destruída quando parou: pode ter ido ou não.
    duvida: Option<u64>,
}

#[test]
fn queda_em_cada_operacao_das_chaves() {
    let trabalho = |m: &Machine| {
        let mut f = Chaves::default();
        let Ok(k) = chaves(m) else { return f };
        for lote in 0..4u64 {
            let ids: Vec<_> = (1..=3).map(|i| TrajectoryId(lote * 3 + i)).collect();
            if k.create(&ids).is_ok() {
                for t in ids {
                    let mut v = t.0.to_le_bytes().to_vec();
                    if let Ok(c) = k.cipher(t) {
                        c.seal(&[0; 12], b"", &mut v).unwrap();
                        f.criadas.push((t.0, v));
                    }
                }
            }
            let alvo = lote * 3 + 2;
            if f.criadas.iter().any(|(t, _)| *t == alvo) {
                if k.destroy(TrajectoryId(alvo)).is_ok() {
                    f.destruidas.push(alvo);
                } else if m.disk.is_down() {
                    f.duvida = Some(alvo);
                    return f;
                } else {
                    f.criadas.retain(|(t, _)| *t != alvo);
                }
            }
        }
        f
    };
    let confere = |m: &Machine, f: &Chaves| {
        let k = chaves(m).map_err(|e| format!("não abriu: {e}"))?;
        for (t, cifrado) in &f.criadas {
            let mut v = cifrado.clone();
            let aberto = k
                .cipher(TrajectoryId(*t))
                .and_then(|c| c.open(&[0; 12], b"", &mut v));
            match aberto {
                _ if f.duvida == Some(*t) => {}
                Ok(()) if f.destruidas.contains(t) => {
                    return Err(format!("a chave {t} foi destruída e voltou"))
                }
                Ok(()) if v == t.to_le_bytes() => {}
                Err(e) if f.destruidas.contains(t) && e.code() == "JEPA_E_SHREDDED" => {}
                r => return Err(format!("a chave {t} se perdeu: {r:?}")),
            }
        }
        k.create(&[TrajectoryId(99)])
            .map_err(|e| format!("não cria depois de voltar: {e}"))
    };
    let plano = CrashPlan {
        faults: vec![Fault::Crash, Fault::Error, Fault::Full],
        crashes: vec![Crash::Process, Crash::Power],
        ..Default::default()
    };
    let r = crash_everywhere(&plano, trabalho, confere).unwrap();
    assert!(r.crashes > 300, "{r:?}");
}

/// Depois de o processo morrer, o que sobrou pode estar só na memória do sistema.
/// Ao reabrir, o log responde por isso: tem de garantir antes de mostrar.
#[test]
fn o_que_a_reabertura_mostra_ja_esta_no_disco() {
    for seed in 0..200 {
        let m = Machine::new(seed);
        let log = open(&m, 2000).unwrap();
        for i in 0..5 {
            log.append(7, &body(seed, i)).unwrap();
        }
        m.disk.power_off();
        m.disk.reboot(Crash::Process);
        let visto = open(&m, 2000).unwrap().durable();
        m.disk.power_off();
        m.disk.reboot(Crash::Power);
        let sobrou = open(&m, 2000).unwrap().durable();
        assert_eq!(visto, sobrou, "semente {seed}");
    }
}
