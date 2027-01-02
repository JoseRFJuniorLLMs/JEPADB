//! Dano em bloco já confirmado: um bit, um setor, um corte, um arquivo que some,
//! um bloco no lugar do outro. Sempre relatado; nunca devolvido como bom, nunca
//! cortado na abertura, e nunca leva junto o bloco do lado.

mod comum;

use comum::*;
use jepa_storage::{BlockRef, Storage};
use jepa_testkit::{Crash, Machine, Rng};
use jepa_types::io::OpenMode;
use jepa_types::{BlockCipher, ShardId, Want};
use std::path::{Path, PathBuf};

fn caminho(s: ShardId) -> PathBuf {
    Path::new(DIR).join(format!("{s}.jps"))
}

/// Um banco pequeno, fechado direito ou largado aberto.
fn banco(semente: u64, fechar: bool) -> (Machine, Vec<BlockRef>) {
    let m = Machine::new(semente);
    let s = abre(m.env()).unwrap();
    let mut w = s.writer().unwrap();
    let mut log = Vec::new();
    for g in 0..4u32 {
        log.extend(grupo(&mut w, g * 4..g * 4 + 4).unwrap());
    }
    if fechar {
        w.close().unwrap();
    }
    drop(s);
    m.disk.reboot(Crash::Power);
    (m, log)
}

/// Lê tudo de todo jeito: cada bloco volta igual ou dá erro. Devolve quais deram.
fn le_tudo(s: &Storage, log: &[BlockRef]) -> Vec<BlockRef> {
    let mut ruins = Vec::new();
    for r in log {
        let quero = bloco(numero(r));
        let inteiro = match s.read_raw(&r.addr) {
            Ok(b) => {
                assert!(b == quero.bytes(), "devolveu o bloco {} errado", numero(r));
                true
            }
            Err(e) => {
                assert_eq!(e.code(), "JEPA_E_CORRUPT", "{e}");
                ruins.push(*r);
                false
            }
        };
        let cifra = Some(chave(r.trajectory) as &dyn BlockCipher);
        let certo = jepa_format::Block::open(quero.bytes().to_vec(), cifra).unwrap();
        for i in 0..r.step_count as usize {
            let t = s
                .read_steps(&r.addr, i..i + 1, Want::ALL, cifra)
                .and_then(|b| b.step_data(i, Want::ALL));
            match t {
                Ok(d) => assert_eq!(d, certo.step_data(i, Want::ALL).unwrap()),
                Err(e) => assert!(!inteiro, "bloco bom, passo {i}: {e}"),
            }
        }
    }
    ruins
}

/// O que o arquivo de um shard tem em cada posição: o bloco de quem, ou nada.
fn dono(log: &[BlockRef], s: ShardId, pos: u64) -> Option<BlockRef> {
    log.iter()
        .find(|r| r.addr.shard == s && (r.addr.offset..r.addr.offset + r.addr.len).contains(&pos))
        .copied()
}

#[test]
fn jepa_0003_r5_bit_trocado_em_qualquer_lugar_do_shard() {
    let mut casos = 0;
    for fechar in [true, false] {
        let (_, log) = banco(20, fechar);
        let shards: std::collections::BTreeSet<_> = log.iter().map(|r| r.addr.shard).collect();
        let mut rng = Rng::new(9);
        for alvo in &shards {
            for _ in 0..40 {
                let (m, log) = banco(20, fechar);
                let tamanho = m.disk.peek(&caminho(*alvo)).unwrap().len() as u64;
                let pos = rng.below(tamanho);
                m.disk
                    .flip_bit(&caminho(*alvo), pos, rng.below(8) as u8)
                    .unwrap();
                let s = abre(m.env()).unwrap();
                let r = s.recover(log.clone()).unwrap();
                assert!(r.damaged.is_empty(), "o arquivo tem o tamanho certo");
                let ruins = le_tudo(&s, &log);
                let quero: Vec<_> = dono(&log, *alvo, pos).into_iter().collect();
                assert_eq!(ruins, quero, "bit na posição {pos} de {alvo}");

                let daqui: Vec<_> = log
                    .iter()
                    .filter(|r| r.addr.shard == *alvo)
                    .copied()
                    .collect();
                let c = s.check_shard(*alvo, &daqui);
                assert_eq!(c.blocks, daqui.len() as u64);
                // Cabeçalho do shard e bloco: acusados. Enchimento não é de
                // ninguém, e o rodapé ruim a abertura já refez.
                let acusa = pos < 4096 || !quero.is_empty();
                assert_eq!(
                    !c.problems.is_empty(),
                    acusa,
                    "posição {pos}: {:?}",
                    c.problems
                );
                casos += 1;
            }
        }
    }
    assert!(casos >= 400, "{casos}");
}

#[test]
fn rodape_estragado_e_refeito_a_partir_do_log() {
    let (m, log) = banco(21, true);
    let alvo = log[0].addr.shard;
    let n = m.disk.peek(&caminho(alvo)).unwrap().len() as u64;
    let bom = m.disk.peek(&caminho(alvo));
    for pos in [n - 1, n - 64, n - 65, n - 64 - 128] {
        m.disk.flip_bit(&caminho(alvo), pos, 3).unwrap();
        let s = abre(m.env()).unwrap();
        let daqui: Vec<_> = log
            .iter()
            .filter(|r| r.addr.shard == alvo)
            .copied()
            .collect();
        let antes = s.check_shard(alvo, &daqui);
        assert!(!antes.sealed || !antes.problems.is_empty());
        assert_eq!(s.recover(log.clone()).unwrap().sealed, [alvo]);
        assert!(
            m.disk.peek(&caminho(alvo)) == bom,
            "o mesmo rodapé, byte a byte"
        );
        sem_problemas(&s, &log).unwrap();
    }
}

#[test]
fn jepa_0008_r2_corte_em_qualquer_ponto_relata_so_o_que_falta() {
    let (m, log) = banco(22, true);
    let alvo = log[0].addr.shard;
    let n = m.disk.peek(&caminho(alvo)).unwrap().len() as u64;
    for corte in (0..n).step_by(97) {
        let (m, log) = banco(22, true);
        m.disk.truncate(&caminho(alvo), corte).unwrap();
        let s = abre(m.env()).unwrap();
        let r = s.recover(log.clone()).unwrap();
        let mut faltam: Vec<_> = log
            .iter()
            .filter(|r| r.addr.shard == alvo && r.addr.offset + r.addr.len > corte)
            .copied()
            .collect();
        faltam.sort_by_key(|r| r.addr.offset);
        let ditos: Vec<_> = r.damaged.iter().map(|(b, _)| *b).collect();
        assert_eq!(ditos, faltam, "corte em {corte}");
        if !faltam.is_empty() {
            let resto = m.disk.peek(&caminho(alvo)).unwrap().len() as u64;
            assert_eq!(resto, corte, "a abertura mexeu num shard com perda");
        }
        let mut ruins = le_tudo(&s, &log);
        ruins.sort_by_key(|r| r.addr.offset);
        assert_eq!(ruins, faltam);
    }
}

#[test]
fn jepa_0008_r2_setor_zerado_arquivo_sumido_e_bloco_trocado() {
    // Um setor de um bloco vira zeros.
    let (m, log) = banco(23, true);
    let v = log[5];
    m.disk
        .zero(
            &caminho(v.addr.shard),
            v.addr.offset,
            512.min(v.addr.len as usize),
        )
        .unwrap();
    let s = abre(m.env()).unwrap();
    s.recover(log.clone()).unwrap();
    assert_eq!(le_tudo(&s, &log), [v]);

    // O arquivo some inteiro.
    let (m, log) = banco(23, true);
    let env = m.env();
    env.fs.remove_file(&caminho(v.addr.shard)).unwrap();
    let s = abre(env).unwrap();
    let r = s.recover(log.clone()).unwrap();
    let daquele = log.iter().filter(|r| r.addr.shard == v.addr.shard).count();
    assert!(daquele > 0 && r.damaged.len() == daquele);
    assert_eq!(le_tudo(&s, &log).len(), daquele);

    // O disco pôs os bytes de um bloco no lugar de outro: somas certas, bloco
    // errado. A leitura por trecho não tem o BLAKE3 e pega pelo `block_id`.
    let (m, log) = banco(23, true);
    let s = abre(m.env()).unwrap();
    let mut trocado = log[2].addr;
    (trocado.shard, trocado.offset, trocado.len) =
        (log[3].addr.shard, log[3].addr.offset, log[3].addr.len);
    for e in [
        s.read_block(&trocado, None).unwrap_err(),
        s.read_steps(&trocado, 0..1, Want::ALL, None).unwrap_err(),
    ] {
        assert_eq!(e.code(), "JEPA_E_CORRUPT");
    }
    // E um log que descreve outro bloco é pego na conferência.
    let mut mentira = log[4];
    mentira.min_ts_capture_us -= 1;
    assert!(!s
        .check_shard(mentira.addr.shard, &[mentira])
        .problems
        .is_empty());
}

/// Um endereço absurdo não aloca nem entra em pânico.
#[test]
fn endereco_impossivel_e_erro() {
    let (m, log) = banco(24, true);
    let s = abre(m.env()).unwrap();
    for (offset, len) in [
        (u64::MAX, 10),
        (0, u64::MAX),
        (1 << 40, 1 << 20),
        (4096, 1 << 30),
    ] {
        let mut a = log[0].addr;
        (a.offset, a.len) = (offset, len);
        assert_eq!(s.read_raw(&a).unwrap_err().code(), "JEPA_E_CORRUPT");
        assert_eq!(
            s.read_steps(&a, 0..1, Want::ALL, None).unwrap_err().code(),
            "JEPA_E_CORRUPT"
        );
    }
}

/// A compactação não leva adiante um bloco estragado: copiá-lo daria a ele um
/// endereço novo, com cara de bom.
#[test]
fn jepa_0008_r2_bloco_estragado_nao_e_copiado() {
    let (m, log) = banco(23, true);
    let ruim = log[3];
    let meio = ruim.addr.offset + ruim.addr.len / 2;
    m.disk.flip_bit(&caminho(ruim.addr.shard), meio, 0).unwrap();
    let s = abre(m.env()).unwrap();
    s.recover(log.clone()).unwrap();
    let mut c = s.copier(ruim.epoch, ruim.role).unwrap();
    let mut novos = Vec::new();
    let mesmo = |r: &&BlockRef| (r.epoch, r.role) == (ruim.epoch, ruim.role);
    for r in log.iter().filter(mesmo) {
        match c.copy(r) {
            Ok(a) => novos.push(BlockRef { addr: a, ..*r }),
            Err(e) => assert!(r.addr == ruim.addr && e.code() == "JEPA_E_CORRUPT", "{e}"),
        }
    }
    c.finish().unwrap();
    assert_eq!(novos.len(), log.iter().filter(mesmo).count() - 1);
    assert!(!novos.is_empty());
    confere(&s, &novos).unwrap();
}

/// Lixo à vontade em todos os shards: pedaços trocados, zerados, repetidos de
/// outro lugar, fim cortado ou com sobra. Nunca entra em pânico, nunca devolve um
/// bloco errado, e o que o lixo não tocou continua inteiro.
/// `JEPA_FUZZ_ARQUIVOS=<rodadas>` roda por mais tempo.
#[test]
fn jepa_0003_r2_lixo_nos_arquivos_da_erro_e_nao_panico() {
    let rodadas = std::env::var("JEPA_FUZZ_ARQUIVOS").map_or(300, |v| v.parse().unwrap());
    let (_, modelo) = banco(24, true);
    for semente in 0..rodadas {
        let mut rng = Rng::new(semente);
        let (m, log) = banco(24, rng.chance(0.5));
        assert_eq!(log, modelo, "a máquina simulada se repete");
        let fs = m.env().fs;
        let mut tocado: Vec<(PathBuf, u64, u64)> = Vec::new();
        for (arquivo, tam) in m.disk.files() {
            if arquivo.extension().is_none_or(|e| e != "jps") || rng.chance(0.3) {
                continue;
            }
            let f = fs.open(&arquivo, OpenMode::ReadWrite).unwrap();
            for _ in 0..1 + rng.below(4) {
                let pos = rng.below(tam);
                let maior = if rng.chance(0.5) { 16 } else { 5000 };
                let n = 1 + rng.below(maior);
                let n = n.min(tam - pos);
                let mut b = vec![0u8; n as usize];
                match rng.below(3) {
                    0 => rng.fill(&mut b),
                    1 => {}
                    _ => f.read_exact_at(rng.below(tam - n + 1), &mut b).unwrap(),
                }
                f.write_all_at(pos, &b).unwrap();
                tocado.push((arquivo.clone(), pos, pos + n));
            }
            match rng.below(4) {
                0 => {
                    let fim = rng.below(tam);
                    f.set_len(fim).unwrap();
                    tocado.push((arquivo.clone(), fim, u64::MAX));
                }
                1 => {
                    let mut b = vec![0u8; rng.below(9000) as usize];
                    rng.fill(&mut b);
                    f.write_all_at(tam, &b).unwrap();
                }
                _ => {}
            }
            f.sync().unwrap();
        }
        let s = abre(m.env()).unwrap();
        let r = s.recover(log.clone()).unwrap();
        let ruins = le_tudo(&s, &log);
        for b in &log {
            let (de, ate) = (b.addr.offset, b.addr.offset + b.addr.len);
            let limpo = tocado
                .iter()
                .all(|(p, a, z)| *p != caminho(b.addr.shard) || *z <= de || *a >= ate);
            assert!(
                !limpo || !ruins.contains(b),
                "semente {semente}: levou junto um bloco que ninguém tocou"
            );
        }
        for (b, _) in &r.damaged {
            assert!(ruins.contains(b), "semente {semente}: relatou um bloco bom");
        }
        for i in s.shards().unwrap() {
            let _ = s.footer(i.shard);
            let _ = s.check_shard(i.shard, &log);
        }
    }
}
