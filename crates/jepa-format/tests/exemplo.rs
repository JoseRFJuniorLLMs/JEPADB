//! O shard de exemplo guardado no repositório é lido igual pelo Rust e por um
//! leitor Python escrito só a partir da spec (JEPA-0003-R1 e R6), e é o que o
//! código de hoje escreve: se estes bytes mudarem, o formato mudou.
//!
//! Mudou de propósito, antes da primeira versão? `JEPA_GRAVAR_EXEMPLO=1 cargo test
//! -p jepa-format --test exemplo` grava os novos.

mod comum;

use comum::*;
use jepa_format::shard::{ShardHeader, Trailer, TRAILER_LEN};
use jepa_format::{Block, Footer};
use jepa_types::{BlockAddr, BlockId, Dtype, ShardId, Want};
use std::fmt::Write;
use std::path::PathBuf;
use std::process::Command;

fn pasta() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/exemplo")
}

/// A chave do exemplo cifrado, para o Rust e para o Python.
const CHAVE: Cifra = Cifra(*b"chave de exemplo, 32 bytes certo");

fn monta(dtype: Dtype, cifrar: bool) -> Vec<u8> {
    let (mut s, passos) = variado(dtype);
    let h = ShardHeader {
        shard: ShardId::new(1_767_225_600_000_000, [dtype.code(); 10]),
        epoch: s.epoch,
        role: s.role,
        created_us: 1_767_225_600_000_000,
    };
    let mut arquivo = h.encode().to_vec();
    let mut refs = Vec::new();
    for i in 0..2u32 {
        s.block = BlockId::new(1_767_225_600_000_000, [i as u8; 10]);
        s.first_step = i * passos.len() as u32;
        let b = match cifrar {
            true => bloco_cifrado(s, &passos, &CHAVE, 0xa0 + i as u8),
            false => bloco(s, &passos),
        };
        arquivo.resize(arquivo.len().next_multiple_of(4096), 0);
        refs.push(b.block_ref(BlockAddr {
            shard: h.shard,
            offset: arquivo.len() as u64,
            len: b.bytes().len() as u64,
            block: s.block,
            hash: b.hash(),
        }));
        arquivo.extend_from_slice(b.bytes());
    }
    let (offset, rodape) = Footer::encode(&h, &refs).unwrap();
    arquivo.resize(offset as usize, 0);
    arquivo.extend_from_slice(&rodape);
    arquivo
}

fn numeros_em_texto(b: &[u8], t: Dtype) -> String {
    let mut v = vec![0f32; b.len() / t.size()];
    jepa_format::num::to_f32(b, t, &mut v);
    v.iter().map(|x| g9(*x)).collect::<Vec<_>>().join(" ")
}

/// O `%.9g` do C, para os valores deste exemplo.
fn g9(x: f32) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let e = format!("{x:.8e}");
    let (m, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let limpa = |s: &str| s.trim_end_matches('0').trim_end_matches('.').to_owned();
    if (-4..9).contains(&exp) {
        limpa(&format!("{:.*}", (8 - exp) as usize, x))
    } else {
        format!(
            "{}e{}{:02}",
            limpa(m),
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        )
    }
}

fn le(arquivo: &[u8]) -> String {
    let mut o = String::new();
    let h = ShardHeader::decode(arquivo).unwrap();
    let fim = arquivo.len() - TRAILER_LEN;
    let t = Trailer::decode(&arquivo[fim..], arquivo.len() as u64)
        .unwrap()
        .unwrap();
    let f = Footer::decode(&h, &t, &arquivo[t.footer_offset as usize..fim]).unwrap();
    writeln!(
        o,
        "shard {} época {} {}, {} blocos",
        h.shard,
        h.epoch,
        h.role,
        f.blocks.len()
    )
    .unwrap();
    for r in &f.blocks {
        let bytes = &arquivo[r.addr.offset as usize..(r.addr.offset + r.addr.len) as usize];
        assert_eq!(*blake3::hash(bytes).as_bytes(), r.addr.hash);
        let b = Block::open(bytes.to_vec(), Some(&CHAVE)).unwrap();
        b.verify().unwrap();
        let h = b.header();
        let cols = h.num_patches / h.grid_rows;
        writeln!(
            o,
            "bloco {} trajetória {} época {} pacote {} {} {}",
            h.block, h.trajectory, h.epoch, h.bundle, h.role, h.dtype
        )
        .unwrap();
        writeln!(
            o,
            "  grade {}x{cols} dimensão {} tempos {} a {}",
            h.grid_rows, h.latent_dim, h.min_ts_capture_us, h.max_ts_capture_us
        )
        .unwrap();
        for (i, e) in b.entries().iter().enumerate() {
            let marcas: Vec<_> = [
                (e.has_action(), "ação"),
                (e.gap_before(), "buraco-antes"),
                (e.has_proprio(), "corpo"),
                (!e.has_summary(), "sem-resumo"),
                (e.summary_from_source(), "resumo-da-fonte"),
            ]
            .iter()
            .filter(|(tem, _)| *tem)
            .map(|(_, n)| *n)
            .collect();
            let marcas = if marcas.is_empty() {
                "-".into()
            } else {
                marcas.join(",")
            };
            writeln!(
                o,
                "  passo {} tempo {} {marcas}",
                e.step_index, e.ts_capture_us
            )
            .unwrap();
            writeln!(
                o,
                "    resumo {}",
                numeros_em_texto(b.summary_raw(i), h.dtype)
            )
            .unwrap();
            let f32s = |v: Option<Vec<f32>>, n: u16| {
                let v = v.unwrap_or_else(|| vec![0.0; n as usize]);
                v.iter().map(|x| g9(*x)).collect::<Vec<_>>().join(" ")
            };
            writeln!(o, "    ação {}", f32s(b.action_in(i), h.action_dim)).unwrap();
            writeln!(o, "    corpo {}", f32s(b.proprio(i), h.proprio_dim)).unwrap();
            let d = b.step_data(i, Want::ALL).unwrap();
            for (r, v) in d.patches.chunks_exact(h.vector_len()).enumerate() {
                let v = if d.absent[r] {
                    "ausente".into()
                } else {
                    numeros_em_texto(v, h.dtype)
                };
                writeln!(o, "    patch {},{} {v}", r as u16 / cols, r as u16 % cols).unwrap();
            }
        }
    }
    o
}

#[test]
fn jepa_0003_r6_exemplo_lido_igual_por_rust_e_python() {
    let casos = Dtype::ALL.iter().map(|t| (t.to_string(), *t, false));
    for (nome, dtype, cifrar) in casos.chain([("cifrado".into(), Dtype::Bf16, true)]) {
        let caminho = pasta().join(format!("exemplo-{nome}.jps"));
        let de_hoje = monta(dtype, cifrar);
        if std::env::var_os("JEPA_GRAVAR_EXEMPLO").is_some() {
            std::fs::write(&caminho, &de_hoje).unwrap();
        }
        let guardado = std::fs::read(&caminho).unwrap();
        assert!(guardado == de_hoje, "{nome}: o formato mudou");

        let python = Command::new("python3")
            .arg("-I")
            .arg(pasta().join("ler_shard.py"))
            .arg(&caminho)
            .arg(
                CHAVE
                    .0
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>(),
            )
            .env("PYTHONIOENCODING", "utf-8")
            .output()
            .expect("este teste precisa do python3");
        let erro = String::from_utf8_lossy(&python.stderr);
        assert!(python.status.success(), "{nome}: {erro}");
        pretty_igual(&String::from_utf8(python.stdout).unwrap(), &le(&guardado));
    }
}

fn pretty_igual(python: &str, rust: &str) {
    for (i, (p, r)) in python.lines().zip(rust.lines()).enumerate() {
        assert_eq!(p, r, "linha {}: Python à esquerda, Rust à direita", i + 1);
    }
    assert_eq!(python.lines().count(), rust.lines().count());
}
