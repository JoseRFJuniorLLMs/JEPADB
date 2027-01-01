//! Um bloco feito por quem quer nos derrubar, com todas as somas certas. A soma
//! não protege de quem escreve; os limites, sim.
//!
//! Sozinho neste arquivo de propósito: o teste mede a memória do processo, e outro
//! teste ao lado estragaria a conta. `JEPA_FUZZ=<rodadas>` roda por mais tempo.

mod comum;

use comum::*;
use jepa_format::{Block, BlockIndex, BLOCK_HEADER_LEN};
use jepa_types::Dtype;

/// O máximo de memória virtual que o processo já teve. Uma alocação grande conta
/// aqui mesmo que ninguém toque nela.
fn pico_virtual() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let l = s.lines().find(|l| l.starts_with("VmPeak:")).unwrap();
    l.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() * 1024
}

fn conserta_somas(b: &mut [u8], cabeca: usize, tabela: usize) {
    // Payload de cada passo, parte fixa e cabeçalho, nesta ordem.
    for t in 0..tabela {
        let e = BLOCK_HEADER_LEN + t * 64;
        let at = u64::from_le_bytes(b[e + 16..e + 24].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(b[e + 24..e + 28].try_into().unwrap()) as usize;
        let de = BLOCK_HEADER_LEN.saturating_add(at);
        if let Some(p) = b.get(de..de.saturating_add(len)) {
            let crc = crc32c::crc32c(p);
            b[e + 60..e + 64].copy_from_slice(&crc.to_le_bytes());
        }
    }
    let crc = crc32c::crc32c(&b[BLOCK_HEADER_LEN..cabeca]);
    b[104..108].copy_from_slice(&crc.to_le_bytes());
    let crc = crc32c::crc32c(&b[..124]);
    b[124..128].copy_from_slice(&crc.to_le_bytes());
}

/// JEPA-0003-R2 e R3.
#[test]
fn jepa_0003_r2_malformado_com_soma_certa_nao_derruba_nem_aloca() {
    let rodadas: usize = std::env::var("JEPA_FUZZ")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(150_000);
    let (s, passos) = variado(Dtype::F16);
    let bom = bloco(s, &passos);
    let cabeca = bom.header().head_len().unwrap() as usize;
    let mut rng = Rng(0xdead_beef);
    let extremos: [u64; 8] = [0, 1, 2, 0x7f, 0xff, 0xffff, u32::MAX as u64, u64::MAX];
    let (mut recusados, mut aceitos) = (0, 0);
    let antes = pico_virtual();
    for rodada in 0..rodadas {
        let mut b = bom.bytes().to_vec();
        for _ in 0..1 + rng.below(3) {
            // Metade das vezes no cabeçalho, que é onde estão os tamanhos.
            let ate = [124, cabeca, b.len()][rng.below(3)];
            let at = rng.below(ate);
            match rng.below(3) {
                0 => b[at] = rng.u64() as u8,
                1 => b[at] ^= 1 << rng.below(8),
                _ => {
                    let largura = [1, 2, 4, 8][rng.below(4)];
                    let at = at / largura * largura;
                    let v = extremos[rng.below(8)].to_le_bytes();
                    let fim = (at + largura).min(b.len());
                    b[at..fim].copy_from_slice(&v[..fim - at]);
                }
            }
        }
        conserta_somas(&mut b, cabeca, passos.len());
        let r = Block::open(b.clone(), None).and_then(|b| b.verify());
        let trecho = BlockIndex::parse(&b).and_then(|i| i.payload_range(1..3));
        if let Ok(f) = trecho {
            assert!(
                f.end <= b.len() as u64,
                "rodada {rodada}: trecho além do bloco"
            );
        }
        match r {
            Ok(_) => aceitos += 1,
            Err(e) => {
                let c = e.code();
                assert!(
                    [
                        "JEPA_E_CORRUPT",
                        "JEPA_E_FORMAT",
                        "JEPA_E_RECON_MISMATCH",
                        "JEPA_E_NON_FINITE",
                        "JEPA_E_KEY_MISSING",
                        "JEPA_E_UNSUPPORTED"
                    ]
                    .contains(&c),
                    "rodada {rodada}: {e}"
                );
                recusados += 1;
            }
        }
    }
    // O bloco mais curto que declara 1 GiB faria o pico subir 1 GiB.
    let subiu = pico_virtual() - antes;
    assert!(
        subiu < 8 << 20,
        "{subiu} bytes a mais, com blocos de {}",
        bom.bytes().len()
    );
    // As duas coisas têm de acontecer, ou o teste não está testando nada: trocar
    // a trajetória ou uma ação dá um bloco válido, só que outro.
    assert!(
        recusados > rodadas / 2 && aceitos > 0,
        "{recusados} e {aceitos}"
    );
}
