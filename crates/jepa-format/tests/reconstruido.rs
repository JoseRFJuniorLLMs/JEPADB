//! O que o bloco diz do passo que se reconstrói a partir dele.

mod comum;

use comum::*;
use jepa_format::num::{push_f32, to_f32};
use jepa_format::{Block, BLOCK_HEADER_LEN};
use jepa_types::Dtype;

const DTYPES: [Dtype; 3] = [Dtype::F16, Dtype::Bf16, Dtype::F32];

/// Um vetor trocado, com todas as somas refeitas: só a identidade do passo
/// reconstruído percebe, e ela recusa.
#[test]
fn jepa_0004_r4_vetor_trocado_com_soma_certa_e_recusado() {
    for dtype in DTYPES {
        let (s, passos) = variado(dtype);
        let bom = bloco(s, &passos);
        let h = bom.header();
        let cabeca = h.head_len().unwrap() as usize;
        let b = Block::open(bom.bytes().to_vec(), None).unwrap();
        let mut trocas = 0;
        for (i, e) in b.entries().iter().enumerate() {
            let vetores = e.n_absolute as usize * h.vector_len();
            let fim = BLOCK_HEADER_LEN + (e.payload_offset + e.payload_len as u64) as usize;
            for at in (fim - vetores..fim).step_by(3) {
                let mut ruim = bom.bytes().to_vec();
                // O bit mais baixo: continua um número comum.
                ruim[at] ^= 1;
                conserta_somas(&mut ruim, cabeca, passos.len());
                let r = Block::open(ruim, None).unwrap();
                let e = r.step(i).map(drop).unwrap_err();
                assert_eq!(e.code(), "JEPA_E_RECON_MISMATCH", "{dtype}, byte {at}");
                assert!(r.verify().is_err());
                trocas += 1;
            }
        }
        assert!(trocas > 30, "{trocas}");
    }
}

/// Quem tem o bloco refaz a média dos presentes, em binary64 e na ordem do bloco, e
/// chega aos **mesmos bits**. O resumo que a fonte mandou fica como veio.
#[test]
fn jepa_0003_r9_o_resumo_e_a_media_bit_a_bit() {
    let (mut medias, mut da_fonte) = (0, 0);
    for dtype in DTYPES {
        let mut rng = Rng(77);
        let s = spec(dtype, (4, 5), 6);
        let mut passos: Vec<_> = (0..40)
            .map(|i| passo(&mut rng, &s, i, [0, 300][i as usize % 2]))
            .collect();
        for p in passos.iter_mut().step_by(5) {
            p.summary = Some(numeros(&mut rng, 6, dtype));
        }
        let b = Block::open(bloco(s, &passos).bytes().to_vec(), None).unwrap();
        for (i, p) in passos.iter().enumerate() {
            let veio = b.summary_raw(i);
            if let Some(mandado) = &p.summary {
                assert!(b.entries()[i].summary_from_source());
                assert_eq!(&veio[..mandado.len()], &mandado[..]);
                da_fonte += 1;
                continue;
            }
            assert!(!b.entries()[i].summary_from_source());
            let passo = b.step(i).unwrap();
            let n = passo.entry().n_absolute;
            let mut soma = [0f64; 6];
            for v in passo.present_vectors().chunks_exact(6 * dtype.size()) {
                let mut x = [0f32; 6];
                to_f32(v, dtype, &mut x);
                soma.iter_mut().zip(x).for_each(|(s, x)| *s += x as f64);
            }
            let media = soma.map(|s| (s / n as f64) as f32);
            let mut quero = Vec::new();
            push_f32(&mut quero, &media, dtype, "média").unwrap();
            assert_eq!(&veio[..quero.len()], &quero[..], "{dtype}, passo {i}");
            medias += 1;
        }
    }
    assert_eq!((medias, da_fonte), (96, 24));
}
