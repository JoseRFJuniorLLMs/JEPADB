//! O que entra em um bloco sai igual, em toda combinação de tipo, grade e forma.

mod comum;

use comum::*;
use jepa_format::{Block, BlockBuilder, BlockHead, BlockHeader, PatchOrder, BLOCK_HEADER_LEN};
use jepa_types::{BlockCipher, Dtype, NonFinite, Result, StepData, StepInput, Want};
use proptest::prelude::*;
use std::collections::BTreeSet;

/// O que o banco tem de devolver para `p`, dito sem olhar o formato.
fn esperado(s: &jepa_format::BlockSpec, i: usize, p: &StepInput) -> StepData {
    let n = s.grid.0 as usize * s.grid.1 as usize;
    let len = s.latent_dim as usize * s.dtype.size();
    let absent = match p.absent.is_empty() {
        true => vec![false; n],
        false => p.absent.clone(),
    };
    let mut patches = p.patches.clone();
    patches.resize(n * len, 0);
    for (v, a) in patches.chunks_exact_mut(len).zip(&absent) {
        if *a {
            v.fill(0);
        }
    }
    StepData {
        step_index: s.first_step + i as u32,
        ts_capture_us: p.ts_capture_us,
        patches,
        absent,
        summary: p.summary.clone().unwrap_or_default(),
        action_in: p.action_in.clone(),
        proprio: p.proprio.clone(),
        err_rel_max: 0.0,
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    /// JEPA-0003-R1, R4 e R9, e JEPA-0004-R9: toda forma vai e volta, inteira, por
    /// trecho e cifrada.
    #[test]
    fn jepa_0003_r1_toda_forma_vai_e_volta(
        semente in 1u64..,
        dtype in prop::sample::select(Dtype::ALL.to_vec()),
        grid in (1u16..20, 1u16..20),
        dim in 1u32..70,
        n_passos in 1usize..9,
        cenas in 1u16..4,
        acao in 0u16..5,
        corpo in 0u16..5,
        ausentes in prop::sample::select(vec![0usize, 300, 950]),
    ) {
        let mut rng = Rng(semente);
        let mut s = spec(dtype, grid, dim);
        (s.scene_count, s.action_dim, s.proprio_dim) = (cenas, acao, corpo);
        let passos: Vec<_> = (0..n_passos)
            .map(|i| match rng.below(6) {
                0 => buraco(&s, i as i64),
                _ => passo(&mut rng, &s, i as i64 - 3, ausentes),
            })
            .collect();

        let claro = bloco(s, &passos);
        prop_assert_eq!(claro.hash(), *blake3::hash(claro.bytes()).as_bytes());
        let b = Block::open(claro.bytes().to_vec(), None).unwrap();
        b.verify().unwrap();
        prop_assert_eq!(b.header(), claro.header());

        let chave = Cifra([9; 32]);
        let cifrado = bloco_cifrado(s, &passos, &chave, 5);
        let aberto = Block::open(cifrado.bytes().to_vec(), Some(&chave)).unwrap();
        aberto.verify().unwrap();

        let order = PatchOrder::morton(grid.0, grid.1).unwrap();
        for (i, p) in passos.iter().enumerate() {
            let quero = esperado(&s, i, p);
            let mut veio = b.step_data(i, Want::ALL).unwrap();
            prop_assert_eq!(&aberto.step_data(i, Want::ALL).unwrap(), &veio);
            // Direto no lugar, que vem sujo.
            let mut lugar = vec![0xA5; veio.patches.len()];
            let mut d = aberto.step_data_into(i, Want::ALL, &mut lugar).unwrap();
            prop_assert!(std::mem::replace(&mut d.patches, lugar).is_empty());
            prop_assert_eq!(&d, &veio);
            let mut curto = vec![0; veio.patches.len() - 1];
            prop_assert!(aberto.step_data_into(i, Want::ALL, &mut curto).is_err());
            if p.summary.is_none() {
                // JEPA-0003-R9: sem resumo da fonte, é a média dos presentes.
                let presentes = quero.absent.iter().filter(|a| !**a).count();
                let media = b.summary(i, 0);
                prop_assert_eq!(media.is_some(), presentes > 0);
                if let Some(m) = media {
                    let mut v = vec![0f32; quero.patches.len() / dtype.size()];
                    jepa_format::num::to_f32(&quero.patches, dtype, &mut v);
                    for (k, m) in m.iter().enumerate() {
                        let soma: f64 = v.iter().skip(k).step_by(dim as usize).map(|x| *x as f64).sum();
                        prop_assert!((soma / presentes as f64 - *m as f64).abs() < 0.02, "{m}");
                    }
                }
                veio.summary.clear();
            }
            prop_assert_eq!(&veio, &quero);

            // Patch a patch, por linha e coluna.
            let passo = b.step(i).unwrap();
            let len = dim as usize * dtype.size();
            for (r, v) in quero.patches.chunks_exact(len).enumerate() {
                let pos = order.position(r as u16 / grid.1, r as u16 % grid.1).unwrap();
                let quer = (!quero.absent[r]).then_some(v);
                prop_assert_eq!(passo.vector(pos), quer);
            }
        }

        // Um trecho, lendo só os bytes dele, em claro e cifrado.
        let a = rng.below(n_passos);
        let z = a + 1 + rng.below(n_passos - a);
        for (e, chave) in [(&claro, None), (&cifrado, Some(&chave))] {
            let t = por_trecho(e.bytes(), a..z, chave).unwrap();
            t.verify().unwrap();
            for i in 0..n_passos {
                if (a..z).contains(&i) {
                    prop_assert_eq!(t.step_data(i, Want::ALL).unwrap(), b.step_data(i, Want::ALL).unwrap());
                } else {
                    prop_assert_eq!(t.step(i).unwrap_err().code(), "JEPA_E_INVALID");
                }
            }
            // Sem nenhum patch: tempo, resumo, ação e corpo.
            let n = e.header().head_len().unwrap() as usize;
            let chave = chave.map(|c| c as _);
            let so_colunas = BlockHead::open(e.bytes()[..n].to_vec(), chave)
                .and_then(|h| h.load(0..0, vec![], None))
                .unwrap();
            so_colunas.verify().unwrap();
            for i in 0..n_passos {
                let e = &so_colunas.entries()[i];
                let sem_patches = Want { patches: false, ..Want::ALL };
                if !Block::needs_payload(e, sem_patches) {
                    let mut inteiro = b.step_data(i, Want::ALL).unwrap();
                    inteiro.patches.clear();
                    prop_assert_eq!(so_colunas.step_data(i, sem_patches).unwrap(), inteiro);
                }
            }
        }
    }
}

/// O tamanho de referência da SPEC-003: 256 patches de 1.024 números de 2 bytes.
#[test]
fn bloco_de_referencia_tem_o_tamanho_da_conta() {
    let mut s = spec(Dtype::F16, (16, 16), 1024);
    s.action_dim = 7;
    let mut rng = Rng(1);
    let passos: Vec<_> = (0..16).map(|i| passo(&mut rng, &s, i, 0)).collect();
    let b = bloco(s, &passos);
    let vetores = 16 * 524_288u64;
    let extra = b.bytes().len() as u64 - vetores;
    assert!(extra < 16 * 2_400, "{extra} bytes além dos vetores");
    Block::open(b.bytes().to_vec(), None)
        .unwrap()
        .verify()
        .unwrap();
}

#[test]
fn jepa_0003_r7_nao_finito_e_recusado_ou_vira_ausente() {
    for dtype in Dtype::ALL {
        let (mut s, passos) = variado(*dtype);
        let mut ruim = passos[0].clone();
        let len = s.latent_dim as usize * dtype.size();
        ruim.patches[3 * len..4 * len].fill(0xff);

        let mut b = BlockBuilder::new(s).unwrap();
        b.push(&passos[0]).unwrap();
        assert_eq!(b.push(&ruim).unwrap_err().code(), "JEPA_E_NON_FINITE");
        // O passo recusado não deixa rastro.
        b.push(&passos[1]).unwrap();
        assert_eq!(b.finish().unwrap(), bloco(s, &passos[..2]));

        s.non_finite = NonFinite::MarkAbsent;
        let b = bloco(s, &[ruim]);
        assert_eq!(b.non_finite(), 1);
        let d = Block::open(b.bytes().to_vec(), None).unwrap();
        d.verify().unwrap();
        let d = d.step_data(0, Want::ALL).unwrap();
        assert_eq!(d.absent, [false, false, false, true, false, false]);
    }
    // Ação e resumo não têm como ficar ausentes em parte: sempre recusa.
    let (mut s, passos) = variado(Dtype::F16);
    s.non_finite = NonFinite::MarkAbsent;
    for p in [
        StepInput {
            action_in: Some(vec![f32::NAN, 0.0]),
            ..passos[0].clone()
        },
        StepInput {
            proprio: Some(vec![0.0, f32::INFINITY, 0.0]),
            ..passos[0].clone()
        },
        StepInput {
            summary: Some(vec![0xff; 10]),
            ..passos[0].clone()
        },
    ] {
        let e = BlockBuilder::new(s).unwrap().push(&p).unwrap_err();
        assert_eq!(e.code(), "JEPA_E_NON_FINITE");
    }
}

#[test]
fn entrada_de_forma_errada_e_recusada() {
    let (s, passos) = variado(Dtype::Bf16);
    let p = &passos[0];
    for (caso, p) in [
        (
            "patch a menos",
            StepInput {
                patches: p.patches[10..].to_vec(),
                ..p.clone()
            },
        ),
        (
            "vazio sem dizer que é buraco",
            StepInput {
                patches: vec![],
                ..p.clone()
            },
        ),
        (
            "marcas a menos",
            StepInput {
                absent: vec![false; 5],
                ..p.clone()
            },
        ),
        (
            "ação de outro tamanho",
            StepInput {
                action_in: Some(vec![0.0]),
                ..p.clone()
            },
        ),
        (
            "corpo de outro tamanho",
            StepInput {
                proprio: Some(vec![0.0]),
                ..p.clone()
            },
        ),
        (
            "resumo de outro tamanho",
            StepInput {
                summary: Some(vec![0; 2]),
                ..p.clone()
            },
        ),
    ] {
        let e = BlockBuilder::new(s).unwrap().push(&p).unwrap_err();
        assert_eq!(e.code(), "JEPA_E_INVALID", "{caso}");
    }
    let sem_passo = BlockBuilder::new(s).unwrap().finish().unwrap_err();
    assert_eq!(sem_passo.code(), "JEPA_E_INVALID");

    let mut dois = s;
    dois.scene_count = 2;
    let e = BlockBuilder::new(dois).unwrap().push(p).unwrap_err();
    assert_eq!(
        e.code(),
        "JEPA_E_INVALID",
        "só a fonte sabe o segundo resumo"
    );

    let mut b = BlockBuilder::new(spec(Dtype::F32, (1, 1), 1)).unwrap();
    let um = StepInput {
        patches: vec![0; 4],
        ..StepInput::default()
    };
    (0..256).for_each(|_| b.push(&um).unwrap());
    assert_eq!(b.push(&um).unwrap_err().code(), "JEPA_E_TOO_LARGE");
    b.finish().unwrap();

    for (grid, dim) in [
        ((0, 1), 1),
        ((300, 300), 1),
        ((1, 1), 0),
        ((1, 1), 65_537),
        ((255, 257), 65_536),
    ] {
        assert!(
            BlockBuilder::new(spec(Dtype::F32, grid, dim)).is_err(),
            "{grid:?} {dim}"
        );
    }
    let mut fim = spec(Dtype::F32, (1, 1), 1);
    fim.first_step = u32::MAX;
    assert!(
        BlockBuilder::new(fim).is_err(),
        "o índice seguinte não caberia"
    );
}

#[test]
fn buracos_saem_com_o_bloco() {
    let s = spec(Dtype::F16, (2, 2), 3);
    let mut rng = Rng(3);
    let mut p = |buraco_aqui: bool| match buraco_aqui {
        true => buraco(&s, 0),
        false => passo(&mut rng, &s, 0, 0),
    };
    let passos: Vec<_> = [true, false, true, true, false].map(&mut p).into();
    let b = bloco(s, &passos);
    assert_eq!(b.gaps(), [1000..1001, 1002..1004]);
    let aberto = Block::open(b.bytes().to_vec(), None).unwrap();
    let marcas: Vec<_> = aberto.entries().iter().map(|e| e.gap_before()).collect();
    assert_eq!(marcas, [false, true, false, true, true]);
}

#[test]
fn cifrado_nao_abre_sem_a_chave_nem_revela_nada() {
    let (s, passos) = variado(Dtype::F16);
    let bytes = bloco_cifrado(s, &passos, &Cifra([1; 32]), 8)
        .bytes()
        .to_vec();
    assert_eq!(
        Block::open(bytes.clone(), None).unwrap_err().code(),
        "JEPA_E_KEY_MISSING"
    );
    assert_eq!(
        BlockHead::open(bytes.clone(), None).unwrap_err().code(),
        "JEPA_E_KEY_MISSING"
    );
    let outra = Cifra([2; 32]);
    assert!(Block::open(bytes.clone(), Some(&outra)).is_err());
    assert!(BlockHead::open(bytes.clone(), Some(&outra)).is_err());
    // A chave que abriu a cabeça não dispensa a dos passos.
    let head = BlockHead::open(bytes.clone(), Some(&Cifra([1; 32]))).unwrap();
    let f = head.payload_range(0..1).unwrap();
    let lidos = bytes[f.start as usize..f.end as usize].to_vec();
    let e = head.clone().load(0..1, lidos.clone(), None).unwrap_err();
    assert_eq!(e.code(), "JEPA_E_KEY_MISSING");
    assert!(head.load(0..1, lidos, Some(&outra)).is_err());

    // Nem a soma da parte fixa, nem nenhum pedaço do corpo em claro.
    assert_eq!(BlockHeader::decode(&bytes).unwrap().meta_crc32c, 0);
    let claro = bloco(s, &passos);
    let corpo = &claro.bytes()[BLOCK_HEADER_LEN..];
    let zeros = [0u8; 16];
    for janela in corpo.chunks_exact(16).filter(|w| **w != zeros) {
        assert!(!bytes.windows(16).any(|w| w == janela));
    }
}

/// Anota o que o formato entrega à cifra em cada parte.
struct Anota(Cifra, std::sync::Mutex<Vec<([u8; 12], Vec<u8>)>>);

impl Anota {
    fn nota(&self, nonce: &[u8; 12], aad: &[u8]) {
        self.1.lock().unwrap().push((*nonce, aad.to_vec()));
    }
}

impl BlockCipher for Anota {
    fn overhead(&self) -> usize {
        self.0.overhead()
    }

    fn seal(&self, nonce: &[u8; 12], aad: &[u8], part: &mut [u8]) -> Result<()> {
        self.nota(nonce, aad);
        self.0.seal(nonce, aad, part)
    }

    fn open(&self, nonce: &[u8; 12], aad: &[u8], part: &mut [u8]) -> Result<()> {
        self.nota(nonce, aad);
        self.0.open(nonce, aad, part)
    }
}

/// O maior bloco, com 257 partes: o número da parte não cabe em um byte, e a última
/// não pode cair no *nonce* da primeira.
#[test]
fn jepa_0003_r12_cada_parte_tem_o_seu_nonce() {
    let mut rng = Rng(3);
    let s = spec(Dtype::F32, (1, 1), 8);
    let mut b = BlockBuilder::new(s).unwrap();
    for _ in 0..256 {
        b.push(&passo(&mut rng, &s, 7, 0)).unwrap();
    }
    let chave = Anota(Cifra([4; 32]), Default::default());
    let b = b.finish_sealed(&chave, &Fixo(0xff)).unwrap();
    let fechou = std::mem::take(&mut *chave.1.lock().unwrap());
    Block::open(b.bytes().to_vec(), Some(&chave)).unwrap();
    assert_eq!(*chave.1.lock().unwrap(), fechou);

    assert_eq!(fechou.len(), 257);
    let nonces: BTreeSet<_> = fechou.iter().map(|(n, _)| *n).collect();
    let juntos: BTreeSet<_> = fechou.iter().map(|(_, a)| a.clone()).collect();
    assert_eq!((nonces.len(), juntos.len()), (257, 257));
    // Só os dois últimos bytes mudam, e o que vai junto é o cabeçalho com o número.
    assert!(fechou.iter().enumerate().all(|(i, (n, a))| {
        n[..10] == [0xff; 10]
            && a[..124] == b.bytes()[..124]
            && a[124..] == (i as u32).to_le_bytes()
    }));
}
