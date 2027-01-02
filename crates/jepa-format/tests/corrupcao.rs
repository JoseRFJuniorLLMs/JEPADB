//! Dado estragado dá erro. Nunca pânico, nunca um passo errado.

mod comum;

use comum::*;
use jepa_format::shard::{Footer, ShardHeader, Trailer, SHARD_HEADER_LEN, TRAILER_LEN};
use jepa_format::{Block, BlockHead, BlockHeader};
use jepa_types::{BlockAddr, BlockRef, Dtype, EpochId, Role, ShardId, Want};

fn abre_e_confere(bytes: &[u8], cifra: Option<&Cifra>) -> jepa_types::Result<Block> {
    let b = Block::open(bytes.to_vec(), cifra.map(|c| c as _))?;
    b.verify()?;
    Ok(b)
}

/// JEPA-0003-R5, sem precisar do *hash*: as somas do próprio bloco já acusam
/// qualquer bit, em claro e cifrado.
#[test]
fn jepa_0003_r5_todo_bit_trocado_e_detectado() {
    for dtype in Dtype::ALL {
        let (s, passos) = variado(*dtype);
        let claro = bloco(s, &passos);
        let chave = Cifra([3; 32]);
        let cifrado = bloco_cifrado(s, &passos, &chave, 1);
        for (e, chave) in [(&claro, None), (&cifrado, Some(&chave))] {
            let mut bytes = e.bytes().to_vec();
            abre_e_confere(&bytes, chave).unwrap();
            for bit in 0..bytes.len() * 8 {
                bytes[bit / 8] ^= 1 << (bit % 8);
                let r = abre_e_confere(&bytes, chave);
                assert!(r.is_err(), "{dtype}: bit {bit} passou");
                bytes[bit / 8] ^= 1 << (bit % 8);
            }
        }
    }
}

/// Quem lê só um passo também não recebe coluna nem *patch* trocado. Bit em outro
/// passo não atrapalha, nem em bloco cifrado: cada parte se abre sozinha.
#[test]
fn jepa_0003_r10_bit_trocado_na_leitura_por_trecho() {
    let (s, passos) = variado(Dtype::F16);
    let chave = Cifra([3; 32]);
    let cifrado = bloco_cifrado(s, &passos, &chave, 1);
    for (e, chave) in [(bloco(s, &passos), None), (cifrado, Some(&chave))] {
        let cabeca = e.header().head_len().unwrap() as usize;
        let head = BlockHead::open(e.bytes().to_vec(), chave.map(|c| c as _)).unwrap();
        let certo = abre_e_confere(e.bytes(), chave).unwrap();
        for alvo in 0..passos.len() {
            let f = head.payload_range(alvo..alvo + 1).unwrap();
            let f = f.start as usize..f.end as usize;
            let mut bytes = e.bytes().to_vec();
            for bit in 0..bytes.len() * 8 {
                bytes[bit / 8] ^= 1 << (bit % 8);
                let r = por_trecho(&bytes, alvo..alvo + 1, chave)
                    .and_then(|b| b.step_data(alvo, Want::ALL));
                if bit / 8 < cabeca || f.contains(&(bit / 8)) {
                    assert!(r.is_err(), "passo {alvo}, bit {bit} passou");
                } else {
                    assert_eq!(r.unwrap(), certo.step_data(alvo, Want::ALL).unwrap());
                }
                bytes[bit / 8] ^= 1 << (bit % 8);
            }
        }
    }
}

/// Uma parte cifrada só serve no lugar dela: nem outro passo do mesmo bloco, nem o
/// mesmo passo de outro bloco da mesma trajetória, ainda que o *nonce* se repita.
#[test]
fn jepa_0003_r12_parte_trocada_nao_abre() {
    let mut rng = Rng(8);
    let s = spec(Dtype::F32, (2, 2), 8);
    let passos: Vec<_> = (0..4).map(|i| passo(&mut rng, &s, i, 0)).collect();
    let chave = Cifra([5; 32]);
    let a = bloco_cifrado(s, &passos, &chave, 1);

    let head = BlockHead::open(a.bytes().to_vec(), Some(&chave)).unwrap();
    let fixa = 128..head.header().head_len().unwrap() as usize;
    let parte = |i: usize| match i {
        0 => fixa.clone(),
        _ => {
            let f = head.payload_range(i - 1..i).unwrap();
            f.start as usize..f.end as usize
        }
    };
    let recusa = |bytes: Vec<u8>, caso: String| {
        let e = Block::open(bytes, Some(&chave)).expect_err(&caso);
        assert_eq!(e.code(), "JEPA_E_CORRUPT", "{caso}");
    };

    // Dentro do bloco: os passos têm todos o mesmo tamanho.
    for i in 1..5 {
        for j in (1..5).filter(|j| *j != i) {
            let mut b = a.bytes().to_vec();
            b[parte(i)].copy_from_slice(&a.bytes()[parte(j)]);
            recusa(b, format!("a parte {j} no lugar da {i}"));
        }
    }

    // De outro bloco: com outro sorteio; e com o mesmo sorteio, só que de outro
    // `block_id`, de outra trajetória ou com outro tempo no cabeçalho.
    let mut outro_id = s;
    outro_id.block.0[15] ^= 1;
    let mut outra_trajetoria = s;
    outra_trajetoria.trajectory.0 += 1;
    let mut outro_tempo = passos.clone();
    outro_tempo[3].ts_capture_us += 1;
    for (caso, b) in [
        ("outro nonce", bloco_cifrado(s, &passos, &chave, 2)),
        ("outro id", bloco_cifrado(outro_id, &passos, &chave, 1)),
        (
            "outra trajetória",
            bloco_cifrado(outra_trajetoria, &passos, &chave, 1),
        ),
        ("outro tempo", bloco_cifrado(s, &outro_tempo, &chave, 1)),
    ] {
        abre_e_confere(b.bytes(), Some(&chave)).unwrap();
        for i in 0..5 {
            let mut m = a.bytes().to_vec();
            m[parte(i)].copy_from_slice(&b.bytes()[parte(i)]);
            recusa(m, format!("{caso}: a parte {i} de um no outro"));
        }
        // E o cabeçalho de um com o corpo do outro.
        let mut m = a.bytes().to_vec();
        m[..128].copy_from_slice(&b.bytes()[..128]);
        recusa(m, format!("{caso}: o cabeçalho"));
    }
}

/// Quem não tem a chave refaz a soma do cabeçalho, mas não a etiqueta: nem para
/// dizer que o bloco tem um passo a menos, nem para mudar um campo dele.
#[test]
fn jepa_0003_r12_cabecalho_reescrito_nao_abre() {
    let mut rng = Rng(9);
    let s = spec(Dtype::F32, (2, 2), 8);
    let passos: Vec<_> = (0..4).map(|i| passo(&mut rng, &s, i, 0)).collect();
    let chave = Cifra([5; 32]);
    let bom = bloco_cifrado(s, &passos, &chave, 1);
    let recusa = |mut b: Vec<u8>, caso: &str| {
        let crc = crc32c::crc32c(&b[..124]);
        b[124..128].copy_from_slice(&crc.to_le_bytes());
        // A mudança passa pela conferência do cabeçalho, e é a etiqueta que pega.
        BlockHeader::decode(&b).expect(caso);
        for e in [
            BlockHead::open(b.clone(), Some(&chave)).expect_err(caso),
            Block::open(b, Some(&chave)).expect_err(caso),
        ] {
            assert_eq!(e.code(), "JEPA_E_CORRUPT", "{caso}");
        }
    };

    let head = BlockHead::open(bom.bytes().to_vec(), Some(&chave)).unwrap();
    let ultimo = head.payload_range(3..4).unwrap();
    let mut sem_o_ultimo = bom.bytes()[..ultimo.start as usize].to_vec();
    sem_o_ultimo[64..72].copy_from_slice(&(ultimo.start - 128).to_le_bytes());
    recusa(sem_o_ultimo.clone(), "o arquivo sem o último passo");
    sem_o_ultimo[20] = 3;
    recusa(sem_o_ultimo, "três passos no cabeçalho também");

    for (at, caso) in [
        (8, "trajetória"),
        (16, "primeiro passo"),
        (28, "época"),
        (40, "papel"),
        (48, "block_id"),
        (72, "tempo"),
        (88, "nonce"),
        (99, "nonce, o byte do número da parte"),
    ] {
        let mut b = bom.bytes().to_vec();
        b[at] ^= 1;
        recusa(b, caso);
    }
}

#[test]
fn todo_corte_e_toda_sobra_sao_detectados() {
    let (s, passos) = variado(Dtype::Bf16);
    let chave = Cifra([6; 32]);
    let c = bloco_cifrado(s, &passos, &chave, 1);
    for n in 0..c.bytes().len() {
        let corte = c.bytes()[..n].to_vec();
        assert!(Block::open(corte.clone(), Some(&chave)).is_err());
        let _ = BlockHead::open(corte, Some(&chave));
    }
    let e = bloco(s, &passos);
    for n in 0..e.bytes().len() {
        assert!(
            Block::open(e.bytes()[..n].to_vec(), None).is_err(),
            "cortado em {n}"
        );
        let _ = BlockHead::open(e.bytes()[..n].to_vec(), None);
    }
    let mut sobra = e.bytes().to_vec();
    sobra.push(0);
    assert!(Block::open(sobra, None).is_err());
}

#[test]
fn jepa_0003_r3_versao_e_codec_desconhecidos_sao_erro_de_formato() {
    let (s, passos) = variado(Dtype::F16);
    let bom = bloco(s, &passos);
    for (at, v, caso) in [
        (4, 1, "a versão que cifrava o corpo inteiro"),
        (4, 3, "versão que ainda não existe"),
        (6, 64, "tamanho do cabeçalho"),
        (36, 1, "pacote do codec"),
        (40, 9, "papel"),
        (41, 3, "codec"),
        (42, 4, "tipo numérico"),
        (43, 2, "marca"),
        (108, 1, "reservado"),
        (123, 1, "reservado"),
    ] {
        let mut b = bom.bytes().to_vec();
        b[at] = v;
        let crc = crc32c::crc32c(&b[..124]);
        b[124..128].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(
            Block::open(b, None).unwrap_err().code(),
            "JEPA_E_FORMAT",
            "{caso}"
        );
    }
    // Estes o formato prevê, e esperam a decisão do experimento (JEPA-0010-R1).
    for codec in [1, 2] {
        let mut b = bom.bytes().to_vec();
        b[41] = codec;
        let crc = crc32c::crc32c(&b[..124]);
        b[124..128].copy_from_slice(&crc.to_le_bytes());
        let e = Block::open(b, None).unwrap_err();
        assert_eq!(e.code(), "JEPA_E_UNSUPPORTED");
    }
}

// ── shard ───────────────────────────────────────────────────────────────────

fn shard() -> (ShardHeader, Vec<BlockRef>) {
    let h = ShardHeader {
        shard: ShardId::new(1_767_225_600_000_000, [1; 10]),
        epoch: EpochId(3),
        role: Role::Target,
        created_us: 1_767_225_600_000_000,
    };
    let (s, passos) = variado(Dtype::F16);
    let b = bloco(s, &passos);
    let blocos = (1..4u64)
        .map(|i| {
            b.block_ref(BlockAddr {
                shard: h.shard,
                offset: i * 4096,
                len: b.bytes().len() as u64,
                block: b.header().block,
                hash: b.hash(),
            })
        })
        .collect();
    (h, blocos)
}

fn le_rodape(
    h: &ShardHeader,
    offset: u64,
    bytes: &[u8],
) -> Result<Option<Footer>, jepa_types::Error> {
    let corte = bytes.len().saturating_sub(TRAILER_LEN);
    let Some(t) = Trailer::decode(&bytes[corte..], offset + bytes.len() as u64)? else {
        return Ok(None);
    };
    Footer::decode(h, &t, &bytes[..corte]).map(Some)
}

#[test]
fn rodape_vai_e_volta_e_acusa_todo_bit() {
    let (h, blocos) = shard();
    assert_eq!(ShardHeader::decode(&h.encode()).unwrap(), h);
    for n in 0..=blocos.len() {
        let (offset, bytes) = Footer::encode(&h, &blocos[..n]).unwrap();
        assert_eq!(offset, (n as u64 + 1) * 4096);
        let lido = le_rodape(&h, offset, &bytes).unwrap().unwrap();
        assert_eq!(lido.blocks, blocos[..n]);
        for bit in 0..bytes.len() * 8 {
            let mut b = bytes.clone();
            b[bit / 8] ^= 1 << (bit % 8);
            assert!(
                !matches!(le_rodape(&h, offset, &b), Ok(Some(_))),
                "bit {bit} passou"
            );
        }
        for corte in 0..bytes.len() {
            assert!(!matches!(
                le_rodape(&h, offset, &bytes[..corte]),
                Ok(Some(_))
            ));
        }
    }
    let cab = h.encode();
    for bit in 0..cab.len() * 8 {
        let mut b = cab;
        b[bit / 8] ^= 1 << (bit % 8);
        assert!(ShardHeader::decode(&b).is_err(), "bit {bit} passou");
    }
    assert!(ShardHeader::decode(&cab[..SHARD_HEADER_LEN - 1]).is_err());
}

#[test]
fn rodape_hostil_com_soma_certa() {
    let (h, blocos) = shard();
    let (offset, bom) = Footer::encode(&h, &blocos).unwrap();
    let fim = bom.len() - TRAILER_LEN;
    let mut rng = Rng(77);
    let mut aceitos = 0;
    for _ in 0..200_000 {
        let mut b = bom.clone();
        let at = rng.below(b.len());
        b[at] = rng.u64() as u8;
        let crc = crc32c::crc32c(&b[..fim]);
        b[fim + 28..fim + 32].copy_from_slice(&crc.to_le_bytes());
        let crc = crc32c::crc32c(&b[fim..fim + 60]);
        b[fim + 60..].copy_from_slice(&crc.to_le_bytes());
        if let Ok(Some(f)) = le_rodape(&h, offset, &b) {
            aceitos += 1;
            let mut livre = 4096;
            for r in &f.blocks {
                assert!(r.addr.offset >= livre && r.addr.offset % 4096 == 0);
                livre = r.addr.offset + r.addr.len;
                let _ = r.steps();
            }
            assert!(livre <= offset);
        }
    }
    assert!(aceitos > 0);

    // Blocos que não se aceitam nem para gravar.
    let mut trocados = blocos.clone();
    trocados.swap(0, 1);
    assert!(Footer::encode(&h, &trocados).is_err());
    let mut de_outro = blocos.clone();
    de_outro[1].epoch = EpochId(4);
    assert!(Footer::encode(&h, &de_outro).is_err());
    let mut sobrepostos = blocos;
    sobrepostos[0].addr.len = 4097;
    assert!(Footer::encode(&h, &sobrepostos).is_err());
}
