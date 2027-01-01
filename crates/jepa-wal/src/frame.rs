//! O quadro: um registro do log como fica no arquivo.
//!
//! ```text
//!  0  u32  payload_len
//!  4  u32  crc32c, de tudo menos ele mesmo
//!  8  u64  lsn
//! 16  u64  durable: o último LSN que já estava no disco quando este foi escrito
//! 24  u64  hlc
//! 32  u16  kind
//! 34  u16  flags, zero
//! 36  u32  reservado, zero
//! 40  payload
//! ```
//!
//! O campo `durable` é o que separa as duas coisas que um quadro ilegível pode
//! ser. Se um quadro íntegro **posterior** diz que o ilegível já estava no disco,
//! ele foi confirmado e se estragou: é corrupção, e o log se recusa a abrir. Se
//! nenhum diz, ele podia estar ainda a caminho quando a energia caiu.

use jepa_types::limits::MAX_RECORD_BYTES;

pub const HEADER: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame<'a> {
    pub lsn: u64,
    pub durable: u64,
    pub hlc: u64,
    pub kind: u16,
    pub payload: &'a [u8],
    /// Bytes do quadro inteiro.
    pub len: usize,
}

/// Por que um quadro não pôde ser lido.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bad {
    /// O que há não chega ao fim do quadro: pede `need` bytes ao todo.
    Short { need: usize },
    /// Os bytes estão todos aí, e não conferem.
    Wrong,
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

pub fn u64_at(b: &[u8], i: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[i..i + 8]);
    u64::from_le_bytes(a)
}

fn crc(frame: &[u8]) -> u32 {
    crc32c::crc32c_append(crc32c::crc32c(&frame[..4]), &frame[8..])
}

pub fn encode(lsn: u64, durable: u64, hlc: u64, kind: u16, payload: &[u8]) -> Vec<u8> {
    debug_assert!(payload.len() <= MAX_RECORD_BYTES);
    let mut v = Vec::with_capacity(HEADER + payload.len());
    v.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    v.extend_from_slice(&[0; 4]);
    v.extend_from_slice(&lsn.to_le_bytes());
    v.extend_from_slice(&durable.to_le_bytes());
    v.extend_from_slice(&hlc.to_le_bytes());
    v.extend_from_slice(&kind.to_le_bytes());
    v.extend_from_slice(&[0; 6]);
    v.extend_from_slice(payload);
    let c = crc(&v);
    v[4..8].copy_from_slice(&c.to_le_bytes());
    v
}

/// Lê o quadro que começa em `b[0]`. Função pura: nenhuma entrada causa pânico
/// nem alocação.
pub fn decode(b: &[u8]) -> Result<Frame<'_>, Bad> {
    if b.len() < HEADER {
        return Err(Bad::Short { need: HEADER });
    }
    let n = u32_at(b, 0) as usize;
    if n > MAX_RECORD_BYTES {
        return Err(Bad::Wrong);
    }
    let len = HEADER + n;
    if b.len() < len {
        return Err(Bad::Short { need: len });
    }
    let b = &b[..len];
    if crc(b) != u32_at(b, 4) || b[34..HEADER].iter().any(|x| *x != 0) {
        return Err(Bad::Wrong);
    }
    Ok(Frame {
        lsn: u64_at(b, 8),
        durable: u64_at(b, 16),
        hlc: u64_at(b, 24),
        kind: u16::from_le_bytes([b[32], b[33]]),
        payload: &b[HEADER..],
        len,
    })
}

/// O que fazer com os bytes que vão do primeiro quadro ilegível até o fim do
/// arquivo.
#[derive(Debug, PartialEq, Eq)]
pub enum Tail {
    /// Nada confirmado se perde cortando aqui.
    Cut(&'static str),
    /// Havia algo confirmado aqui.
    Corrupt(String),
}

/// Classifica `rest`. O quadro que começa nele devia ter o LSN `expected`.
///
/// `past_mark`: `Some(true)` quando a marca de durabilidade diz que tudo o que um
/// `fsync` já tinha devolvido vem antes de `rest`; `None` quando não há marca para
/// este segmento. A marca abaixo do rasgo é tratada por quem chama.
pub fn classify(rest: &[u8], expected: u64, past_mark: Option<bool>) -> Tail {
    // Um quadro íntegro mais à frente que declare `expected` já no disco. O número
    // de quadros que cabem limita os LSN que fazem sentido.
    let most = (rest.len() / HEADER) as u64;
    for p in 1..=rest.len().saturating_sub(HEADER) {
        let lsn = u64_at(rest, p + 8);
        if lsn.checked_sub(expected).is_none_or(|k| k == 0 || k > most)
            || u64_at(rest, p + 16) < expected
        {
            continue;
        }
        if decode(&rest[p..]).is_ok() {
            return Tail::Corrupt(format!(
                "o registro {expected} está ilegível, e o registro {lsn}, {p} bytes depois, diz \
                 que ele já estava no disco"
            ));
        }
    }
    match (past_mark, decode(rest)) {
        (Some(true), _) => Tail::Cut("a escrita não chegou a ser confirmada"),
        // Sem marca, só um quadro que passa do fim do arquivo é, com certeza,
        // uma escrita que não acabou.
        (_, Err(Bad::Short { .. })) => Tail::Cut("a escrita foi interrompida no meio"),
        _ => Tail::Corrupt(format!(
            "o registro {expected} está inteiro no arquivo e não confere: estragou-se depois de \
             gravado"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn vai_e_volta(lsn in 1u64.., durable: u64, hlc: u64, kind: u16,
                       p in proptest::collection::vec(any::<u8>(), 0..300)) {
            let v = encode(lsn, durable, hlc, kind, &p);
            let f = decode(&v).unwrap();
            prop_assert_eq!((f.lsn, f.durable, f.hlc, f.kind, f.payload, f.len),
                            (lsn, durable, hlc, kind, &p[..], v.len()));
        }

        #[test]
        fn qualquer_bit_trocado_e_visto(p in proptest::collection::vec(any::<u8>(), 0..64),
                                       onde: proptest::sample::Index, bit in 0u8..8) {
            let mut v = encode(7, 6, 1, 2, &p);
            let i = onde.index(v.len());
            v[i] ^= 1 << bit;
            prop_assert!(decode(&v).is_err());
        }

        #[test]
        fn lixo_nao_derruba(v in proptest::collection::vec(any::<u8>(), 0..200), lsn: u64) {
            let _ = decode(&v);
            let _ = classify(&v, lsn, None);
            let _ = classify(&v, lsn, Some(true));
        }
    }

    #[test]
    fn zeros_nao_sao_um_quadro() {
        assert_eq!(decode(&[0; 4096]), Err(Bad::Wrong));
    }

    /// As duas perguntas opostas: o mesmo estrago é cauda se ninguém o confirmou,
    /// e corrupção se alguém confirmou.
    #[test]
    fn jepa_0011_r1_o_quadro_seguinte_diz_se_o_ilegivel_estava_confirmado() {
        let mut ruim = encode(5, 4, 1, 0, b"abc");
        ruim[HEADER] ^= 1;

        let mut nao_confirmado = ruim.clone();
        nao_confirmado.extend(encode(6, 4, 2, 0, b"def"));
        assert!(matches!(
            classify(&nao_confirmado, 5, Some(true)),
            Tail::Cut(_)
        ));

        let mut confirmado = ruim.clone();
        confirmado.extend(encode(6, 5, 2, 0, b"def"));
        assert!(matches!(
            classify(&confirmado, 5, Some(true)),
            Tail::Corrupt(_)
        ));

        // O tamanho estragado não esconde o que vem depois.
        let mut comprimento = confirmado.clone();
        comprimento[2] = 0xff;
        assert!(matches!(
            classify(&comprimento, 5, Some(true)),
            Tail::Corrupt(_)
        ));
        // Sem marca: só o que passa do fim do arquivo é cortado.
        assert!(matches!(classify(&ruim, 5, None), Tail::Corrupt(_)));
        let inteiro = encode(5, 4, 1, 0, b"abcdef");
        assert!(matches!(
            classify(&inteiro[..HEADER + 2], 5, None),
            Tail::Cut(_)
        ));
        // Um registro de outra história não conta.
        let mut outra = ruim;
        outra.extend(encode(900, 899, 2, 0, b"def"));
        assert!(matches!(classify(&outra, 5, Some(true)), Tail::Cut(_)));
    }
}
