//! O cabeçalho de um segmento, que é um arquivo do log.
//!
//! ```text
//!   0  "JPL1"
//!   4  u16  versão, 1
//!   6  u16  header_len, 128
//!   8  [16] db_id
//!  24  u64  número do segmento, a partir de 1
//!  32  u64  primeiro LSN
//!  40  u64  bytes do segmento anterior; 0 no primeiro
//!  48  [32] corrente até o registro anterior ao primeiro
//!  80  u64  hlc da criação
//!  88  zeros
//! 124  u32  crc32c dos bytes 0 a 123
//! ```
//!
//! A **corrente** é `c[n] = BLAKE3(c[n-1] ‖ quadro n)`, começando em
//! `BLAKE3("jepadb.log.v1\0" ‖ db_id)`. O CRC vê o acidente; a corrente vê também
//! quem trocou um registro antigo e refez o CRC, porque o cabeçalho de todos os
//! segmentos seguintes deixa de bater.

use crate::frame::u64_at;
use jepa_types::{Error, Result};
use std::path::Path;

pub const HEADER: usize = 128;
const MAGIC: [u8; 4] = *b"JPL1";
const VERSION: u16 = 1;
const EXT: &str = ".jpl";

pub type Chain = [u8; 32];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentHeader {
    pub db_id: [u8; 16],
    pub number: u64,
    pub first_lsn: u64,
    pub prev_len: u64,
    pub chain: Chain,
    pub created_hlc: u64,
}

pub fn first_chain(db_id: &[u8; 16]) -> Chain {
    let mut h = blake3::Hasher::new();
    h.update(b"jepadb.log.v1\0").update(db_id);
    *h.finalize().as_bytes()
}

pub fn next_chain(chain: &Chain, frame: &[u8]) -> Chain {
    let mut h = blake3::Hasher::new();
    h.update(chain).update(frame);
    *h.finalize().as_bytes()
}

impl SegmentHeader {
    pub fn encode(&self) -> [u8; HEADER] {
        let mut b = [0u8; HEADER];
        b[..4].copy_from_slice(&MAGIC);
        b[4..6].copy_from_slice(&VERSION.to_le_bytes());
        b[6..8].copy_from_slice(&(HEADER as u16).to_le_bytes());
        b[8..24].copy_from_slice(&self.db_id);
        b[24..32].copy_from_slice(&self.number.to_le_bytes());
        b[32..40].copy_from_slice(&self.first_lsn.to_le_bytes());
        b[40..48].copy_from_slice(&self.prev_len.to_le_bytes());
        b[48..80].copy_from_slice(&self.chain);
        b[80..88].copy_from_slice(&self.created_hlc.to_le_bytes());
        let c = crc32c::crc32c(&b[..124]);
        b[124..].copy_from_slice(&c.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8], path: &Path) -> Result<Self> {
        let erro = |s: &str| Error::Corrupt(format!("{}: {s}", path.display()));
        let b = b
            .get(..HEADER)
            .ok_or_else(|| erro("o cabeçalho está cortado"))?;
        if b[..4] != MAGIC {
            return Err(Error::Format(format!(
                "{} não é um segmento do log do JEPADB",
                path.display()
            )));
        }
        let version = u16::from_le_bytes([b[4], b[5]]);
        if b[124..] != crc32c::crc32c(&b[..124]).to_le_bytes() {
            return Err(erro("o cabeçalho não confere"));
        }
        if version != VERSION || u16::from_le_bytes([b[6], b[7]]) as usize != HEADER {
            return Err(Error::Format(format!(
                "{}: versão {version} do log; este programa lê a {VERSION}",
                path.display()
            )));
        }
        if b[88..124].iter().any(|x| *x != 0) {
            return Err(Error::Format(format!(
                "{}: campo reservado em uso",
                path.display()
            )));
        }
        let mut db_id = [0u8; 16];
        db_id.copy_from_slice(&b[8..24]);
        let mut chain = [0u8; 32];
        chain.copy_from_slice(&b[48..80]);
        Ok(Self {
            db_id,
            number: u64_at(b, 24),
            first_lsn: u64_at(b, 32),
            prev_len: u64_at(b, 40),
            chain,
            created_hlc: u64_at(b, 80),
        })
    }
}

pub fn file_name(number: u64) -> String {
    format!("{number:020}{EXT}")
}

/// O número do segmento, se o nome for de um.
pub fn parse_name(path: &Path) -> Option<u64> {
    let n = path.file_name()?.to_str()?.strip_suffix(EXT)?;
    (n.len() == 20 && n.bytes().all(|c| c.is_ascii_digit()))
        .then(|| n.parse().ok())
        .flatten()
}
