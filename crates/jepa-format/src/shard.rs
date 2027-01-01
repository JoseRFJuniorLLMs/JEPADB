//! O arquivo de blocos (SPEC-003, "Shard (formato 1)").
//!
//! ```text
//! 0       cabeçalho de 4.096 bytes
//! 4.096   bloco, bloco, ...   cada um começa em múltiplo de 4.096
//! fim     só quando selado: rodapé (128 bytes por bloco) e fecho de 64 bytes
//! ```
//!
//! O rodapé permite listar e conferir o arquivo sem o catálogo. Quem **decide** o
//! que existe é o log: um bloco listado aqui e sem evento não existe.

use crate::bytes::*;
use crate::{corrupt, unknown};
use jepa_types::limits::{BLOCK_ALIGN, MAX_BLOCK_BYTES, MAX_STEPS_PER_BLOCK};
use jepa_types::{
    BlockAddr, BlockId, BlockRef, BundleId, EpochId, Error, Result, Role, ShardId, TrajectoryId,
};

pub const SHARD_MAGIC: [u8; 4] = *b"JPS1";
pub const TRAILER_MAGIC: [u8; 4] = *b"JPSF";
pub const SHARD_VERSION: u16 = 1;
pub const SHARD_HEADER_LEN: usize = 4096;
pub const FOOTER_ENTRY_LEN: usize = 128;
pub const TRAILER_LEN: usize = 64;

/// Todo bloco de um shard tem a mesma época e o mesmo papel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardHeader {
    pub shard: ShardId,
    pub epoch: EpochId,
    pub role: Role,
    pub created_us: i64,
}

impl ShardHeader {
    pub fn encode(&self) -> [u8; SHARD_HEADER_LEN] {
        let mut b = [0u8; SHARD_HEADER_LEN];
        b[..4].copy_from_slice(&SHARD_MAGIC);
        put_u16(&mut b, 4, SHARD_VERSION);
        put_u16(&mut b, 6, SHARD_HEADER_LEN as u16);
        b[8..24].copy_from_slice(&self.shard.0);
        put_u32(&mut b, 24, self.epoch.0);
        b[28] = self.role.code();
        put_i64(&mut b, 32, self.created_us);
        let crc = crc32c::crc32c(&b[..SHARD_HEADER_LEN - 4]);
        put_u32(&mut b, SHARD_HEADER_LEN - 4, crc);
        b
    }

    pub fn decode(b: &[u8]) -> Result<Self> {
        const W: &str = "cabeçalho do shard";
        let Some(b) = b.get(..SHARD_HEADER_LEN) else {
            return Err(corrupt(W, format!("{} bytes, menos que 4.096", b.len())));
        };
        if b[..4] != SHARD_MAGIC {
            return Err(corrupt(W, "não começa com JPS1"));
        }
        if crc32c::crc32c(&b[..SHARD_HEADER_LEN - 4]) != u32_at(b, SHARD_HEADER_LEN - 4) {
            return Err(corrupt(W, "crc32c não confere"));
        }
        let (versao, tamanho) = (u16_at(b, 4), u16_at(b, 6));
        if versao != SHARD_VERSION || tamanho as usize != SHARD_HEADER_LEN {
            return Err(unknown(W, format!("versão {versao}, {tamanho} bytes")));
        }
        if !all_zero(&b[29..32]) || !all_zero(&b[40..SHARD_HEADER_LEN - 4]) {
            return Err(unknown(W, "campo reservado em uso"));
        }
        Ok(Self {
            shard: ShardId(arr(b, 8)),
            epoch: EpochId(u32_at(b, 24)),
            role: Role::from_code(b[28])?,
            created_us: i64_at(b, 32),
        })
    }
}

/// O fecho de um shard selado: os últimos 64 bytes do arquivo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trailer {
    pub shard: ShardId,
    pub footer_offset: u64,
    pub block_count: u32,
    pub footer_crc32c: u32,
}

impl Trailer {
    pub fn footer_len(&self) -> u64 {
        self.block_count as u64 * FOOTER_ENTRY_LEN as u64
    }

    fn encode(&self) -> [u8; TRAILER_LEN] {
        let mut b = [0u8; TRAILER_LEN];
        b[..4].copy_from_slice(&TRAILER_MAGIC);
        put_u16(&mut b, 4, SHARD_VERSION);
        put_u16(&mut b, 6, TRAILER_LEN as u16);
        put_u64(&mut b, 8, self.footer_offset);
        put_u64(&mut b, 16, self.footer_len());
        put_u32(&mut b, 24, self.block_count);
        put_u32(&mut b, 28, self.footer_crc32c);
        b[32..48].copy_from_slice(&self.shard.0);
        let crc = crc32c::crc32c(&b[..TRAILER_LEN - 4]);
        put_u32(&mut b, TRAILER_LEN - 4, crc);
        b
    }

    /// Lê os últimos [`TRAILER_LEN`] bytes de um arquivo de `file_len` bytes.
    /// `None` quando não é um fecho: o shard está aberto, ou caiu antes de fechar.
    pub fn decode(b: &[u8], file_len: u64) -> Result<Option<Self>> {
        const W: &str = "fecho do shard";
        if b.len() != TRAILER_LEN
            || b[..4] != TRAILER_MAGIC
            || crc32c::crc32c(&b[..TRAILER_LEN - 4]) != u32_at(b, TRAILER_LEN - 4)
        {
            return Ok(None);
        }
        let (versao, tamanho) = (u16_at(b, 4), u16_at(b, 6));
        if versao != SHARD_VERSION || tamanho as usize != TRAILER_LEN || !all_zero(&b[48..60]) {
            return Err(unknown(W, format!("versão {versao}, {tamanho} bytes")));
        }
        let t = Self {
            shard: ShardId(arr(b, 32)),
            footer_offset: u64_at(b, 8),
            block_count: u32_at(b, 24),
            footer_crc32c: u32_at(b, 28),
        };
        let fim = t
            .footer_offset
            .checked_add(t.footer_len())
            .and_then(|v| v.checked_add(TRAILER_LEN as u64));
        if fim != Some(file_len)
            || t.footer_len() != u64_at(b, 16)
            || t.footer_offset < SHARD_HEADER_LEN as u64
            || !t.footer_offset.is_multiple_of(BLOCK_ALIGN)
        {
            return Err(corrupt(
                W,
                "posição e tamanho do rodapé não batem com o arquivo",
            ));
        }
        Ok(Some(t))
    }
}

/// A lista de blocos de um shard selado.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Footer {
    pub blocks: Vec<BlockRef>,
}

impl Footer {
    /// Os bytes do rodapé e do fecho, e onde gravá-los. `blocks` em ordem de
    /// posição, todos do shard `h`.
    pub fn encode(h: &ShardHeader, blocks: &[BlockRef]) -> Result<(u64, Vec<u8>)> {
        check_blocks(h, blocks).map_err(|e| Error::Invalid(e.to_string()))?;
        let Ok(block_count) = u32::try_from(blocks.len()) else {
            return Err(Error::too_large(
                "blocos no shard",
                blocks.len() as u64,
                u32::MAX as u64,
            ));
        };
        let fim = blocks
            .last()
            .map_or(SHARD_HEADER_LEN as u64, |b| b.addr.offset + b.addr.len);
        let footer_offset = align_up(fim, BLOCK_ALIGN);
        let mut out = Vec::with_capacity(blocks.len() * FOOTER_ENTRY_LEN + TRAILER_LEN);
        for b in blocks {
            out.extend_from_slice(&encode_entry(b));
        }
        let t = Trailer {
            shard: h.shard,
            footer_offset,
            block_count,
            footer_crc32c: crc32c::crc32c(&out),
        };
        out.extend_from_slice(&t.encode());
        Ok((footer_offset, out))
    }

    /// `bytes` são os `t.footer_len()` bytes a partir de `t.footer_offset`.
    pub fn decode(h: &ShardHeader, t: &Trailer, bytes: &[u8]) -> Result<Self> {
        const W: &str = "rodapé do shard";
        if t.shard != h.shard {
            return Err(corrupt(W, "é de outro shard"));
        }
        if bytes.len() as u64 != t.footer_len() || crc32c::crc32c(bytes) != t.footer_crc32c {
            return Err(corrupt(W, "crc32c não confere"));
        }
        let blocks = bytes
            .chunks_exact(FOOTER_ENTRY_LEN)
            .map(|b| decode_entry(h, b))
            .collect::<Result<Vec<_>>>()?;
        check_blocks(h, &blocks)?;
        let fim = blocks
            .last()
            .map_or(SHARD_HEADER_LEN as u64, |b| b.addr.offset + b.addr.len);
        if align_up(fim, BLOCK_ALIGN) != t.footer_offset {
            return Err(corrupt(W, "não começa logo depois do último bloco"));
        }
        Ok(Self { blocks })
    }
}

/// Blocos do próprio shard, alinhados, em ordem, sem sobreposição.
fn check_blocks(h: &ShardHeader, blocks: &[BlockRef]) -> Result<()> {
    let mut livre = SHARD_HEADER_LEN as u64;
    for (i, b) in blocks.iter().enumerate() {
        let erro = |d: &str| corrupt("lista de blocos", format!("bloco {i}: {d}"));
        let a = &b.addr;
        if (a.shard, b.epoch, b.role) != (h.shard, h.epoch, h.role) {
            return Err(erro("não é deste shard, época ou papel"));
        }
        if !a.offset.is_multiple_of(BLOCK_ALIGN) || a.offset < livre || a.len > MAX_BLOCK_BYTES {
            return Err(erro("endereço fora do lugar"));
        }
        let Some(fim) = a.offset.checked_add(a.len) else {
            return Err(erro("endereço fora do lugar"));
        };
        if b.step_count == 0
            || b.step_count as usize > MAX_STEPS_PER_BLOCK
            || b.gap_steps > b.step_count
            || b.first_step.checked_add(b.step_count as u32).is_none()
        {
            return Err(erro("passos impossíveis"));
        }
        livre = fim;
    }
    Ok(())
}

fn encode_entry(b: &BlockRef) -> [u8; FOOTER_ENTRY_LEN] {
    let mut o = [0u8; FOOTER_ENTRY_LEN];
    put_u64(&mut o, 0, b.addr.offset);
    put_u64(&mut o, 8, b.addr.len);
    o[16..32].copy_from_slice(&b.addr.block.0);
    o[32..64].copy_from_slice(&b.addr.hash);
    put_u64(&mut o, 64, b.trajectory.0);
    put_u32(&mut o, 72, b.first_step);
    put_u16(&mut o, 76, b.step_count);
    put_u16(&mut o, 78, b.gap_steps);
    put_i64(&mut o, 80, b.min_ts_capture_us);
    put_i64(&mut o, 88, b.max_ts_capture_us);
    put_u32(&mut o, 96, b.bundle.0);
    o
}

fn decode_entry(h: &ShardHeader, b: &[u8]) -> Result<BlockRef> {
    if !all_zero(&b[100..]) {
        return Err(unknown("rodapé do shard", "campo reservado em uso"));
    }
    Ok(BlockRef {
        addr: BlockAddr {
            shard: h.shard,
            offset: u64_at(b, 0),
            len: u64_at(b, 8),
            block: BlockId(arr(b, 16)),
            hash: arr(b, 32),
        },
        trajectory: TrajectoryId(u64_at(b, 64)),
        epoch: h.epoch,
        role: h.role,
        bundle: BundleId(u32_at(b, 96)),
        first_step: u32_at(b, 72),
        step_count: u16_at(b, 76),
        gap_steps: u16_at(b, 78),
        min_ts_capture_us: i64_at(b, 80),
        max_ts_capture_us: i64_at(b, 88),
    })
}
