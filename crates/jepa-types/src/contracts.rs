//! As interfaces entre as crates.
//!
//! ```text
//! jepa-types ─┬─ jepa-wal      EventLog, BlockCipher
//!             ├─ jepa-format   bytes do bloco e do shard
//!             ├─ jepa-storage  BlockStore
//!             └─ jepa-catalog  eventos e retrato
//!                     └─ jepa-engine   junta tudo: ordem da escrita,
//!                          │           recuperação, BlockReader, verify
//!                          ├─ jepa-ingest, jepa-index-vector, jepa-replay
//!                          └─ jepa-server
//! ```
//!
//! Uma seta só desce. Quem está em cima não conhece quem está embaixo.

use crate::error::Result;
use crate::ids::{BlockId, BundleId, EpochId, Lsn, ShardId, TrajectoryId};
use crate::space::Role;
use crate::step::StepData;
use crate::wire::{Dec, Enc};
use std::fmt::Debug;
use std::ops::Range;

/// Um registro lido do log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogRecord<'a> {
    pub lsn: Lsn,
    /// Quando foi gravado: milissegundos desde 1970 nos 48 bits altos e um
    /// contador nos 16 baixos. Nunca recua de um registro para o seguinte.
    pub hlc: u64,
    /// O que é, dito por quem gravou. O log não interpreta.
    pub kind: u16,
    pub payload: &'a [u8],
}

/// O log: o único ponto de commit. Implementado por `jepa-wal`.
///
/// Só carrega bytes. Nada existe antes do `append`, e nada está confirmado antes
/// do `sync`.
pub trait EventLog: Send + Sync + Debug {
    /// Acrescenta um registro **sem esperar o disco**. Ou entra inteiro, ou dá
    /// erro e o log fica como estava.
    fn append(&self, kind: u16, payload: &[u8]) -> Result<Lsn>;

    /// Volta quando `upto` e tudo antes dele estão no disco. Um `fsync` serve a
    /// todos os que esperam. Se um `fsync` falhar, este log não aceita mais
    /// escrita até ser reaberto.
    fn sync(&self, upto: Lsn) -> Result<()>;

    /// O último LSN acrescentado; zero se vazio.
    fn head(&self) -> Lsn;

    /// O último LSN confirmado no disco.
    fn durable(&self) -> Lsn;

    /// Lê em ordem, de `from` (incluído) até o último registro no começo da
    /// chamada. Para quando `f` devolver erro, e devolve esse erro.
    fn read_from(&self, from: Lsn, f: &mut dyn FnMut(LogRecord<'_>) -> Result<()>) -> Result<()>;
}

/// Um arquivo de blocos tem uma época e um papel só.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShardKey {
    pub epoch: EpochId,
    pub role: Role,
}

/// Onde um bloco está.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockAddr {
    pub shard: ShardId,
    /// Múltiplo de [`crate::limits::BLOCK_ALIGN`].
    pub offset: u64,
    /// Cabeçalho mais corpo, sem o preenchimento até o próximo bloco.
    pub len: u64,
}

/// O que o log guarda de cada bloco: basta para achar, conferir e filtrar sem
/// abrir o arquivo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockRef {
    pub addr: BlockAddr,
    pub trajectory: TrajectoryId,
    pub epoch: EpochId,
    pub role: Role,
    pub bundle: BundleId,
    pub first_step: u32,
    pub step_count: u16,
    /// Passos do bloco sem nenhum *patch* presente (buraco de captura).
    pub gap_steps: u16,
    pub min_ts_capture_us: i64,
    pub max_ts_capture_us: i64,
    pub block_id: BlockId,
    /// BLAKE3 do cabeçalho mais o corpo, como gravados.
    pub hash: [u8; 32],
}

impl BlockRef {
    /// Bytes de um `BlockRef` codificado.
    pub const ENCODED_LEN: usize = 24 + 8 + 4 + 1 + 4 + 4 + 2 + 2 + 8 + 8 + 16 + 32;

    pub fn steps(&self) -> Range<u32> {
        self.first_step..self.first_step + self.step_count as u32
    }

    pub fn encode(&self, e: &mut Enc) {
        e.u64(self.addr.shard.0)
            .u64(self.addr.offset)
            .u64(self.addr.len)
            .u64(self.trajectory.0)
            .u32(self.epoch.0)
            .u8(self.role.code())
            .u32(self.bundle.0)
            .u32(self.first_step)
            .u16(self.step_count)
            .u16(self.gap_steps)
            .i64(self.min_ts_capture_us)
            .i64(self.max_ts_capture_us)
            .raw(&self.block_id.0)
            .raw(&self.hash);
    }

    pub fn decode(d: &mut Dec<'_>) -> Result<Self> {
        Ok(Self {
            addr: BlockAddr {
                shard: ShardId(d.u64()?),
                offset: d.u64()?,
                len: d.u64()?,
            },
            trajectory: TrajectoryId(d.u64()?),
            epoch: EpochId(d.u32()?),
            role: Role::from_code(d.u8()?)?,
            bundle: BundleId(d.u32()?),
            first_step: d.u32()?,
            step_count: d.u16()?,
            gap_steps: d.u16()?,
            min_ts_capture_us: d.i64()?,
            max_ts_capture_us: d.i64()?,
            block_id: BlockId(d.array()?),
            hash: d.array()?,
        })
    }
}

/// Os arquivos de blocos. Implementado por `jepa-storage`.
///
/// Não decide o que existe: grava onde mandam e lê o que pedem. Um endereço que
/// o log não nomeou é lixo, e some na próxima abertura.
pub trait BlockStore: Send + Sync + Debug {
    /// Acrescenta ao arquivo aberto de `key`, criando outro se não houver ou se
    /// o aberto já passou do tamanho alvo. Não espera o disco. Uma falha no meio
    /// não deixa nada que atrapalhe a escrita seguinte.
    fn append(&self, key: ShardKey, bytes: &[u8]) -> Result<BlockAddr>;

    /// Volta quando o que foi acrescentado a estes arquivos está no disco,
    /// inclusive o nome de um arquivo recém-criado. Um erro daqui é definitivo:
    /// a instância não aceita mais escrita.
    fn sync(&self, shards: &[ShardId]) -> Result<()>;

    /// Lê `len` bytes a partir de `pos` **dentro do bloco**.
    fn read(&self, addr: &BlockAddr, pos: u64, len: usize) -> Result<Vec<u8>>;
}

/// A cifra do corpo de um bloco, com a chave de uma trajetória. Implementada por
/// `jepa-wal`. O `jepa-format` recebe isto e não sabe de onde a chave vem.
pub trait BlockCipher: Send + Sync {
    /// Bytes que a cifra acrescenta ao corpo.
    fn overhead(&self) -> usize;
    /// Cifra no lugar. `aad` é autenticado junto, e não é cifrado.
    fn seal(&self, nonce: &[u8; 12], aad: &[u8], body: &mut Vec<u8>) -> Result<()>;
    /// Abre no lugar. Falha se qualquer bit do corpo, do `nonce` ou do `aad`
    /// tiver mudado.
    fn open(&self, nonce: &[u8; 12], aad: &[u8], body: &mut Vec<u8>) -> Result<()>;
}

/// O que ler de cada passo. Resumo, ação e estado do corpo ficam juntos no começo
/// do bloco: pedir só eles não lê os *patches*.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Want {
    pub patches: bool,
    pub summary: bool,
    pub action: bool,
    pub proprio: bool,
}

impl Want {
    pub const ALL: Want = Want {
        patches: true,
        summary: true,
        action: true,
        proprio: true,
    };
    pub const SUMMARY: Want = Want {
        patches: false,
        summary: true,
        action: false,
        proprio: false,
    };
}

/// Lê passos já confirmados, decifrando e conferindo. Implementado por
/// `jepa-engine`; quem indexa, amostra ou serve só precisa disto.
pub trait BlockReader: Send + Sync + Debug {
    /// Passos `steps`, contados na **trajetória**, que têm de estar todos no
    /// bloco. Nunca devolve um passo que não conferiu.
    fn read_steps(&self, block: &BlockRef, steps: Range<u32>, want: Want) -> Result<Vec<StepData>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_ref_vai_e_volta() {
        let b = BlockRef {
            addr: BlockAddr {
                shard: ShardId(3),
                offset: 8192,
                len: 99,
            },
            trajectory: TrajectoryId(7),
            epoch: EpochId(2),
            role: Role::Target,
            bundle: BundleId(1),
            first_step: 16,
            step_count: 16,
            gap_steps: 1,
            min_ts_capture_us: -5,
            max_ts_capture_us: 9,
            block_id: BlockId::new(1_700_000_000_000_000, [1; 10]),
            hash: [4; 32],
        };
        let mut e = Enc::new();
        b.encode(&mut e);
        assert_eq!(e.len(), BlockRef::ENCODED_LEN);
        let v = e.into_vec();
        let mut d = Dec::new(&v, "bloco");
        assert_eq!(BlockRef::decode(&mut d).unwrap(), b);
        d.finish().unwrap();
        assert_eq!(b.steps(), 16..32);
    }
}
