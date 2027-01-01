//! Conferência completa de um shard.

use crate::files::{read_shard_header, Storage};
use jepa_format::{Block, BlockHeader};
use jepa_types::{BlockId, BlockRef, Error, Result, ShardId};
use std::collections::HashMap;

/// Algo errado em um shard. `block` diz qual bloco, se for de um só.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    pub shard: ShardId,
    pub block: Option<BlockId>,
    pub error: Error,
}

/// O resultado de [`Storage::check_shard`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ShardCheck {
    /// Blocos confirmados que foram conferidos, com ou sem problema.
    pub blocks: u64,
    pub bytes: u64,
    /// Blocos cifrados: deles se confere o BLAKE3 e o cabeçalho, mas não o que há
    /// dentro, que só se abre com a chave.
    pub encrypted: u64,
    pub sealed: bool,
    pub problems: Vec<Problem>,
}

impl Storage {
    /// Lê tudo e confere: o cabeçalho e o rodapé do shard; o BLAKE3 de cada bloco
    /// confirmado; que o bloco é o que o log diz; e, em claro, cada passo. Não para
    /// no primeiro problema, e não conserta nada.
    pub fn check_shard(&self, shard: ShardId, confirmed: &[BlockRef]) -> ShardCheck {
        let mut c = ShardCheck::default();
        let mut problems = Vec::new();
        let mut problem = |block: Option<BlockId>, error: Error| {
            problems.push(Problem {
                shard,
                block,
                error,
            });
        };
        let corrupt = |d: &str| Error::Corrupt(d.to_owned());

        let header = self
            .0
            .file(shard)
            .and_then(|f| read_shard_header(&*f, shard));
        match &header {
            Err(e) => problem(None, e.clone()),
            Ok(h) => {
                let fora = |b: &&BlockRef| (b.epoch, b.role) != (h.epoch, h.role);
                for b in confirmed.iter().filter(fora) {
                    problem(
                        Some(b.addr.block),
                        corrupt("o shard é de outra época ou papel"),
                    );
                }
                match self.footer(shard) {
                    Err(e) => problem(None, e),
                    Ok(None) => {}
                    Ok(Some(f)) => {
                        c.sealed = true;
                        // Pelo lugar, e não procurando um a um: um shard pode ter
                        // centenas de milhares de blocos.
                        let listed: HashMap<u64, &BlockRef> =
                            f.blocks.iter().map(|b| (b.addr.offset, b)).collect();
                        let missing = |b: &&BlockRef| listed.get(&b.addr.offset) != Some(b);
                        for b in confirmed.iter().filter(missing) {
                            problem(
                                Some(b.addr.block),
                                corrupt("o rodapé não lista este bloco como o log o descreve"),
                            );
                        }
                    }
                }
            }
        }
        for b in confirmed {
            c.blocks += 1;
            c.bytes += b.addr.len;
            match self.check_block(b) {
                Ok(encrypted) => c.encrypted += encrypted as u64,
                Err(e) => problem(Some(b.addr.block), e),
            }
        }
        c.problems = problems;
        c
    }

    /// Devolve se o bloco é cifrado.
    fn check_block(&self, b: &BlockRef) -> Result<bool> {
        let bytes = self.read_raw(&b.addr)?;
        let h = BlockHeader::decode(&bytes)?;
        let no_bloco = (
            (h.block, h.trajectory, h.epoch, h.role, h.bundle),
            (h.first_step, h.step_count),
            (h.min_ts_capture_us, h.max_ts_capture_us),
        );
        let no_log = (
            (b.addr.block, b.trajectory, b.epoch, b.role, b.bundle),
            (b.first_step, b.step_count),
            (b.min_ts_capture_us, b.max_ts_capture_us),
        );
        if no_bloco != no_log {
            return Err(Error::Corrupt("o bloco não é o que o log descreve".into()));
        }
        if h.encrypted {
            return Ok(true);
        }
        let block = Block::open(bytes, None)?;
        block.verify()?;
        let buracos = block.entries().iter().filter(|e| e.is_gap()).count();
        if buracos != b.gap_steps as usize {
            return Err(Error::Corrupt("os buracos não são os que o log diz".into()));
        }
        Ok(false)
    }
}
