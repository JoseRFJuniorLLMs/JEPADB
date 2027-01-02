//! A compactação: libera o espaço de bloco apagado e de trilha aposentada.
//!
//! Um shard não muda depois de selado, então os bytes mortos só saem com o arquivo
//! inteiro. Aqui os blocos vivos de arquivos quase mortos são copiados, byte a
//! byte, para um arquivo novo, e um evento troca os endereços. A ordem é a de toda
//! escrita: **arquivo primeiro, evento depois**. Uma queda no meio deixa o bloco no
//! endereço antigo e uma cópia sem nome, que não existe para ninguém.
//!
//! O arquivo novo é só das cópias, e quem grava não espera por elas: com o arquivo e a
//! tranca da gravação, um robô esperava mais de um segundo pela resposta. Também
//! separa o que durou do que acabou de chegar, e o que durou se copia menos vezes.
//!
//! O arquivo antigo fica até o último retrato que o cita ser solto: quem está lendo
//! não percebe nada.

use crate::engine::{lock, Db};
use jepa_catalog::{Draft, Event, TrackKey};
use jepa_format::shard::{FOOTER_ENTRY_LEN, SHARD_HEADER_LEN, TRAILER_LEN};
use jepa_types::limits::{BLOCK_ALIGN, MAX_BLOCKS_PER_COMMIT};
use jepa_types::{BlockRef, Error, Result, ShardId};
use std::collections::{BTreeMap, BTreeSet};

/// O que a compactação fez.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Compacted {
    /// Arquivos que tinham bytes mortos bastantes.
    pub shards: Vec<ShardId>,
    pub moved_blocks: u64,
    pub moved_bytes: u64,
    /// Blocos que não se conseguiu ler. Continuam onde estavam, e seguram o arquivo
    /// deles. **É perda de dado confirmado**: quem chama tem de mostrar.
    pub unreadable: Vec<(BlockRef, Error)>,
    /// A coleta que veio depois. O que um retrato em uso ainda cita sai na próxima.
    pub collected: jepa_storage::Collected,
}

pub(crate) fn run(db: &Db, min_dead: f64) -> Result<Compacted> {
    if !(min_dead > 0.0 && min_dead <= 1.0) {
        return Err(Error::Invalid(format!(
            "a parte morta vai de 0 a 1, sem o 0, e veio {min_dead}"
        )));
    }
    let _t = lock(&db.tidying);
    let mut out = Compacted::default();
    let blocks = candidates(db, min_dead, &mut out)?;
    let mut rest = &blocks[..];
    while !rest.is_empty() {
        // Um arquivo de cópias por época e papel, e do tamanho dos outros.
        let (first, max) = (rest[0], db.storage.options().shard_max_bytes);
        let mut bytes = 0;
        let n = rest
            .iter()
            .take_while(|b| {
                let room = bytes == 0 || bytes + b.addr.len <= max;
                bytes += b.addr.len;
                room && (b.epoch, b.role) == (first.epoch, first.role)
            })
            .count();
        let (group, next) = rest.split_at(n);
        db.move_group(group, &mut out)?;
        rest = next;
    }
    out.collected = db.collect()?;
    Ok(out)
}

/// Os blocos vivos dos arquivos selados em que a parte morta passa de `min_dead`.
fn candidates(db: &Db, min_dead: f64, out: &mut Compacted) -> Result<Vec<BlockRef>> {
    let snap = db.published();
    // O enchimento que alinha o bloco seguinte não é desperdício que se recupere:
    // contá-lo como morto faria copiar blocos pequenos para sempre.
    let mut live: BTreeMap<ShardId, u64> = BTreeMap::new();
    for b in snap.blocks() {
        let a = &b.block.addr;
        *live.entry(a.shard).or_default() += a.len.next_multiple_of(BLOCK_ALIGN);
    }
    for s in db.storage.shards()? {
        // Sem nenhum vivo, a coleta resolve sozinha.
        let Some(&live) = live.get(&s.shard) else {
            continue;
        };
        let is_dead = |room: u64| 1.0 - live as f64 / room as f64 >= min_dead;
        // Primeiro a conta por alto, que não lê o arquivo.
        if !is_dead(s.bytes) {
            continue;
        }
        // Sem rodapé, ainda recebe blocos.
        let Some(footer) = db.storage.footer(s.shard)? else {
            continue;
        };
        let around = SHARD_HEADER_LEN + TRAILER_LEN + footer.blocks.len() * FOOTER_ENTRY_LEN;
        if is_dead(s.bytes.saturating_sub(around as u64).max(1)) {
            out.shards.push(s.shard);
        }
    }
    let chosen: BTreeSet<ShardId> = out.shards.iter().copied().collect();
    let all = snap.blocks().map(|b| b.block);
    Ok(all.filter(|b| chosen.contains(&b.addr.shard)).collect())
}

impl Db {
    /// Copia um grupo para um arquivo novo, e troca os endereços.
    fn move_group(&self, group: &[BlockRef], out: &mut Compacted) -> Result<()> {
        // Depois de um `fsync` com erro não se sabe o que ficou no disco. Os outros
        // erros, como o de disco cheio, só deixam o espaço para a próxima vez.
        let failed = |e: Error| match self.storage.broken() {
            Some(_) => self.stop_writing("sincronizar blocos", e),
            None => e,
        };
        self.writable()?;
        let mut copier = self
            .storage
            .copier(group[0].epoch, group[0].role)
            .map_err(failed)?;
        let mut moved = Vec::with_capacity(group.len());
        for b in group {
            // Pode ter sido apagado depois da escolha.
            let now = lock(&self.newest).clone();
            let here = now.block_at(TrackKey::of(b), b.first_step);
            if here.is_none_or(|e| e.block != *b) {
                continue;
            }
            match copier.copy(b) {
                Ok(addr) => moved.push((*b, addr)),
                Err(e @ Error::Corrupt(_)) => out.unreadable.push((*b, e)),
                Err(e) => return Err(failed(e)),
            }
        }
        if moved.is_empty() {
            return Ok(());
        }
        copier.finish().map_err(failed)?;
        for part in moved.chunks(MAX_BLOCKS_PER_COMMIT) {
            let after = {
                let mut newest = lock(&self.newest);
                let mut d = Draft::new(&newest);
                for (b, addr) in part {
                    let swap = Event::BlocksReplaced {
                        track: TrackKey::of(b),
                        remove: vec![b.first_step],
                        add: vec![BlockRef { addr: *addr, ..*b }],
                    };
                    // Apagado enquanto o disco trabalhava: a cópia fica sem nome.
                    if d.push(swap).is_ok() {
                        out.moved_blocks += 1;
                        out.moved_bytes += addr.len;
                    }
                }
                self.append(&mut newest, d)?
            };
            self.settle(after)?;
        }
        Ok(())
    }
}
