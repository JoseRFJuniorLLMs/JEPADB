//! A cópia dos blocos para outra pasta, com o banco no ar.
//!
//! Copia só o que o catálogo cita, cada bloco no mesmo lugar do mesmo arquivo: os
//! endereços do log valem na cópia. O que está morto vira buraco. Feita em duas voltas,
//! ela fica com o dado do fim, e não do começo: a primeira leva o grosso, e a segunda o
//! que chegou enquanto isso.

use crate::files::{read_shard_header, Inner, Storage};
use crate::writer::write_footer;
use jepa_format::shard::ShardHeader;
use jepa_types::error::IoContext;
use jepa_types::io::{File, OpenMode};
use jepa_types::{BlockRef, Error, Result, ShardId};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Bytes copiados entre dois `fsync`: quem grava pode estar no mesmo disco.
const SYNC_BYTES: u64 = 8 << 20;

/// O que a cópia levou.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Exported {
    pub shards: u64,
    pub blocks: u64,
    pub bytes: u64,
    /// Blocos que já estavam estragados aqui, e por isso estão estragados lá. **É perda
    /// de dado confirmado**: quem chama tem de mostrar.
    pub damaged: Vec<(BlockRef, Error)>,
}

/// Uma cópia a caminho. Largar sem [`finish`](Self::finish) deixa os arquivos como
/// estão, sem rodapé.
#[derive(Debug)]
pub struct Export {
    from: Storage,
    dir: PathBuf,
    /// O que já foi, por arquivo e por lugar.
    done: BTreeMap<ShardId, BTreeMap<u64, BlockRef>>,
    /// O que não se conseguiu ler: já foi dito, e a segunda volta não tenta outra vez.
    lost: BTreeSet<(ShardId, u64)>,
    out: Exported,
}

impl Storage {
    /// Começa uma cópia para `dir`, que é criada e tem de estar vazia. Enquanto ela
    /// dura, quem chama segura o retrato de onde vêm os blocos.
    pub fn export(&self, dir: &Path) -> Result<Export> {
        let env = &self.0.env;
        env.create_dir(dir).ctx(|| dir.display().to_string())?;
        Ok(Export {
            from: self.clone(),
            dir: dir.to_owned(),
            done: BTreeMap::new(),
            lost: BTreeSet::new(),
            out: Exported::default(),
        })
    }
}

impl Export {
    /// Copia os blocos que ainda não foram. Quem os garante no disco é
    /// [`finish`](Self::finish).
    pub fn add(&mut self, blocks: impl IntoIterator<Item = BlockRef>) -> Result<()> {
        let mut new: BTreeMap<ShardId, Vec<BlockRef>> = BTreeMap::new();
        for b in blocks {
            let had = self.done.get(&b.addr.shard);
            let lost = self.lost.contains(&(b.addr.shard, b.addr.offset));
            if !lost && had.and_then(|d| d.get(&b.addr.offset)) != Some(&b) {
                new.entry(b.addr.shard).or_default().push(b);
            }
        }
        for (shard, mut blocks) in new {
            blocks.sort_unstable_by_key(|b| b.addr.offset);
            self.add_to(shard, &blocks)?;
        }
        Ok(())
    }

    fn inner(&self) -> &Arc<Inner> {
        &self.from.0
    }

    fn path(&self, shard: ShardId) -> PathBuf {
        let p = self.inner().path(shard);
        self.dir.join(p.file_name().unwrap_or_default())
    }

    fn open(&self, shard: ShardId, mode: OpenMode) -> Result<Box<dyn File>> {
        let path = self.path(shard);
        let f = self.inner().env.fs.open(&path, mode);
        f.ctx(|| format!("copiar para {}", path.display()))
    }

    fn add_to(&mut self, shard: ShardId, blocks: &[BlockRef]) -> Result<()> {
        let what = || format!("copiar o shard {shard}");
        let to = if self.done.contains_key(&shard) {
            self.open(shard, OpenMode::ReadWrite)?
        } else {
            let header = match self.header(shard) {
                Ok(h) => h,
                // Sem o arquivo, ou com ele irreconhecível, não há o que copiar.
                Err(e @ (Error::Corrupt(_) | Error::Format(_))) => {
                    let all = blocks.iter().map(|b| (*b, e.clone()));
                    self.out.damaged.extend(all);
                    self.lost
                        .extend(blocks.iter().map(|b| (shard, b.addr.offset)));
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            let to = self.open(shard, OpenMode::CreateNew)?;
            to.write_all_at(0, &header.encode()).ctx(what)?;
            // Mesmo que nenhum bloco dele se leia, o arquivo já existe.
            self.done.entry(shard).or_default();
            to
        };
        let mut loose = 0;
        for b in blocks {
            let bytes = match self.from.read_raw(&b.addr) {
                Ok(bytes) => bytes,
                // Vai como está: o que ainda se lê dele continua se lendo lá.
                Err(e @ Error::Corrupt(_)) => {
                    self.out.damaged.push((*b, e));
                    match self.inner().read(&b.addr, 0..b.addr.len) {
                        Ok(bytes) => bytes,
                        Err(_) => {
                            self.lost.insert((shard, b.addr.offset));
                            continue;
                        }
                    }
                }
                Err(e) => return Err(e),
            };
            to.write_all_at(b.addr.offset, &bytes).ctx(what)?;
            loose += b.addr.len;
            if loose >= SYNC_BYTES {
                to.sync().ctx(what)?;
                loose = 0;
            }
            let of = self.done.entry(shard).or_default();
            of.insert(b.addr.offset, *b);
        }
        Ok(())
    }

    fn header(&self, shard: ShardId) -> Result<ShardHeader> {
        read_shard_header(&*self.inner().file(shard)?, shard)
    }

    /// Copia o que falta de `blocks`, que são **todos** os que a cópia vai ter, tira o
    /// que não está neles, e sela cada arquivo. Daí em diante a pasta abre como
    /// qualquer outra.
    pub fn finish(mut self, blocks: impl IntoIterator<Item = BlockRef>) -> Result<Exported> {
        let mut keep: BTreeMap<ShardId, BTreeMap<u64, BlockRef>> = BTreeMap::new();
        for b in blocks {
            let of = keep.entry(b.addr.shard).or_default();
            of.insert(b.addr.offset, b);
        }
        self.add(keep.values().flat_map(|m| m.values().copied()))?;
        self.out.damaged.retain(|(b, _)| {
            keep.get(&b.addr.shard).and_then(|m| m.get(&b.addr.offset)) == Some(b)
        });

        let what = || format!("terminar a cópia em {}", self.dir.display());
        for (shard, done) in &self.done {
            let Some(live) = keep.get(shard) else {
                let gone = self.inner().env.fs.remove_file(&self.path(*shard));
                gone.ctx(what)?;
                continue;
            };
            let to = self.open(*shard, OpenMode::ReadWrite)?;
            // Apagado ou mudado de lugar durante a cópia: não fica nela.
            for b in done
                .values()
                .filter(|b| live.get(&b.addr.offset) != Some(b))
            {
                let zeros = vec![0; b.addr.len as usize];
                to.write_all_at(b.addr.offset, &zeros).ctx(what)?;
            }
            let end = |b: &BlockRef| b.addr.offset + b.addr.len;
            to.set_len(live.values().map(end).max().unwrap_or(0))
                .ctx(what)?;
            let list: Vec<BlockRef> = live.values().copied().collect();
            write_footer(&*to, &self.header(*shard)?, &list)?;
            to.sync().ctx(what)?;
            self.out.shards += 1;
            self.out.blocks += list.len() as u64;
            self.out.bytes += list.iter().map(|b| b.addr.len).sum::<u64>();
        }
        let dir = self.inner().env.fs.sync_dir(&self.dir);
        dir.ctx(what)?;
        Ok(self.out)
    }
}
