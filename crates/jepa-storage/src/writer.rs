//! Escrita em grupo.

use crate::files::{lock, Inner, Storage};
use jepa_format::shard::{Footer, ShardHeader, SHARD_HEADER_LEN};
use jepa_format::EncodedBlock;
use jepa_types::error::IoContext;
use jepa_types::io::{File, OpenMode};
use jepa_types::limits::BLOCK_ALIGN;
use jepa_types::{BlockAddr, BlockRef, EpochId, Error, Result, Role, ShardId};
use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::Ordering;
use std::sync::Arc;

type Key = (EpochId, Role);

/// Um shard que ainda recebe blocos.
#[derive(Debug)]
struct OpenShard {
    header: ShardHeader,
    file: Arc<dyn File>,
    /// O tamanho do arquivo, sem o enchimento que alinha o bloco seguinte. Tem de
    /// ser o real: voltar a um tamanho maior que ele pede espaço, e é com o disco
    /// cheio que mais se volta.
    end: u64,
    blocks: Vec<BlockRef>,
    /// `end` e número de blocos no começo do grupo atual. `None`: o grupo ainda
    /// não tocou este shard.
    before: Option<(u64, usize)>,
    /// O nome do arquivo já está garantido na pasta?
    named: bool,
}

/// Grava blocos em grupo: [`append`](Self::append) quantos quiser, e um
/// [`sync`](Self::sync) no fim. Só há um por banco.
#[derive(Debug)]
pub struct Writer {
    inner: Arc<Inner>,
    /// Em ordem, para a mesma semente dar as mesmas operações no simulador.
    open: BTreeMap<Key, OpenShard>,
    /// Os endereços do grupo atual, na ordem em que entraram.
    group: Vec<BlockAddr>,
}

impl Drop for Writer {
    fn drop(&mut self) {
        // O que ficou aberto ninguém mais escreve neste processo.
        for s in self.open.values() {
            self.inner.stop_writing(s.header.shard);
        }
        self.inner.has_writer.store(false, Ordering::Release);
    }
}

impl Inner {
    fn stop_writing(&self, shard: ShardId) {
        let agora = self.env.clock.mono_us();
        lock(&self.written).insert(shard, Some(agora));
    }

    /// Volta o arquivo ao tamanho `end`, tirando uma escrita que não valeu. Se não
    /// der, não se sabe mais onde o arquivo acaba, e a escrita para.
    fn undo(&self, f: &dyn File, shard: ShardId, end: u64) -> Result<()> {
        f.set_len(end).map_err(|e| {
            let e = Error::io(format!("desfazer uma escrita no shard {shard}"), &e);
            self.break_writes("não se sabe onde o arquivo acaba", &e);
            e
        })
    }

    fn create_shard(&self, (epoch, role): Key) -> Result<OpenShard> {
        let env = &self.env;
        let created_us = env.clock.wall_us();
        let acaso = env.random().ctx(|| "acaso para o nome do shard".into())?;
        let header = ShardHeader {
            shard: ShardId::new(created_us, acaso),
            epoch,
            role,
            created_us,
        };
        let path = self.path(header.shard);
        // Antes de o arquivo existir, para a coleta nunca o ver sem dono.
        lock(&self.written).insert(header.shard, None);
        let r = env.fs.open(&path, OpenMode::CreateNew).and_then(|f| {
            f.write_all_at(0, &header.encode())
                // Se não sair agora, a próxima coleta tira.
                .inspect_err(|_| drop(env.fs.remove_file(&path)))?;
            Ok(f)
        });
        let file: Arc<dyn File> = match r {
            Ok(f) => f.into(),
            Err(e) => {
                lock(&self.written).remove(&header.shard);
                return Err(Error::io(format!("criar o shard {}", header.shard), &e));
            }
        };
        self.remember(header.shard, file.clone());
        Ok(OpenShard {
            header,
            file,
            end: SHARD_HEADER_LEN as u64,
            blocks: Vec::new(),
            before: None,
            named: false,
        })
    }

    /// Põe um bloco no fim do shard, sem esperar o disco. Se der erro ele não entrou.
    fn put(&self, s: &mut OpenShard, bytes: &[u8], mut block: BlockRef) -> Result<BlockAddr> {
        block.addr.shard = s.header.shard;
        block.addr.offset = s.end.next_multiple_of(BLOCK_ALIGN);
        if let Err(e) = s.file.write_all_at(block.addr.offset, bytes) {
            // Pode ter ficado um pedaço.
            let _ = self.undo(&*s.file, s.header.shard, s.end);
            return Err(Error::io(format!("gravar no shard {}", s.header.shard), &e));
        }
        s.before.get_or_insert((s.end, s.blocks.len()));
        s.end = block.addr.offset + bytes.len() as u64;
        s.blocks.push(block);
        Ok(block.addr)
    }

    /// Escreve o rodapé e garante o arquivo. Daí em diante ele não muda.
    fn seal(&self, s: &OpenShard) -> Result<()> {
        let shard = s.header.shard;
        if let Err(e) = write_footer(&*s.file, &s.header, &s.blocks) {
            // Sem espaço, por exemplo: o shard segue aberto e inteiro.
            self.undo(&*s.file, shard, s.end)?;
            return Err(e);
        }
        self.sync_or_break(format!("selar o shard {shard}"), s.file.sync())
    }

    fn sync_names(&self) -> Result<()> {
        let r = self.env.fs.sync_dir(&self.dir);
        self.sync_or_break(format!("sincronizar {}", self.dir.display()), r)
    }

    /// Um `fsync`. Se falhar, a escrita para.
    fn sync_or_break(&self, what: String, r: io::Result<()>) -> Result<()> {
        r.map_err(|e| {
            let e = Error::io(what, &e);
            self.break_writes("não se sabe o que ficou no disco", &e);
            e
        })
    }
}

impl Writer {
    pub(crate) fn new(inner: Arc<Inner>) -> Self {
        Self {
            inner,
            open: BTreeMap::new(),
            group: Vec::new(),
        }
    }

    /// Blocos no grupo atual, ainda sem [`sync`](Self::sync).
    pub fn pending(&self) -> usize {
        self.group.len()
    }

    /// Junta um bloco ao grupo, no shard aberto da época e do papel dele. Não
    /// espera o disco. Se der erro o bloco não entrou, e os anteriores do grupo
    /// continuam valendo.
    pub fn append(&mut self, block: &EncodedBlock) -> Result<()> {
        let addr = BlockAddr {
            // O lugar se sabe lá dentro.
            shard: ShardId::default(),
            offset: 0,
            len: block.bytes().len() as u64,
            block: block.header().block,
            hash: block.hash(),
        };
        let block_ref = block.block_ref(addr);
        let inner = self.inner.clone();
        inner.check_writable()?;
        let s = self.shard_for((block_ref.epoch, block_ref.role))?;
        let addr = inner.put(s, block.bytes(), block_ref)?;
        self.group.push(addr);
        Ok(())
    }

    /// O shard que recebe os blocos de `key`. Um grupo nunca é partido por um
    /// selo: a troca de arquivo só acontece no primeiro bloco do grupo ali.
    fn shard_for(&mut self, key: Key) -> Result<&mut OpenShard> {
        let max = self.inner.opts.shard_max_bytes;
        if self
            .open
            .get(&key)
            .is_some_and(|s| s.before.is_none() && s.end >= max)
        {
            self.seal(key)?;
        }
        if !self.open.contains_key(&key) {
            let novo = self.inner.create_shard(key)?;
            self.open.insert(key, novo);
        }
        let s = self.open.get_mut(&key);
        s.ok_or_else(|| Error::Invalid("sem shard aberto".into()))
    }

    /// Espera o disco ter todo o grupo, com um `fsync` por shard tocado, e devolve
    /// os endereços na ordem dos [`append`](Self::append). É só agora que um evento
    /// pode nomeá-los.
    ///
    /// Se falhar, nenhum bloco do grupo vale, e a escrita para até reabrir o banco:
    /// depois de um `fsync` com erro não se sabe o que está no disco.
    pub fn sync(&mut self) -> Result<Vec<BlockAddr>> {
        let inner = &self.inner;
        inner.check_writable()?;
        let tocados = || self.open.values().filter(|s| s.before.is_some());
        for s in tocados() {
            inner.sync_or_break(
                format!("sincronizar o shard {}", s.header.shard),
                s.file.sync(),
            )?;
        }
        if tocados().any(|s| !s.named) {
            inner.sync_names()?;
        }
        for s in self.open.values_mut() {
            s.named |= s.before.take().is_some();
        }
        Ok(std::mem::take(&mut self.group))
    }

    /// Desiste do grupo atual. O que já foi sincronizado antes não muda.
    pub fn rollback(&mut self) -> Result<()> {
        self.group.clear();
        for s in self.open.values_mut() {
            if let Some((end, blocks)) = s.before.take() {
                s.end = end;
                s.blocks.truncate(blocks);
                self.inner.undo(&*s.file, s.header.shard, end)?;
            }
        }
        Ok(())
    }

    /// Fecha o shard com o rodapé. Daí em diante ele não muda. Só entre grupos.
    fn seal(&mut self, key: Key) -> Result<()> {
        let Some(s) = self.open.get(&key) else {
            return Ok(());
        };
        self.inner.seal(s)?;
        self.inner.stop_writing(s.header.shard);
        self.open.remove(&key);
        Ok(())
    }

    /// Sela tudo, para fechar o banco. Desiste do grupo que não teve
    /// [`sync`](Self::sync). Sem isto também dá certo: quem abrir depois sela o que
    /// ficou.
    pub fn close(mut self) -> Result<()> {
        self.inner.check_writable()?;
        self.rollback()?;
        // Um shard vazio fica para a coleta.
        self.open.retain(|_, s| {
            if s.blocks.is_empty() {
                self.inner.stop_writing(s.header.shard);
            }
            !s.blocks.is_empty()
        });
        let keys: Vec<Key> = self.open.keys().copied().collect();
        keys.into_iter().try_for_each(|k| self.seal(k))
    }
}

/// Bytes copiados entre dois `fsync`. Os da mesma partição esperam uns pelos outros, e
/// quem grava não pode esperar por um giga de cópias.
const COPY_SYNC_BYTES: u64 = 8 << 20;

/// Copia blocos confirmados, byte a byte, para um arquivo só das cópias, e assim quem
/// grava não espera por elas. O endereço antigo vale até um evento trocá-lo, e isso só
/// depois de [`finish`](Self::finish). Largar sem ele apaga o arquivo.
#[derive(Debug)]
pub struct Copier {
    inner: Arc<Inner>,
    shard: OpenShard,
    /// Bytes ainda sem `fsync`.
    loose: u64,
    finished: bool,
}

impl Copier {
    pub(crate) fn new(inner: Arc<Inner>, key: Key) -> Result<Self> {
        inner.check_writable()?;
        Ok(Self {
            shard: inner.create_shard(key)?,
            inner,
            loose: 0,
            finished: false,
        })
    }

    /// Copia um bloco, que tem de ser da mesma época e do mesmo papel, e diz o
    /// endereço que ele vai ter.
    pub fn copy(&mut self, block: &BlockRef) -> Result<BlockAddr> {
        let h = &self.shard.header;
        if (block.epoch, block.role) != (h.epoch, h.role) {
            return Err(Error::Invalid(format!(
                "o bloco {} não é da época e do papel do shard {}",
                block.addr.block, h.shard
            )));
        }
        let bytes = Storage(self.inner.clone()).read_raw(&block.addr)?;
        self.inner.check_writable()?;
        let addr = self.inner.put(&mut self.shard, &bytes, *block)?;
        self.loose += addr.len;
        if self.loose >= COPY_SYNC_BYTES {
            let what = format!("sincronizar o shard {}", addr.shard);
            self.inner.sync_or_break(what, self.shard.file.sync())?;
            self.loose = 0;
        }
        Ok(addr)
    }

    /// Sela o arquivo e garante tudo no disco. Só agora um evento pode citar os
    /// endereços.
    pub fn finish(mut self) -> Result<()> {
        self.inner.seal(&self.shard)?;
        self.inner.sync_names()?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for Copier {
    fn drop(&mut self) {
        let (inner, shard) = (&self.inner, self.shard.header.shard);
        // Ninguém o cita: sai já, porque quem parou pode ter parado por falta de
        // espaço. Se não sair agora, a coleta tira.
        if !self.finished && inner.env.fs.remove_file(&inner.path(shard)).is_ok() {
            inner.forget(shard);
            lock(&inner.written).remove(&shard);
        } else {
            inner.stop_writing(shard);
        }
    }
}

/// Escreve o rodapé, sem garantir. Em caso de erro pode ter ficado um pedaço.
pub(crate) fn write_footer(f: &dyn File, h: &ShardHeader, blocks: &[BlockRef]) -> Result<()> {
    let (offset, bytes) = Footer::encode(h, blocks)?;
    f.write_all_at(offset, &bytes)
        .ctx(|| format!("escrever o rodapé do shard {}", h.shard))
}
