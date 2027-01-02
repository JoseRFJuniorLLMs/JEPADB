//! O que se faz ao abrir, e a coleta do que ninguém mais usa.

use crate::files::{lock, read_footer, read_shard_header, Inner, ShardInfo, Storage};
use crate::writer::write_footer;
use jepa_types::error::IoContext;
use jepa_types::io::OpenMode;
use jepa_types::{BlockRef, Error, Result, ShardId};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;

/// O que [`Storage::recover`] encontrou e fez.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Recovery {
    /// Blocos confirmados que não cabem no arquivo que há, e por quê. **É perda de
    /// dado confirmado**: quem abre o banco tem de mostrar.
    pub damaged: Vec<(BlockRef, Error)>,
    /// Shards que ficaram abertos, ou com o rodapé estragado, e foram selados.
    pub sealed: Vec<ShardId>,
    /// Bytes não confirmados que foram cortados.
    pub cut_bytes: u64,
    /// Shards que não deu para selar agora, por exemplo sem espaço. Os blocos deles
    /// se leem normalmente, e a próxima abertura tenta de novo.
    pub pending: Vec<(ShardId, Error)>,
    /// Shards sem nenhum bloco confirmado. Nada foi apagado: a coleta cuida.
    pub orphans: Vec<ShardId>,
}

/// Shards que ninguém cita nem vai citar: podem sair a qualquer hora.
#[derive(Debug)]
#[must_use]
pub struct Garbage {
    ready: Vec<ShardInfo>,
    waiting: Vec<ShardId>,
}

/// O que [`Storage::collect`] fez.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Collected {
    pub removed: Vec<ShardId>,
    pub freed_bytes: u64,
    /// Sem dono, mas escritos há pouco por este processo.
    pub waiting: Vec<ShardId>,
}

impl Storage {
    /// Põe a pasta de acordo com o log. Chame uma vez, depois de reaplicá-lo e
    /// antes de escrever, com **todos** os blocos que o catálogo conhece.
    ///
    /// Em cada shard que uma queda deixou aberto, corta o que vem depois do último
    /// byte confirmado e sela. Não corta nada antes disso: bloco confirmado que
    /// falta ou está incompleto é relatado, e o arquivo dele não é tocado.
    ///
    /// Só confere tamanhos e rodapés, para abrir depressa. O conteúdo é conferido a
    /// cada leitura, e todo de uma vez em [`Storage::check_shard`].
    pub fn recover(&self, confirmed: impl IntoIterator<Item = BlockRef>) -> Result<Recovery> {
        let escreveu = !lock(&self.0.written).is_empty();
        if escreveu || self.0.has_writer.load(Ordering::Acquire) {
            // Cortaria o que acabou de ser gravado.
            return Err(Error::Conflict(
                "a recuperação vem antes de escrever".into(),
            ));
        }
        let mut r = Recovery::default();
        let mut por_shard: HashMap<ShardId, Vec<BlockRef>> = HashMap::new();
        for b in confirmed {
            por_shard.entry(b.addr.shard).or_default().push(b);
        }
        for s in self.0.list()? {
            match por_shard.remove(&s.shard) {
                None => r.orphans.push(s.shard),
                Some(mut blocks) => {
                    blocks.sort_by_key(|b| b.addr.offset);
                    self.0.recover_shard(s.shard, s.bytes, &blocks, &mut r);
                }
            }
        }
        let mut sumidos: Vec<_> = por_shard.into_iter().collect();
        sumidos.sort_by_key(|(s, _)| *s);
        for (s, blocks) in sumidos {
            let e = Error::Corrupt(format!("o shard {s} não está na pasta"));
            r.damaged.extend(blocks.into_iter().map(|b| (b, e.clone())));
        }
        Ok(r)
    }

    /// Escolhe e apaga os shards que nenhum retrato em uso cita.
    pub fn collect(&self, live: impl FnOnce() -> HashSet<ShardId>) -> Result<Collected> {
        self.remove(self.garbage(live)?)
    }

    /// Só escolhe, e é rápido. Ninguém pode estar entre gravar um bloco e citá-lo.
    ///
    /// `live` devolve os shards citados por **qualquer** retrato ainda em uso. É
    /// chamada depois de escolhidos os candidatos: um candidato já não recebe
    /// bloco, então um retrato pego agora sabe de tudo o que há nele. Quem já abriu
    /// o arquivo continua lendo até soltá-lo.
    pub fn garbage(&self, live: impl FnOnce() -> HashSet<ShardId>) -> Result<Garbage> {
        let agora = self.0.env.clock.mono_us();
        let espera = self.0.opts.gc_grace_s.saturating_mul(1_000_000);
        let (mut prontos, mut recentes) = (Vec::new(), Vec::new());
        for s in self.0.list()? {
            // Olhado depois da lista, e quem cria o arquivo se anota antes: um
            // shard novo que apareça nela já está aqui.
            match lock(&self.0.written).get(&s.shard) {
                Some(None) => {}
                Some(Some(t)) if agora.saturating_sub(*t) < espera => recentes.push(s.shard),
                _ => prontos.push(s),
            }
        }
        let live = live();
        recentes.retain(|s| !live.contains(s));
        prontos.retain(|s| !live.contains(&s.shard));
        Ok(Garbage {
            ready: prontos,
            waiting: recentes,
        })
    }

    /// Apaga o que foi escolhido. Soltar arquivos grandes demora, e quem grava não
    /// precisa esperar: um endereço novo nunca é de um arquivo velho.
    pub fn remove(&self, garbage: Garbage) -> Result<Collected> {
        let mut c = Collected {
            waiting: garbage.waiting,
            ..Collected::default()
        };
        for s in garbage.ready {
            let r = self.0.env.fs.remove_file(&self.0.path(s.shard));
            r.ctx(|| format!("apagar o shard {}", s.shard))?;
            self.0.forget(s.shard);
            lock(&self.0.written).remove(&s.shard);
            c.removed.push(s.shard);
            c.freed_bytes += s.bytes;
        }
        if !c.removed.is_empty() {
            let r = self.0.env.fs.sync_dir(&self.0.dir);
            r.ctx(|| self.0.dir.display().to_string())?;
        }
        Ok(c)
    }
}

impl Inner {
    fn recover_shard(&self, shard: ShardId, len: u64, blocks: &[BlockRef], r: &mut Recovery) {
        let fim = |b: &BlockRef| b.addr.offset.saturating_add(b.addr.len);
        let need = blocks.iter().map(fim).max().unwrap_or(0);
        if len < need {
            r.damaged
                .extend(blocks.iter().filter(|b| fim(b) > len).map(|b| {
                    let d = format!(
                        "o bloco {} acaba no byte {}, e o shard {shard} tem {len}",
                        b.addr.block,
                        fim(b)
                    );
                    (*b, Error::Corrupt(d))
                }));
            return;
        }
        match self.finish_shard(shard, len, need, blocks) {
            Ok(None) => {}
            Ok(Some(cortados)) => {
                r.sealed.push(shard);
                r.cut_bytes += cortados;
            }
            Err(e) => r.pending.push((shard, e)),
        }
    }

    /// Sela um shard que não está selado, e devolve quantos bytes cortou. `None`:
    /// já estava.
    fn finish_shard(
        &self,
        shard: ShardId,
        len: u64,
        need: u64,
        blocks: &[BlockRef],
    ) -> Result<Option<u64>> {
        let what = || format!("recuperar o shard {shard}");
        let f = self
            .env
            .fs
            .open(&self.path(shard), OpenMode::ReadWrite)
            .ctx(what)?;
        // Antes de mexer: é mesmo um shard nosso?
        let h = read_shard_header(&*f, shard)?;
        // Rodapé estragado vale o mesmo que nenhum: numa queda de energia o fecho
        // pode chegar ao disco sem o resto. Ele é derivado, e o log refaz.
        match read_footer(&*f, shard) {
            Ok(Some(_)) => return Ok(None),
            Ok(None) | Err(Error::Corrupt(_)) => {}
            Err(e) => return Err(e),
        }
        // Corte e rodapé vão no mesmo `fsync`: uma queda no meio deixa um fecho que
        // não confere, e a próxima abertura refaz.
        if len > need {
            f.set_len(need).ctx(what)?;
        }
        write_footer(&*f, &h, blocks)?;
        f.sync().ctx(what)?;
        Ok(Some(len - need))
    }
}
