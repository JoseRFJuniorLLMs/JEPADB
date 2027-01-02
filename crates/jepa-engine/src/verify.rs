//! A conferência completa: tudo o que o banco diz ter, lido e comparado.

use crate::engine::{lock, same_block, Db};
use jepa_catalog::Snapshot;
use jepa_format::Block;
use jepa_types::{BlockCipher, BlockRef, Error, EventLog, Lsn, Result, ShardId, TrajectoryId};
use std::collections::{BTreeMap, HashMap};

/// Algo errado, e onde.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    /// O log, um *checkpoint*, um shard, um bloco ou uma chave.
    pub place: String,
    pub error: Error,
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.place, self.error)
    }
}

/// O que [`crate::Engine::verify`] leu e achou.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerifyReport {
    /// O retrato conferido: o confirmado quando a conferência começou.
    pub lsn: Lsn,
    /// Registros do log lidos e reaplicados.
    pub records: u64,
    pub checkpoints: u64,
    pub shards: u64,
    pub blocks: u64,
    pub block_bytes: u64,
    /// Passos abertos e conferidos, um por um.
    pub steps: u64,
    pub keys: u64,
    pub problems: Vec<Problem>,
}

impl VerifyReport {
    pub fn is_ok(&self) -> bool {
        self.problems.is_empty()
    }

    fn add(&mut self, place: impl Into<String>, error: Error) {
        self.problems.push(Problem {
            place: place.into(),
            error,
        });
    }
}

/// Não para no primeiro problema. Só é erro o que impede de conferir, como não
/// conseguir listar uma pasta; o que não confere vira [`Problem`].
pub(crate) fn run(db: &Db) -> Result<VerifyReport> {
    // Seguro até o fim: a coleta não apaga o que se está conferindo.
    let snap = db.published();
    let mut r = VerifyReport {
        lsn: snap.lsn(),
        ..VerifyReport::default()
    };
    history(db, &snap, &mut r)?;
    blocks(db, &snap, &mut r);
    keys(db, &mut r);
    Ok(r)
}

/// O log inteiro, e se o catálogo e os *checkpoints* são mesmo o que ele conta.
fn history(db: &Db, snap: &Snapshot, r: &mut VerifyReport) -> Result<()> {
    if let Err(e) = db.log.verify() {
        r.add("log", e);
        return Ok(());
    }
    let mut saved: BTreeMap<Lsn, _> = lock(&db.checkpoints).list()?.into_iter().collect();
    let mut check = |at: &Snapshot, r: &mut VerifyReport| {
        let Some(path) = saved.remove(&at.lsn()) else {
            return;
        };
        let files = lock(&db.checkpoints);
        // Um mais novo, gravado durante a conferência, já tirou este.
        if let Ok(false) = db.env.fs.exists(&path) {
            return;
        }
        r.checkpoints += 1;
        let c = files.load(at.lsn(), &path, &db.log);
        drop(files);
        match c.and_then(|c| Snapshot::from_checkpoint(&c)) {
            Ok(s) if s.state_hash() == at.state_hash() => {}
            Ok(_) => r.add(
                path.display().to_string(),
                Error::Corrupt("não é o catálogo que o log conta".into()),
            ),
            Err(e) => r.add(path.display().to_string(), e),
        }
    };
    let mut at = Snapshot::new();
    if snap.lsn() > Lsn::ZERO {
        // O log pode crescer enquanto isto roda; o que veio depois não interessa.
        let stop = Error::Stale {
            at: snap.lsn(),
            wanted: snap.lsn(),
        };
        let read = db.log.read_from(Lsn(1), &mut |rec| {
            if rec.lsn > snap.lsn() {
                return Err(stop.clone());
            }
            at = at.apply_record(rec.lsn, rec.kind, rec.payload)?;
            r.records += 1;
            check(&at, r);
            Ok(())
        });
        match read {
            Err(e) if e != stop => {
                r.add(format!("registro {} do log", at.lsn().next()), e);
                return Ok(());
            }
            _ => {}
        }
    }
    if at.state_hash() != snap.state_hash() {
        r.add(
            "catálogo",
            Error::Corrupt("o que está na memória não é o que o log conta".into()),
        );
    }
    // Sobrou um de LSN que não passou: ou é mais novo que este retrato, e confere
    // da próxima vez, ou é de outra história.
    for (lsn, path) in saved {
        if lsn > db.log.head() {
            let e = Error::Corrupt("é de uma história que este log não tem".into());
            r.add(path.display().to_string(), e);
        }
    }
    Ok(())
}

/// Cada bloco confirmado: os bytes, quem é, e cada passo, decifrado se preciso.
fn blocks(db: &Db, snap: &Snapshot, r: &mut VerifyReport) {
    let mut by_shard: BTreeMap<ShardId, Vec<BlockRef>> = BTreeMap::new();
    for b in snap.blocks() {
        by_shard
            .entry(b.block.addr.shard)
            .or_default()
            .push(b.block);
    }
    let mut ciphers: HashMap<TrajectoryId, Result<Option<_>>> = HashMap::new();
    for (shard, list) in by_shard {
        let c = db.storage.check_shard(shard, &list);
        r.shards += 1;
        r.blocks += c.blocks;
        r.block_bytes += c.bytes;
        let bad: Vec<_> = c.problems.iter().filter_map(|p| p.block).collect();
        for p in c.problems {
            let place = match p.block {
                Some(b) => format!("shard {shard}, bloco {b}"),
                None => format!("shard {shard}"),
            };
            r.add(place, p.error);
        }
        for b in &list {
            if bad.contains(&b.addr.block) {
                continue;
            }
            let cipher = ciphers
                .entry(b.trajectory)
                .or_insert_with(|| db.cipher(snap, b.trajectory));
            // Em claro, `check_shard` já conferiu cada passo.
            let opened = match cipher {
                Ok(None) => Ok(()),
                Ok(Some(k)) => open(db, b, k),
                // Sem a chave não se confere. `keys` diz isso uma vez, e não uma
                // vez por bloco.
                Err(_) => continue,
            };
            match opened {
                Ok(()) => r.steps += b.step_count as u64,
                Err(e) => r.add(format!("shard {shard}, bloco {}", b.addr.block), e),
            }
        }
    }
}

fn open(db: &Db, b: &BlockRef, cipher: &dyn BlockCipher) -> Result<()> {
    let block: Block = db.storage.read_block(&b.addr, Some(cipher))?;
    same_block(block.header(), b)?;
    block.verify()?;
    let gaps = block.entries().iter().filter(|e| e.is_gap()).count();
    if gaps != b.gap_steps as usize {
        return Err(Error::Corrupt("os buracos não são os que o log diz".into()));
    }
    Ok(())
}

/// Cada trajetória cifrada tem a chave, que abre o nome dela, e nenhuma apagada ainda
/// tem.
fn keys(db: &Db, r: &mut VerifyReport) {
    // Sobre o retrato de agora, e sem exclusão no meio: entre o evento e a
    // destruição a chave está viva, e isso não é defeito.
    let _g = lock(&db.erasing);
    let snap = db.published();
    let mut names = db.keys.names();
    for t in snap.trajectories() {
        let live = db.keys.is_live(t.id);
        r.keys += live as u64;
        let place = || format!("chave da trajetória {}", t.id);
        if t.erased && live {
            let e = Error::Corrupt("a trajetória foi apagada, e a chave não".into());
            r.add(place(), e);
        } else if !t.erased && snap.is_encrypted(t) {
            let sealed = t.sealed.as_ref();
            let opened = match sealed {
                Some(s) => names.open(t.id, &s.bytes).map(drop),
                None => db.keys.cipher(t.id).map(drop),
            };
            if let Err(e) = opened {
                r.add(place(), e);
            }
        }
    }
}
