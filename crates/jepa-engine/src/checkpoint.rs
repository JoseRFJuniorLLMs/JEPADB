//! Os *checkpoints* do catálogo em disco.
//!
//! Um *checkpoint* só poupa releitura: o log é a verdade. Cada arquivo leva o
//! LSN, o número do banco e a corrente do log até ali. Um arquivo de outro banco,
//! ou deste banco em outra história (uma cópia que seguiu outro caminho), tem
//! corrente diferente e não é usado (JEPA-0008-R6).

use jepa_catalog::Snapshot;
use jepa_types::error::IoContext;
use jepa_types::io::Env;
use jepa_types::wire::{Dec, Enc};
use jepa_types::{Error, EventLog, Lsn, Result};
use jepa_wal::Log;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 4] = b"JPK1";
const VERSION: u16 = 1;
const HEADER: usize = 96;
const EXT: &str = ".jpk";
/// Teto de um arquivo lido para a memória.
const MAX_BYTES: u64 = 1 << 36;

/// A pasta `catalogo/`.
#[derive(Debug)]
pub(crate) struct Checkpoints {
    env: Env,
    dir: PathBuf,
    db_id: [u8; 16],
    keep: usize,
}

impl Checkpoints {
    pub fn open(env: Env, dir: &Path, db_id: [u8; 16], keep: usize) -> Result<Self> {
        env.create_dir(dir)
            .ctx(|| format!("abrir {}", dir.display()))?;
        Ok(Self {
            env,
            dir: dir.to_owned(),
            db_id,
            keep: keep.max(1),
        })
    }

    /// Os arquivos, do mais novo para o mais antigo.
    pub fn list(&self) -> Result<Vec<(Lsn, PathBuf)>> {
        let all = self.env.fs.read_dir(&self.dir);
        let mut v: Vec<_> = all
            .ctx(|| format!("listar {}", self.dir.display()))?
            .into_iter()
            .filter_map(|e| {
                let n = e.path.file_name()?.to_str()?.strip_suffix(EXT)?;
                let lsn = (n.len() == 20).then(|| n.parse().ok())??;
                Some((Lsn(lsn), e.path))
            })
            .collect();
        v.sort_unstable_by(|a, b| b.cmp(a));
        Ok(v)
    }

    /// Os bytes do mais novo que confere, como [`Snapshot::open`] os recebe, e por
    /// que cada um dos mais novos que ele não serviu.
    pub fn newest(&self, log: &Log) -> Result<(Option<Vec<u8>>, Vec<String>)> {
        let mut rejected = Vec::new();
        for (lsn, path) in self.list()? {
            match self.load(lsn, &path, log) {
                Ok(c) => return Ok((Some(c), rejected)),
                Err(e) => rejected.push(format!("{}: {e}", path.display())),
            }
        }
        Ok((None, rejected))
    }

    /// Lê e confere um, contra o nome dele e contra o log aberto.
    pub fn load(&self, lsn: Lsn, path: &Path, log: &Log) -> Result<Vec<u8>> {
        let what = || format!("ler {}", path.display());
        let mut b = self.env.read(path, MAX_BYTES).ctx(what)?;
        let mut d = Dec::new(&b, "checkpoint");
        let (magic, version) = (d.array::<4>()?, (d.u16()?, d.u16()?));
        if magic != *MAGIC || version != (VERSION, 0) {
            return Err(Error::Format("não é um checkpoint que se saiba ler".into()));
        }
        let (db_id, at, chain) = (d.array::<16>()?, Lsn(d.u64()?), d.array::<32>()?);
        let (len, sum) = (d.u64()?, d.u32()?);
        let corrupt = |s: &str| Err(Error::Corrupt(s.to_owned()));
        if b.len() < HEADER
            || crc32c::crc32c(&b[..HEADER - 4]).to_le_bytes() != b[HEADER - 4..HEADER]
        {
            return corrupt("o cabeçalho não confere");
        }
        if db_id != self.db_id || at != lsn {
            return corrupt("é de outro banco, ou mudou de nome");
        }
        if len != (b.len() - HEADER) as u64 || sum != crc32c::crc32c(&b[HEADER..]) {
            return corrupt("o conteúdo não confere");
        }
        if at > log.head() {
            return Err(Error::Stale {
                at: log.head(),
                wanted: at,
            });
        }
        if chain != log.chain_at(at)? {
            return corrupt("o log até aqui é outro");
        }
        b.drain(..HEADER);
        Ok(b)
    }

    /// Grava o retrato, que tem de estar confirmado no log, e apaga os que
    /// sobram. Um que já existe não é regravado.
    pub fn write(&self, snap: &Snapshot, log: &Log) -> Result<()> {
        let lsn = snap.lsn();
        let path = self.dir.join(format!("{:020}{EXT}", lsn.0));
        let what = || format!("gravar {}", path.display());
        if lsn == Lsn::ZERO || self.load(lsn, &path, log).is_ok() {
            return Ok(());
        }
        let body = snap.to_checkpoint();
        let mut e = Enc::new();
        e.raw(MAGIC).u16(VERSION).u16(0).raw(&self.db_id);
        e.u64(lsn.0).raw(&log.chain_at(lsn)?);
        e.u64(body.len() as u64).u32(crc32c::crc32c(&body));
        e.raw(&[0; HEADER - 4 - 76]);
        let sum = crc32c::crc32c(e.as_slice());
        e.u32(sum).raw(&body);
        self.env.publish(&path, e.as_slice()).ctx(what)?;

        // Um número maior que o deste é de outra história: não serve nunca.
        let all = self.list()?;
        let (foreign, ours): (Vec<_>, Vec<_>) = all.into_iter().partition(|(l, _)| *l > lsn);
        for (_, p) in foreign.iter().chain(ours.iter().skip(self.keep)) {
            self.env
                .fs
                .remove_file(p)
                .ctx(|| format!("apagar {}", p.display()))?;
        }
        Ok(())
    }
}
