//! Abrir sem mudar nada. As escritas na pasta do banco ficam na memória, por cima dos
//! arquivos de verdade, e somem no fim. Fora dela o disco é o de verdade: é para onde
//! vai a cópia de um banco que não pode ser tocado.
//!
//! Abrir um banco depois de uma queda conserta coisas: corta a escrita que não
//! terminou, acaba uma exclusão interrompida. Quem só quer conferir não pode mudar
//! a prova. Com isto, a conferência roda o mesmo código da abertura e o disco fica
//! como estava.

use jepa_types::io::{DirEntry, Env, File, Fs, OpenMode};
use std::collections::BTreeMap;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// A mesma máquina, com a pasta `dir` em modo de ensaio.
pub fn dry_run(env: &Env, dir: &Path) -> Env {
    Env {
        fs: Arc::new(DryFs {
            base: env.fs.clone(),
            dir: dir.to_owned(),
            over: Mutex::default(),
        }),
        ..env.clone()
    }
}

#[derive(Debug)]
struct DryFs {
    base: Arc<dyn Fs>,
    /// Só aqui dentro é ensaio.
    dir: PathBuf,
    /// O que mudou: um arquivo, ou `None` se foi apagado.
    over: Mutex<Over>,
}

#[derive(Debug, Default)]
struct Over {
    files: BTreeMap<PathBuf, Option<Arc<Node>>>,
    dirs: Vec<PathBuf>,
}

#[derive(Debug)]
struct Node {
    base: Option<Box<dyn File>>,
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    len: u64,
    /// Até onde o arquivo de verdade ainda vale. Cortar e crescer de novo mostra
    /// zeros, e não o que havia.
    base_len: u64,
    /// Trechos escritos, por posição, sem se tocar.
    writes: BTreeMap<u64, Vec<u8>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl DryFs {
    fn real(&self, path: &Path) -> bool {
        !path.starts_with(&self.dir)
    }

    fn node(&self, path: &Path) -> io::Result<Option<Arc<Node>>> {
        let mut over = lock(&self.over);
        if let Some(found) = over.files.get(path) {
            return Ok(found.clone());
        }
        let base = match self.base.open(path, OpenMode::Read) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let len = base.len()?;
        let node = Arc::new(Node {
            base: Some(base),
            state: Mutex::new(State {
                len,
                base_len: len,
                ..State::default()
            }),
        });
        over.files.insert(path.to_owned(), Some(node.clone()));
        Ok(Some(node))
    }
}

impl Fs for DryFs {
    fn open(&self, path: &Path, mode: OpenMode) -> io::Result<Box<dyn File>> {
        if self.real(path) {
            return self.base.open(path, mode);
        }
        let node = match (self.node(path)?, mode) {
            (Some(_), OpenMode::CreateNew) => return Err(ErrorKind::AlreadyExists.into()),
            (Some(n), _) => n,
            (None, OpenMode::Read | OpenMode::ReadWrite) => return Err(ErrorKind::NotFound.into()),
            (None, _) => {
                let n = Arc::new(Node {
                    base: None,
                    state: Mutex::default(),
                });
                lock(&self.over)
                    .files
                    .insert(path.to_owned(), Some(n.clone()));
                n
            }
        };
        Ok(Box::new(DryFile {
            node,
            writable: mode != OpenMode::Read,
        }))
    }

    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        if self.real(path) {
            return self.base.create_dir_all(path);
        }
        if !self.base.exists(path)? {
            lock(&self.over).dirs.push(path.to_owned());
        }
        Ok(())
    }

    fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        if self.real(path) {
            return self.base.read_dir(path);
        }
        let over = lock(&self.over);
        let mut all = match self.base.read_dir(path) {
            Ok(v) => v,
            Err(_) if over.dirs.iter().any(|d| d == path) => Vec::new(),
            Err(e) => return Err(e),
        };
        all.retain(|e| !over.files.contains_key(&e.path));
        for (p, n) in &over.files {
            if let (true, Some(n)) = (p.parent() == Some(path), n) {
                all.push(DirEntry {
                    path: p.clone(),
                    is_dir: false,
                    len: lock(&n.state).len,
                });
            }
        }
        for d in &over.dirs {
            if d.parent() == Some(path) {
                all.push(DirEntry {
                    path: d.clone(),
                    is_dir: true,
                    len: 0,
                });
            }
        }
        Ok(all)
    }

    fn exists(&self, path: &Path) -> io::Result<bool> {
        if self.real(path) {
            return self.base.exists(path);
        }
        let over = lock(&self.over);
        match over.files.get(path) {
            Some(n) => Ok(n.is_some()),
            None => Ok(over.dirs.iter().any(|d| d == path) || self.base.exists(path)?),
        }
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        match (self.real(from), self.real(to)) {
            (true, true) => return self.base.rename(from, to),
            (false, false) => {}
            // Sairia do ensaio, ou entraria nele, e ninguém faz isso.
            _ => return Err(ErrorKind::Unsupported.into()),
        }
        let node = self.node(from)?.ok_or(ErrorKind::NotFound)?;
        let mut over = lock(&self.over);
        over.files.insert(from.to_owned(), None);
        over.files.insert(to.to_owned(), Some(node));
        Ok(())
    }

    fn remove_file(&self, path: &Path) -> io::Result<()> {
        if self.real(path) {
            return self.base.remove_file(path);
        }
        self.node(path)?.ok_or(ErrorKind::NotFound)?;
        lock(&self.over).files.insert(path.to_owned(), None);
        Ok(())
    }

    fn sync_dir(&self, path: &Path) -> io::Result<()> {
        if self.real(path) {
            return self.base.sync_dir(path);
        }
        Ok(())
    }
}

#[derive(Debug)]
struct DryFile {
    node: Arc<Node>,
    writable: bool,
}

impl File for DryFile {
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> io::Result<usize> {
        let st = lock(&self.node.state);
        let n = (st.len.saturating_sub(pos)).min(buf.len() as u64) as usize;
        let buf = &mut buf[..n];
        let old = (st.base_len.saturating_sub(pos)).min(n as u64) as usize;
        if let (Some(base), true) = (&self.node.base, old > 0) {
            base.read_exact_at(pos, &mut buf[..old])?;
        }
        buf[old..].fill(0);
        let end = pos + n as u64;
        for (at, bytes) in st.writes.range(..end) {
            let stop = at + bytes.len() as u64;
            if stop <= pos {
                continue;
            }
            let (from, to) = (pos.max(*at), end.min(stop));
            buf[(from - pos) as usize..(to - pos) as usize]
                .copy_from_slice(&bytes[(from - at) as usize..(to - at) as usize]);
        }
        Ok(n)
    }

    fn write_at(&self, pos: u64, buf: &[u8]) -> io::Result<usize> {
        if !self.writable {
            return Err(ErrorKind::PermissionDenied.into());
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let mut st = lock(&self.node.state);
        let end = pos + buf.len() as u64;
        st.cut(pos..end);
        st.writes.insert(pos, buf.to_vec());
        st.len = st.len.max(end);
        Ok(buf.len())
    }

    fn len(&self) -> io::Result<u64> {
        Ok(lock(&self.node.state).len)
    }

    fn set_len(&self, len: u64) -> io::Result<()> {
        if !self.writable {
            return Err(ErrorKind::PermissionDenied.into());
        }
        let mut st = lock(&self.node.state);
        st.cut(len..u64::MAX);
        st.base_len = st.base_len.min(len);
        st.len = len;
        Ok(())
    }

    fn sync(&self) -> io::Result<()> {
        Ok(())
    }

    /// A trava é a de verdade: conferir ao lado de quem grava daria alarme falso.
    fn try_lock(&self) -> io::Result<bool> {
        self.node.base.as_ref().map_or(Ok(true), |b| b.try_lock())
    }
}

impl State {
    /// Tira dos trechos escritos o que cai em `gone`.
    fn cut(&mut self, gone: std::ops::Range<u64>) {
        let hit: Vec<u64> = self
            .writes
            .range(..gone.end)
            .filter(|(at, b)| *at + b.len() as u64 > gone.start)
            .map(|(at, _)| *at)
            .collect();
        for at in hit {
            let Some(mut bytes) = self.writes.remove(&at) else {
                continue;
            };
            if at + bytes.len() as u64 > gone.end {
                let rest = bytes.split_off((gone.end - at) as usize);
                self.writes.insert(gone.end, rest);
            }
            if at < gone.start {
                bytes.truncate((gone.start - at) as usize);
                self.writes.insert(at, bytes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jepa_testkit::{Machine, Rng};

    /// Mil operações sorteadas, na máquina de ensaio e num disco simulado igual:
    /// as respostas são as mesmas, e o disco de baixo não muda um byte.
    #[test]
    fn o_ensaio_responde_como_o_disco_e_nao_o_muda() {
        for seed in 0..40 {
            let (real, below) = (Machine::new(seed), Machine::new(seed));
            let dir = Path::new("/d");
            let mut rng = Rng::new(seed);
            let names = ["a", "b", "c", "d"].map(|n| dir.join(n));
            for m in [&real, &below] {
                let e = m.env();
                e.create_dir(dir).unwrap();
                for (i, n) in names[..2].iter().enumerate() {
                    let body: Vec<u8> = (0..300).map(|x| (x * (i + 3)) as u8).collect();
                    e.publish(n, &body).unwrap();
                }
            }
            let before: Vec<_> = names.iter().map(|n| below.disk.peek(n)).collect();
            let (a, b) = (real.env(), dry_run(&below.env(), dir));
            let (a, b) = (&*a.fs, &*b.fs);
            let same = |x: io::Result<Vec<u8>>, y: io::Result<Vec<u8>>, what: &str| match (x, y) {
                (Ok(x), Ok(y)) => assert_eq!(x, y, "semente {seed}: {what}"),
                (Err(x), Err(y)) => assert_eq!(x.kind(), y.kind(), "semente {seed}: {what}"),
                (x, y) => panic!("semente {seed}: {what}: {x:?} e {y:?}"),
            };
            for _ in 0..1000 {
                let n = &names[rng.below(4) as usize];
                let to = &names[rng.below(4) as usize];
                let (pos, len) = (rng.below(400), rng.below(120) as usize);
                let op = rng.below(7);
                let run = |fs: &dyn Fs| -> io::Result<Vec<u8>> {
                    match op {
                        0 => {
                            let f = fs.open(n, OpenMode::Create)?;
                            f.write_all_at(pos, &vec![pos as u8 ^ 0x5a; len])?;
                        }
                        1 | 2 => {
                            let f = fs.open(n, OpenMode::Read)?;
                            let mut b = vec![0; f.len()? as usize];
                            f.read_exact_at(0, &mut b)?;
                            return Ok(b);
                        }
                        3 => fs.open(n, OpenMode::ReadWrite)?.set_len(pos)?,
                        4 if n != to => fs.rename(n, to)?,
                        5 => fs.remove_file(n)?,
                        6 => drop(fs.open(n, OpenMode::CreateNew)?),
                        _ => {}
                    }
                    Ok(vec![fs.exists(n)? as u8, fs.exists(to)? as u8])
                };
                same(run(a), run(b), &format!("operação {op}"));
                let list = |fs: &dyn Fs| {
                    let mut v = fs.read_dir(dir).unwrap();
                    v.sort_by(|x, y| x.path.cmp(&y.path));
                    v
                };
                assert_eq!(list(a), list(b), "semente {seed}");
            }
            let after: Vec<_> = names.iter().map(|n| below.disk.peek(n)).collect();
            assert!(before == after, "o ensaio mudou o disco");
        }
    }
}
