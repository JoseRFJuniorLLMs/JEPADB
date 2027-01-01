//! Um disco em memória que falha como os de verdade.
//!
//! O que foi escrito e o que está **garantido** são coisas diferentes, e é nessa
//! diferença que um banco perde dado. Cada arquivo tem os dois conteúdos e, entre
//! eles, a fila do que ainda não passou por um `sync`. Com os nomes é igual:
//! criar, apagar ou renomear só fica garantido depois do `sync_dir` da pasta.
//!
//! Numa queda de energia sobrevive o que estava garantido, mais uma parte
//! qualquer do resto, escolhida pela semente: nada, tudo, um começo com o último
//! setor cortado, ou umas páginas sim e outras não. Nenhum sistema de arquivos é
//! tão cruel, mas nada disso o POSIX proíbe. O disco **não** perde nem troca o que
//! um `sync` confirmou, a não ser que o teste peça ([`SimDisk::flip_bit`],
//! [`SimDisk::rot`]).
//!
//! O método é o da simulação determinística (FoundationDB, TigerBeetle), e as
//! regras de queda são as do simulador do HeraclitusDB 5. O código é novo.

use crate::clock::SimClock;
use crate::rng::Rng;
use jepa_types::io::{DirEntry, File, Fs, OpenMode};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{self, ErrorKind};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

const SECTOR: usize = 512;
const PAGE: usize = 4096;

/// Falhas ao acaso, enquanto a máquina está ligada. Tudo desligado por padrão.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Faults {
    /// Chance de uma leitura devolver erro. A seguinte pode dar certo.
    pub read_error: f64,
    /// Chance de uma escrita devolver erro sem escrever nada.
    pub write_error: f64,
    /// Chance de um `sync` falhar **e o sistema esquecer o que faltava gravar**:
    /// o `sync` seguinte responde que sim sem ter gravado, como no Linux.
    pub sync_error: f64,
    /// Chance de leitura ou escrita devolver menos bytes que o pedido. É
    /// permitido, e muito código esquece.
    pub short_io: f64,
    /// Bytes que cabem no disco. `None`: sem limite.
    pub capacity: Option<u64>,
}

/// Uma falha com hora marcada, contada em operações que mudam o disco.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// A máquina para no meio da operação.
    Crash,
    /// A operação devolve erro e não faz nada. Serve para qualquer uma: escrita,
    /// `sync`, criação, troca de nome.
    Error,
    /// A partir daqui não cabe mais nada no disco.
    Full,
}

/// Como a máquina parou.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Crash {
    /// Só o processo morreu: o que foi escrito continua na memória do sistema
    /// operacional, e o processo seguinte o lê. Mas **não** está garantido: se
    /// faltar energia depois, some.
    Process,
    /// Faltou energia: do que não estava garantido fica o que calhar.
    Power,
}

/// Um estrago feito de propósito num arquivo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Damage {
    pub path: PathBuf,
    pub offset: u64,
    pub len: usize,
}

enum Change {
    Write(usize, Vec<u8>),
    Resize(usize),
}

impl Change {
    fn apply(&self, v: &mut Vec<u8>) {
        match self {
            Self::Write(pos, d) => {
                let end = pos + d.len();
                if v.len() < end {
                    v.resize(end, 0);
                }
                v[*pos..end].copy_from_slice(d);
            }
            Self::Resize(n) => v.resize(*n, 0),
        }
    }
}

type Names = BTreeMap<String, u64>;

enum Node {
    File {
        now: Vec<u8>,
        safe: Vec<u8>,
        queue: Vec<Change>,
    },
    Dir {
        now: Names,
        safe: Names,
    },
}

impl Node {
    fn dir() -> Self {
        Self::Dir {
            now: Names::new(),
            safe: Names::new(),
        }
    }
}

/// Mudança de nomes que não se divide: `(pasta, nome, para qual nó)`.
type Rename = Vec<(u64, String, Option<u64>)>;

const ROOT: u64 = 0;

struct State {
    rng: Rng,
    clock: SimClock,
    faults: Faults,
    nodes: BTreeMap<u64, Node>,
    next_node: u64,
    names: Vec<Rename>,
    locks: BTreeMap<u64, u64>,
    next_handle: u64,
    /// Operações que mudam o disco, desde o começo.
    ops: u64,
    /// Falhas marcadas: operação absoluta e o que acontece nela.
    planned: BTreeMap<u64, Fault>,
    full: bool,
    down: bool,
    boot: u64,
    trace: u64,
    /// `true`: como ext4 e XFS, o `sync` de um arquivo leva junto as mudanças de
    /// nome anteriores. `false`: só o que o POSIX promete, pasta a pasta.
    journaled: bool,
}

/// O disco de uma máquina. Clonar dá outro punho para o mesmo disco.
#[derive(Clone)]
pub struct SimDisk(Arc<Mutex<State>>);

impl fmt::Debug for SimDisk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.lock();
        f.debug_struct("SimDisk")
            .field("ops", &s.ops)
            .field("down", &s.down)
            .finish()
    }
}

fn off() -> io::Error {
    io::Error::other("a máquina simulada está desligada")
}

fn planned_error() -> io::Error {
    io::Error::other("erro de disco simulado")
}

fn wrong_kind() -> io::Error {
    io::Error::new(
        ErrorKind::InvalidInput,
        "não é o tipo esperado (arquivo ou pasta)",
    )
}

fn split(path: &Path) -> io::Result<Vec<String>> {
    path.components()
        .filter(|c| !matches!(c, Component::RootDir | Component::CurDir))
        .map(|c| match c {
            Component::Normal(n) => Ok(n.to_string_lossy().into_owned()),
            _ => Err(io::Error::new(ErrorKind::InvalidInput, "caminho com ..")),
        })
        .collect()
}

fn hash(d: &[u8]) -> u64 {
    d.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3)
    })
}

impl SimDisk {
    pub fn new(mut rng: Rng, clock: SimClock) -> Self {
        let journaled = rng.chance(0.5);
        Self(Arc::new(Mutex::new(State {
            rng,
            clock,
            faults: Faults::default(),
            nodes: BTreeMap::from([(ROOT, Node::dir())]),
            next_node: 1,
            names: Vec::new(),
            locks: BTreeMap::new(),
            next_handle: 1,
            ops: 0,
            planned: BTreeMap::new(),
            full: false,
            down: false,
            boot: 0,
            trace: 0xcbf2_9ce4_8422_2325,
            journaled,
        })))
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_faults(&self, f: Faults) {
        self.lock().faults = f;
    }

    /// Marca uma falha para a `n`-ésima operação que muda o disco, a contar daqui.
    /// `n = 1` é a próxima.
    pub fn plan(&self, n: u64, fault: Fault) {
        let mut s = self.lock();
        let at = s.ops + n.max(1);
        s.planned.insert(at, fault);
    }

    /// Tira toda falha marcada ou ao acaso, e devolve o espaço do disco.
    pub fn heal(&self) {
        let mut s = self.lock();
        s.planned.clear();
        s.faults = Faults::default();
        s.full = false;
    }

    /// Desliga já.
    pub fn power_off(&self) {
        self.lock().down = true;
    }

    pub fn is_down(&self) -> bool {
        self.lock().down
    }

    /// Quantas operações mudaram o disco até agora.
    pub fn ops(&self) -> u64 {
        self.lock().ops
    }

    /// Resume a história do disco: igual em duas execuções da mesma semente.
    pub fn trace(&self) -> u64 {
        self.lock().trace
    }

    /// Liga de novo. O que estava aberto deixa de servir e as travas caem. Falhas
    /// marcadas somem; as de acaso continuam.
    pub fn reboot(&self, how: Crash) {
        self.lock().reboot(how);
    }

    /// Conteúdo atual de um arquivo. Não conta como operação e não falha.
    pub fn peek(&self, path: &Path) -> Option<Vec<u8>> {
        let s = self.lock();
        match s.nodes.get(&s.find(&split(path).ok()?)?)? {
            Node::File { now, .. } => Some(now.clone()),
            Node::Dir { .. } => None,
        }
    }

    /// Todos os arquivos e seus tamanhos, em ordem de nome.
    pub fn files(&self) -> Vec<(PathBuf, u64)> {
        let s = self.lock();
        let mut v = Vec::new();
        s.walk(ROOT, &mut PathBuf::from("/"), &mut |p, _, d| {
            v.push((p.to_owned(), d.len() as u64))
        });
        v
    }

    /// Troca um bit de um arquivo, também na parte garantida.
    pub fn flip_bit(&self, path: &Path, offset: u64, bit: u8) -> io::Result<()> {
        self.lock()
            .damage(path, offset, 1, |b| *b ^= 1 << (bit % 8))
    }

    /// Zera um trecho, como um setor que o disco perdeu.
    pub fn zero(&self, path: &Path, offset: u64, len: usize) -> io::Result<()> {
        self.lock().damage(path, offset, len, |b| *b = 0)
    }

    /// Corta o fim de um arquivo, também na parte garantida.
    pub fn truncate(&self, path: &Path, len: u64) -> io::Result<()> {
        let mut s = self.lock();
        let n = s.find(&split(path)?).ok_or(ErrorKind::NotFound)?;
        match s.nodes.get_mut(&n) {
            Some(Node::File { now, safe, .. }) => {
                now.truncate(len as usize);
                safe.truncate(len as usize);
                Ok(())
            }
            _ => Err(wrong_kind()),
        }
    }

    /// Estraga um ponto qualquer de um arquivo que `allow` aceite: um bit, ou um
    /// setor inteiro zerado. `None` se não há arquivo que sirva.
    pub fn rot(&self, allow: impl Fn(&Path) -> bool) -> Option<Damage> {
        let mut s = self.lock();
        let mut targets = Vec::new();
        s.walk(ROOT, &mut PathBuf::from("/"), &mut |p, _, d| {
            if !d.is_empty() && allow(p) {
                targets.push((p.to_owned(), d.len()));
            }
        });
        let (path, size) = s.rng.pick(&targets)?.clone();
        let at = s.rng.index(size);
        let (offset, len) = if s.rng.chance(0.25) {
            let start = at / SECTOR * SECTOR;
            (start, (size - start).min(SECTOR))
        } else {
            (at, 1)
        };
        let bit = 1u8 << s.rng.below(8);
        let fix = move |b: &mut u8| if len == 1 { *b ^= bit } else { *b = 0 };
        s.damage(&path, offset as u64, len, fix).ok()?;
        Some(Damage {
            path,
            offset: offset as u64,
            len,
        })
    }
}

impl State {
    fn mark(&mut self, x: u64) {
        self.trace = (self.trace ^ x)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(29);
    }

    /// Começa uma operação que muda o disco. `true`: a máquina morre no meio dela,
    /// e quem a faz sorteia se chegou a ter efeito.
    fn step(&mut self, what: &str, a: u64, b: u64) -> io::Result<bool> {
        if self.down {
            return Err(off());
        }
        self.ops += 1;
        self.mark(hash(what.as_bytes()) ^ a.rotate_left(17) ^ b.rotate_left(41));
        self.clock.advance_us(20);
        match self.planned.remove(&self.ops) {
            None => Ok(false),
            Some(Fault::Crash) => Ok(true),
            Some(Fault::Error) => Err(planned_error()),
            Some(Fault::Full) => {
                self.full = true;
                Ok(false)
            }
        }
    }

    fn look(&mut self) -> io::Result<()> {
        if self.down {
            return Err(off());
        }
        self.clock.advance_us(5);
        Ok(())
    }

    fn end(&mut self, dies: bool) -> io::Result<()> {
        if dies {
            self.down = true;
            return Err(off());
        }
        Ok(())
    }

    /// Na operação em que a máquina morre, metade das vezes ela não tem efeito.
    fn happens(&mut self, dies: bool) -> bool {
        !(dies && self.rng.chance(0.5))
    }

    fn find(&self, parts: &[String]) -> Option<u64> {
        parts
            .iter()
            .try_fold(ROOT, |n, p| match self.nodes.get(&n)? {
                Node::Dir { now, .. } => now.get(p).copied(),
                Node::File { .. } => None,
            })
    }

    fn parent(&self, parts: &[String]) -> io::Result<(u64, String)> {
        let (name, dir) = parts.split_last().ok_or_else(wrong_kind)?;
        let n = self.find(dir).ok_or(ErrorKind::NotFound)?;
        match self.nodes[&n] {
            Node::Dir { .. } => Ok((n, name.clone())),
            Node::File { .. } => Err(wrong_kind()),
        }
    }

    fn add(&mut self, node: Node) -> u64 {
        let n = self.next_node;
        self.next_node += 1;
        self.nodes.insert(n, node);
        n
    }

    fn rename(&mut self, change: Rename) {
        for (dir, name, to) in &change {
            if let Some(Node::Dir { now, .. }) = self.nodes.get_mut(dir) {
                put(now, name, *to);
            }
        }
        self.names.push(change);
    }

    fn change(&mut self, node: u64, c: Change) -> io::Result<()> {
        match self.nodes.get_mut(&node) {
            Some(Node::File { now, queue, .. }) => {
                c.apply(now);
                queue.push(c);
                Ok(())
            }
            _ => Err(wrong_kind()),
        }
    }

    fn size(&self, node: u64) -> u64 {
        match &self.nodes[&node] {
            Node::File { now, .. } => now.len() as u64,
            Node::Dir { .. } => 0,
        }
    }

    fn used(&self) -> u64 {
        let mut n = 0;
        self.walk(ROOT, &mut PathBuf::new(), &mut |_, _, d| {
            n += d.len() as u64
        });
        n
    }

    fn walk(&self, node: u64, at: &mut PathBuf, see: &mut impl FnMut(&Path, u64, &[u8])) {
        match &self.nodes[&node] {
            Node::File { now, .. } => see(at, node, now),
            Node::Dir { now, .. } => {
                for (name, n) in now {
                    at.push(name);
                    self.walk(*n, at, see);
                    at.pop();
                }
            }
        }
    }

    /// Quantos bytes de um crescimento de `want` ainda cabem.
    fn room(&mut self, want: usize) -> usize {
        if self.full {
            return 0;
        }
        match self.faults.capacity {
            None => want,
            Some(c) => want.min(c.saturating_sub(self.used()) as usize),
        }
    }

    fn sync(&mut self, node: u64) {
        match self.nodes.get_mut(&node) {
            Some(Node::File { safe, queue, .. }) => {
                for c in queue.drain(..) {
                    c.apply(safe);
                }
                if self.journaled {
                    let all = std::mem::take(&mut self.names);
                    self.save_names(all);
                }
            }
            Some(Node::Dir { .. }) => {
                let (mine, rest) = std::mem::take(&mut self.names)
                    .into_iter()
                    .partition(|c: &Rename| c.iter().any(|(d, _, _)| *d == node));
                self.names = rest;
                self.save_names(mine);
            }
            None => {}
        }
    }

    fn save_names(&mut self, changes: Vec<Rename>) {
        for (dir, name, to) in changes.into_iter().flatten() {
            if let Some(Node::Dir { safe, .. }) = self.nodes.get_mut(&dir) {
                put(safe, &name, to);
            }
        }
    }

    fn reboot(&mut self, how: Crash) {
        match how {
            // A memória do sistema operacional não morre com o processo: o seguinte lê
            // tudo o que foi escrito, inclusive o que um `sync` falho esqueceu. Nada
            // disso está garantido, e uma queda de energia depois ainda o leva.
            Crash::Process => {}
            Crash::Power => self.lose_power(),
        }
        self.locks.clear();
        self.planned.clear();
        self.boot += 1;
        self.down = false;
        // Nó sem nome deixa de existir. Conta também o nome que só existe no disco:
        // depois de uma queda do processo, ele ainda pode voltar.
        let mut alive = BTreeSet::new();
        let mut todo = vec![ROOT];
        todo.extend(self.names.iter().flatten().filter_map(|(_, _, to)| *to));
        while let Some(n) = todo.pop() {
            if alive.insert(n) {
                if let Some(Node::Dir { now, safe }) = self.nodes.get(&n) {
                    todo.extend(now.values().chain(safe.values()).copied());
                }
            }
        }
        self.nodes.retain(|n, _| alive.contains(n));
        // Duas histórias só são iguais se os sorteios também foram.
        let next = self.rng.clone().next_u64();
        self.mark(self.ops ^ next);
    }

    fn lose_power(&mut self) {
        // De cada pasta sobra um começo das suas mudanças de nome. Com diário, o
        // começo é um só para todas.
        let changes = std::mem::take(&mut self.names);
        let journaled = self.journaled;
        let key = |d: u64| if journaled { ROOT } else { d };
        let mut left: BTreeMap<u64, u64> = BTreeMap::new();
        for (d, _, _) in changes.iter().flatten() {
            *left.entry(key(*d)).or_default() += 1;
        }
        for n in left.values_mut() {
            *n = self.rng.between(0, *n);
        }
        let mut kept = Vec::new();
        for c in changes {
            let fits = c.iter().all(|(d, _, _)| left[&key(*d)] > 0);
            for (d, _, _) in &c {
                let n = left.get_mut(&key(*d)).expect("contada acima");
                // Depois da primeira que se perde, perdem-se as seguintes.
                *n = if fits { n.saturating_sub(1) } else { 0 };
            }
            if fits {
                kept.push(c);
            }
        }
        self.save_names(kept);

        let Self { nodes, rng, .. } = self;
        for node in nodes.values_mut() {
            match node {
                Node::Dir { now, safe } => now.clone_from(safe),
                Node::File { now, safe, queue } => {
                    if !queue.is_empty() {
                        *safe = tear(safe, std::mem::take(queue), rng);
                    }
                    now.clone_from(safe);
                }
            }
        }
    }

    fn damage(
        &mut self,
        path: &Path,
        offset: u64,
        len: usize,
        f: impl Fn(&mut u8),
    ) -> io::Result<()> {
        let n = self.find(&split(path)?).ok_or(ErrorKind::NotFound)?;
        let Some(Node::File { now, safe, .. }) = self.nodes.get_mut(&n) else {
            return Err(wrong_kind());
        };
        if offset as usize + len > now.len() {
            return Err(io::Error::new(ErrorKind::InvalidInput, "fora do arquivo"));
        }
        for v in [now, safe] {
            v.iter_mut().skip(offset as usize).take(len).for_each(&f);
        }
        Ok(())
    }
}

fn put(dir: &mut Names, name: &str, to: Option<u64>) {
    match to {
        Some(n) => dir.insert(name.to_owned(), n),
        None => dir.remove(name),
    };
}

/// O que fica no disco quando falta energia com `queue` por garantir.
fn tear(safe: &[u8], queue: Vec<Change>, rng: &mut Rng) -> Vec<u8> {
    let mode = rng.below(5);
    let kept = match mode {
        0 => 0,
        1 | 4 => queue.len(),
        _ => rng.index(queue.len() + 1),
    };
    let mut new = safe.to_vec();
    queue[..kept].iter().for_each(|c| c.apply(&mut new));
    match mode {
        // A escrita seguinte ficou pela metade, num limite de setor.
        2 => {
            if let Some(Change::Write(pos, d)) = queue.get(kept) {
                let end = (pos + rng.index(d.len() + 1)) / SECTOR * SECTOR;
                if end > *pos {
                    Change::Write(*pos, d[..end - pos].to_vec()).apply(&mut new);
                }
            }
        }
        // As páginas chegaram fora de ordem: umas novas, outras antigas, ou zeros
        // onde o arquivo cresceu.
        3 | 4 => {
            let grain = if rng.chance(0.5) { PAGE } else { SECTOR };
            let size = new.len();
            for start in (0..size).step_by(grain) {
                let end = (start + grain).min(size);
                if new[start..end] != *safe.get(start..end).unwrap_or_default() && rng.chance(0.5) {
                    for (i, b) in new[start..end].iter_mut().enumerate() {
                        *b = safe.get(start + i).copied().unwrap_or(0);
                    }
                }
            }
        }
        _ => {}
    }
    new
}

impl Fs for SimDisk {
    fn open(&self, path: &Path, mode: OpenMode) -> io::Result<Box<dyn File>> {
        let parts = split(path)?;
        let mut s = self.lock();
        let node = match s.find(&parts) {
            Some(_) if mode == OpenMode::CreateNew => {
                s.look()?;
                return Err(ErrorKind::AlreadyExists.into());
            }
            Some(n) => {
                s.look()?;
                if matches!(s.nodes[&n], Node::Dir { .. }) {
                    return Err(wrong_kind());
                }
                n
            }
            None if matches!(mode, OpenMode::Read | OpenMode::ReadWrite) => {
                s.look()?;
                return Err(ErrorKind::NotFound.into());
            }
            None => {
                let dies = s.step("criar", parts.len() as u64, 0)?;
                let (dir, name) = s.parent(&parts)?;
                if s.full {
                    return Err(ErrorKind::StorageFull.into());
                }
                let n = s.add(Node::File {
                    now: Vec::new(),
                    safe: Vec::new(),
                    queue: Vec::new(),
                });
                if s.happens(dies) {
                    s.rename(vec![(dir, name, Some(n))]);
                }
                s.end(dies)?;
                n
            }
        };
        s.next_handle += 1;
        Ok(Box::new(SimFile {
            disk: self.clone(),
            node,
            id: s.next_handle,
            boot: s.boot,
            writable: mode != OpenMode::Read,
        }))
    }

    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        let parts = split(path)?;
        let mut s = self.lock();
        s.look()?;
        for i in 1..=parts.len() {
            match s.find(&parts[..i]) {
                Some(n) if matches!(s.nodes[&n], Node::Dir { .. }) => {}
                Some(_) => return Err(ErrorKind::AlreadyExists.into()),
                None => {
                    let dies = s.step("pasta", i as u64, 0)?;
                    let (dir, name) = s.parent(&parts[..i])?;
                    if s.full {
                        return Err(ErrorKind::StorageFull.into());
                    }
                    let n = s.add(Node::dir());
                    if s.happens(dies) {
                        s.rename(vec![(dir, name, Some(n))]);
                    }
                    s.end(dies)?;
                }
            }
        }
        Ok(())
    }

    fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        let parts = split(path)?;
        let mut s = self.lock();
        s.look()?;
        let n = s.find(&parts).ok_or(ErrorKind::NotFound)?;
        let Node::Dir { now, .. } = &s.nodes[&n] else {
            return Err(wrong_kind());
        };
        let mut v: Vec<DirEntry> = now
            .iter()
            .map(|(name, n)| DirEntry {
                path: path.join(name),
                is_dir: matches!(s.nodes[n], Node::Dir { .. }),
                len: s.size(*n),
            })
            .collect();
        // Nenhum sistema de arquivos promete ordem.
        s.rng.shuffle(&mut v);
        Ok(v)
    }

    fn exists(&self, path: &Path) -> io::Result<bool> {
        let parts = split(path)?;
        let mut s = self.lock();
        s.look()?;
        Ok(s.find(&parts).is_some())
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let (from, to) = (split(from)?, split(to)?);
        let mut s = self.lock();
        let dies = s.step("renomear", from.len() as u64, to.len() as u64)?;
        let n = s.find(&from).ok_or(ErrorKind::NotFound)?;
        if let Some(old) = s.find(&to) {
            match (&s.nodes[&n], &s.nodes[&old]) {
                (Node::File { .. }, Node::File { .. }) => {}
                (Node::Dir { .. }, Node::Dir { now, .. }) if now.is_empty() => {}
                _ => return Err(wrong_kind()),
            }
        }
        let (da, na) = s.parent(&from)?;
        let (db, nb) = s.parent(&to)?;
        if s.happens(dies) && (da, &na) != (db, &nb) {
            s.rename(vec![(da, na, None), (db, nb, Some(n))]);
        }
        s.end(dies)
    }

    fn remove_file(&self, path: &Path) -> io::Result<()> {
        let parts = split(path)?;
        let mut s = self.lock();
        let dies = s.step("apagar", parts.len() as u64, 0)?;
        let n = s.find(&parts).ok_or(ErrorKind::NotFound)?;
        if matches!(s.nodes[&n], Node::Dir { .. }) {
            return Err(wrong_kind());
        }
        let (dir, name) = s.parent(&parts)?;
        if s.happens(dies) {
            s.rename(vec![(dir, name, None)]);
        }
        s.end(dies)
    }

    fn sync_dir(&self, path: &Path) -> io::Result<()> {
        let parts = split(path)?;
        let mut s = self.lock();
        let dies = s.step("sync_dir", parts.len() as u64, 0)?;
        let n = s.find(&parts).ok_or(ErrorKind::NotFound)?;
        let p = s.faults.sync_error;
        if s.rng.chance(p) {
            return Err(planned_error());
        }
        if s.happens(dies) {
            s.sync(n);
        }
        s.end(dies)
    }
}

/// Um arquivo aberto no [`SimDisk`].
struct SimFile {
    disk: SimDisk,
    node: u64,
    id: u64,
    boot: u64,
    writable: bool,
}

impl fmt::Debug for SimFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SimFile({})", self.node)
    }
}

impl Drop for SimFile {
    fn drop(&mut self) {
        let mut s = self.disk.lock();
        if s.locks.get(&self.node) == Some(&self.id) {
            s.locks.remove(&self.node);
        }
    }
}

impl SimFile {
    fn state(&self) -> io::Result<MutexGuard<'_, State>> {
        let s = self.disk.lock();
        if s.boot == self.boot {
            Ok(s)
        } else {
            Err(off())
        }
    }

    fn state_to_write(&self) -> io::Result<MutexGuard<'_, State>> {
        if self.writable {
            self.state()
        } else {
            Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "aberto só para leitura",
            ))
        }
    }
}

impl File for SimFile {
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> io::Result<usize> {
        let mut s = self.state()?;
        s.look()?;
        let Faults {
            read_error,
            short_io,
            ..
        } = s.faults;
        if s.rng.chance(read_error) {
            return Err(planned_error());
        }
        let short = s.rng.chance(short_io);
        let Node::File { now, .. } = &s.nodes[&self.node] else {
            return Err(wrong_kind());
        };
        let rest = now.get(pos as usize..).unwrap_or_default();
        let mut n = rest.len().min(buf.len());
        buf[..n].copy_from_slice(&rest[..n]);
        if short && n > 1 {
            n = s.rng.between(1, n as u64) as usize;
        }
        Ok(n)
    }

    fn write_at(&self, pos: u64, buf: &[u8]) -> io::Result<usize> {
        let mut s = self.state_to_write()?;
        if buf.is_empty() {
            return Ok(0);
        }
        let dies = s.step("escrever", self.node, pos)?;
        s.mark(hash(buf));
        let Faults {
            write_error,
            short_io,
            ..
        } = s.faults;
        if s.rng.chance(write_error) {
            return Err(planned_error());
        }
        let size = s.size(self.node) as usize;
        let mut n = buf.len();
        let grows = (pos as usize + n).saturating_sub(size);
        let fits = s.room(grows);
        if fits < grows {
            n = n.saturating_sub(grows - fits);
            if n == 0 {
                return Err(ErrorKind::StorageFull.into());
            }
        }
        if n > 1 && s.rng.chance(short_io) {
            n = s.rng.between(1, n as u64) as usize;
        }
        s.mark(n as u64);
        if s.happens(dies) {
            s.change(self.node, Change::Write(pos as usize, buf[..n].to_vec()))?;
        }
        s.end(dies)?;
        Ok(n)
    }

    fn len(&self) -> io::Result<u64> {
        let mut s = self.state()?;
        s.look()?;
        Ok(s.size(self.node))
    }

    fn set_len(&self, len: u64) -> io::Result<()> {
        let mut s = self.state_to_write()?;
        let dies = s.step("cortar", self.node, len)?;
        let grows = (len as usize).saturating_sub(s.size(self.node) as usize);
        if s.room(grows) < grows {
            return Err(ErrorKind::StorageFull.into());
        }
        if s.happens(dies) {
            s.change(self.node, Change::Resize(len as usize))?;
        }
        s.end(dies)
    }

    fn sync(&self) -> io::Result<()> {
        let mut s = self.state()?;
        let planned = matches!(s.planned.get(&(s.ops + 1)), Some(Fault::Error));
        let p = s.faults.sync_error;
        let step = s.step("sync", self.node, 0);
        if planned || (step.is_ok() && s.rng.chance(p)) {
            if let Some(Node::File { queue, .. }) = s.nodes.get_mut(&self.node) {
                queue.clear();
            }
            return Err(planned_error());
        }
        let dies = step?;
        if s.happens(dies) {
            s.sync(self.node);
        }
        s.end(dies)
    }

    fn try_lock(&self) -> io::Result<bool> {
        let mut s = self.state()?;
        s.look()?;
        let owner = *s.locks.entry(self.node).or_insert(self.id);
        Ok(owner == self.id)
    }
}
