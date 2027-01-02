//! Uma chave por trajetória, fora do log. Destruir a chave é apagar os dados: os
//! blocos continuam no arquivo, e ninguém mais os abre.
//!
//! As chaves ficam em arquivos de até 1.024, cada uma na sua vaga:
//!
//! ```text
//! cabeçalho, 64 bytes: "JPKEYS01", db_id, zeros, crc32c
//! vaga, 96 bytes:
//!  0  u64  trajectory_id
//!  8  u8   1 viva, 2 destruída
//!  9  u8   1 se está cifrada com a chave mestra
//! 10  zeros
//! 12  [12] nonce
//! 24  [48] chave e etiqueta do Poly1305, ou chave e zeros
//! 72  zeros
//! 92  u32  crc32c
//! ```
//!
//! **Chave nova** entra no fim do último arquivo. **Chave destruída** reescreve o
//! arquivo inteiro sem ela e o troca de uma vez só: uma queda no meio não leva as
//! vizinhas. Um arquivo por chave, como no HeraclitusDB, seriam um milhão de
//! arquivos para um milhão de trajetórias.
//!
//! Nenhuma chave fica na memória além do uso.
//!
//! O nome da trajetória e o endereço da mídia vão ao log cifrados por outra chave,
//! derivada desta: some junto com ela.

use crate::frame::u64_at;
use chacha20poly1305::aead::AeadInOut;
use chacha20poly1305::{ChaCha20Poly1305, KeyInit};
use jepa_types::error::IoContext;
use jepa_types::io::{Env, OpenMode};
use jepa_types::{BlockCipher, Error, Result, TrajectoryId};
use std::collections::HashMap;
use std::fmt;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use zeroize::{Zeroize, Zeroizing};

const MAGIC: [u8; 8] = *b"JPKEYS01";
const HEADER: usize = 64;
const SLOT: usize = 96;
const SLOTS: usize = 1024;
const MAX_FILE: u64 = (HEADER + SLOT * SLOTS) as u64;
const EXT: &str = ".jpk";
const LIVE: u8 = 1;
const DESTROYED: u8 = 2;
const TAG: usize = 16;
const NONCE: usize = 12;
/// Separa a chave dos nomes da dos blocos: as duas sorteiam *nonces* à sua maneira.
const NAMES: &str = "jepadb 2027-01-02 nome e mídia da trajetória v1";

/// A chave que cifra as outras. Fica fora da pasta do banco: sem ela, uma cópia
/// da pasta não abre nenhum bloco cifrado.
#[derive(Clone)]
pub struct MasterKey(Zeroizing<[u8; 32]>);

impl fmt::Debug for MasterKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MasterKey(..)")
    }
}

impl MasterKey {
    pub fn new(key: [u8; 32]) -> Self {
        Self(Zeroizing::new(key))
    }

    /// Lê de um arquivo com 32 bytes, ou com 64 dígitos hexadecimais.
    pub fn load(env: &Env, path: &Path) -> Result<Self> {
        let b = Zeroizing::new(
            env.read(path, 4096)
                .ctx(|| format!("ler a chave mestra em {}", path.display()))?,
        );
        if let Ok(k) = <[u8; 32]>::try_from(&b[..]) {
            return Ok(Self::new(k));
        }
        let hex: Option<Vec<u8>> = std::str::from_utf8(&b)
            .ok()
            .map(str::trim)
            .filter(|s| s.len() == 64 && s.is_ascii())
            .and_then(|s| {
                (0..32)
                    .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok())
                    .collect()
            });
        let hex = Zeroizing::new(hex.unwrap_or_default());
        <[u8; 32]>::try_from(&hex[..]).map(Self::new).map_err(|_| {
            Error::Invalid(format!(
                "a chave mestra em {} precisa ter 32 bytes, ou 64 dígitos hexadecimais",
                path.display()
            ))
        })
    }
}

/// A cifra dos blocos de uma trajetória.
pub struct TrajectoryCipher(ChaCha20Poly1305);

impl fmt::Debug for TrajectoryCipher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TrajectoryCipher(..)")
    }
}

impl BlockCipher for TrajectoryCipher {
    fn overhead(&self) -> usize {
        TAG
    }
    fn seal(&self, nonce: &[u8; 12], aad: &[u8], part: &mut [u8]) -> Result<()> {
        let erro = || Error::Invalid("parte de bloco impossível de cifrar".into());
        let (texto, lugar) = part.split_last_chunk_mut::<TAG>().ok_or_else(erro)?;
        let etiqueta = self
            .0
            .encrypt_inout_detached(&(*nonce).into(), aad, texto.into())
            .map_err(|_| erro())?;
        lugar.copy_from_slice(&etiqueta);
        Ok(())
    }
    fn open(&self, nonce: &[u8; 12], aad: &[u8], part: &mut [u8]) -> Result<()> {
        let erro = || Error::Corrupt("a parte cifrada não confere".into());
        let (texto, etiqueta) = part.split_last_chunk_mut::<TAG>().ok_or_else(erro)?;
        self.0
            .decrypt_inout_detached(&(*nonce).into(), aad, texto.into(), &(*etiqueta).into())
            .map_err(|_| erro())
    }
}

fn names_cipher(key: &[u8; 32]) -> TrajectoryCipher {
    let k = Zeroizing::new(blake3::derive_key(NAMES, key));
    TrajectoryCipher(ChaCha20Poly1305::new(&(*k).into()))
}

/// Abre nomes. Veja [`KeyStore::names`].
pub struct Names<'a> {
    keys: &'a KeyStore,
    /// O último arquivo de chaves lido.
    file: Option<(u32, Zeroizing<Vec<u8>>)>,
}

impl fmt::Debug for Names<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Names(..)")
    }
}

impl Names<'_> {
    /// O contrário de [`KeyStore::seal_name`].
    pub fn open(&mut self, t: TrajectoryId, sealed: &[u8]) -> Result<Vec<u8>> {
        let place = self.keys.lock().places.get(&t.0).copied();
        let p = place.ok_or(Error::KeyMissing(t))?;
        if p.destroyed {
            return Err(Error::Shredded(t));
        }
        if self.file.as_ref().is_none_or(|(n, _)| *n != p.file) {
            let path = self.keys.dir.join(name(p.file));
            let b = self.keys.env.read(&path, MAX_FILE);
            let b = b.ctx(|| format!("ler {}", path.display()))?;
            self.file = Some((p.file, Zeroizing::new(b)));
        }
        let at = HEADER + p.slot as usize * SLOT;
        let slot = self.file.as_ref().and_then(|(_, b)| b.get(at..at + SLOT));
        let key = self.keys.unwrap(t, slot.unwrap_or_default())?;
        let (nonce, text) = sealed
            .split_first_chunk::<NONCE>()
            .ok_or_else(|| Error::Corrupt(format!("o nome cifrado da trajetória {t} é curto")))?;
        let mut text = text.to_vec();
        names_cipher(&key).open(nonce, &self.keys.name_aad(t.0), &mut text)?;
        text.truncate(text.len() - TAG);
        Ok(text)
    }
}

/// O que a abertura encontrou.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeyStoreReport {
    pub live: u64,
    pub destroyed: u64,
    /// Vagas que não conferem. No fim do último arquivo é o resto de uma queda;
    /// em qualquer outro lugar é uma chave perdida.
    pub unreadable: u64,
}

#[derive(Debug, Clone, Copy)]
struct Place {
    file: u32,
    slot: u16,
    destroyed: bool,
}

#[derive(Debug, Default)]
struct Keys {
    places: HashMap<u64, Place>,
    /// O arquivo que recebe chaves novas, e a próxima vaga dele. Nunca é um que
    /// tinha vaga ilegível ao abrir: por cima dela não se escreve.
    file: u32,
    slot: u16,
    /// Depois de um `fsync` que falhou não se aceita chave nova.
    dead: bool,
}

#[derive(Debug)]
pub struct KeyStore {
    env: Env,
    dir: PathBuf,
    db_id: [u8; 16],
    master: Option<MasterKey>,
    keys: Mutex<Keys>,
}

struct Slot {
    trajectory: u64,
    state: u8,
    wrapped: bool,
    nonce: [u8; 12],
    key: Zeroizing<[u8; 48]>,
}

fn sealed(b: &mut [u8]) {
    let n = b.len() - 4;
    let c = crc32c::crc32c(&b[..n]);
    b[n..].copy_from_slice(&c.to_le_bytes());
}

fn checks(b: &[u8]) -> bool {
    let n = b.len() - 4;
    b[n..] == crc32c::crc32c(&b[..n]).to_le_bytes()
}

impl Slot {
    fn encode(&self) -> Zeroizing<[u8; SLOT]> {
        let mut b = Zeroizing::new([0u8; SLOT]);
        b[..8].copy_from_slice(&self.trajectory.to_le_bytes());
        b[8] = self.state;
        b[9] = self.wrapped as u8;
        b[12..24].copy_from_slice(&self.nonce);
        b[24..72].copy_from_slice(&self.key[..]);
        sealed(&mut b[..]);
        b
    }
    fn decode(b: &[u8]) -> Option<Self> {
        if b.len() != SLOT || !checks(b) || !matches!(b[8], LIVE | DESTROYED) || b[9] > 1 {
            return None;
        }
        let mut s = Self {
            trajectory: u64_at(b, 0),
            state: b[8],
            wrapped: b[9] == 1,
            nonce: [0; 12],
            key: Zeroizing::new([0; 48]),
        };
        s.nonce.copy_from_slice(&b[12..24]);
        s.key.copy_from_slice(&b[24..72]);
        Some(s)
    }
}

fn name(n: u32) -> String {
    format!("{n:010}{EXT}")
}

/// Cobre de zeros antes de apagar: só o nome sumir deixaria as chaves no disco.
fn wipe(env: &Env, path: &Path) -> std::io::Result<()> {
    let f = env.fs.open(path, OpenMode::ReadWrite)?;
    f.write_all_at(0, &vec![0; f.len()?.min(MAX_FILE) as usize])?;
    f.sync()?;
    env.fs.remove_file(path)
}

impl KeyStore {
    pub fn open(
        env: Env,
        dir: &Path,
        db_id: [u8; 16],
        master: Option<MasterKey>,
    ) -> Result<(Self, KeyStoreReport)> {
        let what = || format!("abrir as chaves em {}", dir.display());
        env.create_dir(dir).ctx(what)?;
        let entradas = env.fs.read_dir(dir).ctx(what)?;
        // O arquivo de uma troca que uma queda interrompeu também tem chaves.
        let meio = format!("{EXT}.tmp");
        for e in &entradas {
            if e.path.to_str().is_some_and(|n| n.ends_with(&meio)) {
                wipe(&env, &e.path).ctx(what)?;
            }
        }
        let mut files: Vec<u32> = entradas
            .iter()
            .filter_map(|e| {
                let n = e.path.file_name()?.to_str()?.strip_suffix(EXT)?;
                n.parse().ok()
            })
            .collect();
        files.sort_unstable();
        let mut keys = Keys::default();
        let mut report = KeyStoreReport::default();
        let mut ultimo = Zeroizing::new(Vec::new());
        for n in files {
            let path = dir.join(name(n));
            let b = Zeroizing::new(
                env.read(&path, MAX_FILE)
                    .ctx(|| format!("ler {}", path.display()))?,
            );
            let head = b.get(..HEADER).filter(|h| checks(h) && h[..8] == MAGIC);
            let Some(head) = head else {
                return Err(Error::Corrupt(format!(
                    "{}: o cabeçalho das chaves não confere",
                    path.display()
                )));
            };
            if head[8..24] != db_id {
                return Err(Error::Corrupt(format!(
                    "{}: chaves de outro banco",
                    path.display()
                )));
            }
            let mut ruins = 0;
            let vagas = (b.len() - HEADER).div_ceil(SLOT);
            for i in 0..vagas {
                let vaga = b
                    .get(HEADER + i * SLOT..HEADER + (i + 1) * SLOT)
                    .and_then(Slot::decode);
                let Some(s) = vaga else {
                    ruins += 1;
                    continue;
                };
                let destroyed = s.state == DESTROYED;
                let place = Place {
                    file: n,
                    slot: i as u16,
                    destroyed,
                };
                if keys.places.insert(s.trajectory, place).is_some() {
                    return Err(Error::Corrupt(format!(
                        "{}: a trajetória {} tem duas chaves",
                        path.display(),
                        s.trajectory
                    )));
                }
                if destroyed {
                    report.destroyed += 1;
                } else {
                    report.live += 1;
                }
            }
            ultimo = b;
            report.unreadable += ruins;
            (keys.file, keys.slot) = if ruins > 0 {
                (n, SLOTS as u16)
            } else {
                (n, vagas as u16)
            };
        }
        if keys.file == 0 {
            keys.slot = SLOTS as u16;
        } else {
            // As últimas chaves podem estar só na memória do sistema, e depois de
            // um `fsync` que falhou ele as dá por gravadas: escreve de novo. No
            // mesmo lugar, porque um arquivo trocado deixaria no disco uma cópia
            // das chaves que ninguém mais alcança para destruir.
            let path = dir.join(name(keys.file));
            let f = env.fs.open(&path, OpenMode::ReadWrite).ctx(what)?;
            f.write_all_at(0, &ultimo)
                .and_then(|()| f.sync())
                .ctx(what)?;
        }
        Ok((
            Self {
                env,
                dir: dir.to_owned(),
                db_id,
                master,
                keys: Mutex::new(keys),
            },
            report,
        ))
    }

    fn lock(&self) -> MutexGuard<'_, Keys> {
        self.keys.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn aad(&self, t: u64) -> Vec<u8> {
        [b"jepadb.key.v1\0", &self.db_id[..], &t.to_le_bytes()].concat()
    }

    fn header(&self) -> [u8; HEADER] {
        let mut b = [0u8; HEADER];
        b[..8].copy_from_slice(&MAGIC);
        b[8..24].copy_from_slice(&self.db_id);
        sealed(&mut b);
        b
    }

    fn new_slot(&self, t: TrajectoryId) -> Result<Slot> {
        let what = || "sortear uma chave".to_owned();
        let mut s = Slot {
            trajectory: t.0,
            state: LIVE,
            wrapped: self.master.is_some(),
            nonce: [0; 12],
            key: Zeroizing::new([0; 48]),
        };
        self.env.entropy.fill(&mut s.key[..32]).ctx(what)?;
        if let Some(m) = &self.master {
            s.nonce = self.env.random().ctx(what)?;
            let mut v = Zeroizing::new(s.key[..32].to_vec());
            // Reservado antes, para a chave em claro não ficar para trás.
            v.reserve_exact(TAG);
            ChaCha20Poly1305::new(&(*m.0).into())
                .encrypt_in_place(&s.nonce.into(), &self.aad(t.0), &mut *v)
                .map_err(|_| Error::Invalid("cifrar a chave".into()))?;
            s.key.copy_from_slice(&v);
        }
        Ok(s)
    }

    /// Cria uma chave para cada trajetória e volta com elas no disco. Quem já
    /// tem chave viva fica com a que tem: foi criada antes de uma queda, e nada
    /// chegou a ser confirmado com ela.
    pub fn create(&self, trajectories: &[TrajectoryId]) -> Result<()> {
        let mut k = self.lock();
        if k.dead {
            return Err(Error::ReadOnly(
                "uma gravação de chaves falhou; reabra o banco".into(),
            ));
        }
        let mut novas: Vec<TrajectoryId> = Vec::new();
        for t in trajectories {
            match k.places.get(&t.0) {
                Some(p) if p.destroyed => return Err(Error::Shredded(*t)),
                Some(_) => {}
                None => novas.push(*t),
            }
        }
        novas.sort_unstable();
        novas.dedup();
        let mut resto = &novas[..];
        while !resto.is_empty() {
            if k.slot as usize >= SLOTS {
                let path = self.dir.join(name(k.file + 1));
                self.env
                    .publish(&path, &self.header())
                    .ctx(|| format!("criar {}", path.display()))?;
                k.file += 1;
                k.slot = 0;
            }
            let n = resto.len().min(SLOTS - k.slot as usize);
            let (agora, depois) = resto.split_at(n);
            let mut bytes = Zeroizing::new(Vec::with_capacity(n * SLOT));
            for t in agora {
                bytes.extend_from_slice(&self.new_slot(*t)?.encode()[..]);
            }
            let path = self.dir.join(name(k.file));
            let what = || format!("gravar chaves em {}", path.display());
            let f = self.env.fs.open(&path, OpenMode::ReadWrite).ctx(what)?;
            let at = (HEADER + k.slot as usize * SLOT) as u64;
            if let Err(e) = f.write_all_at(at, &bytes) {
                k.dead = f.set_len(at).is_err();
                return Err(Error::io(what(), &e));
            }
            if let Err(e) = f.sync() {
                k.dead = true;
                return Err(Error::io(what(), &e));
            }
            for t in agora {
                let p = Place {
                    file: k.file,
                    slot: k.slot,
                    destroyed: false,
                };
                k.places.insert(t.0, p);
                k.slot += 1;
            }
            resto = depois;
        }
        Ok(())
    }

    /// Copia todas as chaves para `dir`, como estão: as destruídas vão destruídas, e as
    /// cifradas continuam precisando da mesma chave mestra.
    pub fn copy_to(&self, dir: &Path) -> Result<()> {
        // Com a tranca, nenhuma nasce nem é destruída no meio.
        let k = self.lock();
        let what = || format!("copiar as chaves para {}", dir.display());
        self.env.create_dir(dir).ctx(what)?;
        for n in 1..=k.file {
            let b = match self.env.read(&self.dir.join(name(n)), MAX_FILE) {
                // As chaves dele já se perderam, e a abertura disse. As outras vão.
                Err(e) if e.kind() == ErrorKind::NotFound => continue,
                b => Zeroizing::new(b.ctx(what)?),
            };
            self.env.publish(&dir.join(name(n)), &b).ctx(what)?;
        }
        Ok(())
    }

    /// A cifra da trajetória, com a chave lida agora do disco.
    pub fn cipher(&self, t: TrajectoryId) -> Result<TrajectoryCipher> {
        let key = self.key(t)?;
        Ok(TrajectoryCipher(ChaCha20Poly1305::new(&(*key).into())))
    }

    /// Cifra o nome de uma trajetória, que já tem chave: *nonce*, texto e etiqueta.
    pub fn seal_name(&self, t: TrajectoryId, mut name: Vec<u8>) -> Result<Vec<u8>> {
        let nonce: [u8; NONCE] = self
            .env
            .random()
            .ctx(|| "cifrar o nome da trajetória".to_owned())?;
        name.resize(name.len() + TAG, 0);
        let c = names_cipher(&*self.key(t)?);
        c.seal(&nonce, &self.name_aad(t.0), &mut name)?;
        Ok([&nonce[..], &name].concat())
    }

    /// Para abrir os nomes de muitas trajetórias: em ordem de número, cada arquivo de
    /// chaves é lido uma vez só.
    pub fn names(&self) -> Names<'_> {
        Names {
            keys: self,
            file: None,
        }
    }

    fn name_aad(&self, t: u64) -> Vec<u8> {
        [b"jepadb.name.v1\0", &self.db_id[..], &t.to_le_bytes()].concat()
    }

    fn key(&self, t: TrajectoryId) -> Result<Zeroizing<[u8; 32]>> {
        // Com a tranca: uma chave sendo destruída não pode ser lida no meio.
        let k = self.lock();
        let p = *k.places.get(&t.0).ok_or(Error::KeyMissing(t))?;
        if p.destroyed {
            return Err(Error::Shredded(t));
        }
        let path = self.dir.join(name(p.file));
        let mut b = Zeroizing::new([0u8; SLOT]);
        self.env
            .fs
            .open(&path, OpenMode::Read)
            .and_then(|f| f.read_exact_at((HEADER + p.slot as usize * SLOT) as u64, &mut b[..]))
            .ctx(|| format!("ler uma chave em {}", path.display()))?;
        drop(k);
        self.unwrap(t, &b[..])
    }

    /// A chave que está nesta vaga.
    fn unwrap(&self, t: TrajectoryId, slot: &[u8]) -> Result<Zeroizing<[u8; 32]>> {
        let s = Slot::decode(slot)
            .filter(|s| s.trajectory == t.0)
            .ok_or_else(|| Error::Corrupt(format!("a chave da trajetória {t} não confere")))?;
        if s.state != LIVE {
            return Err(Error::Shredded(t));
        }
        let mut key = Zeroizing::new([0u8; 32]);
        if s.wrapped {
            let m = self.master.as_ref().ok_or_else(|| {
                Error::Invalid("as chaves estão cifradas: abra o banco com a chave mestra".into())
            })?;
            let mut v = Zeroizing::new(s.key.to_vec());
            ChaCha20Poly1305::new(&(*m.0).into())
                .decrypt_in_place(&s.nonce.into(), &self.aad(t.0), &mut *v)
                .map_err(|_| Error::Invalid("a chave mestra não é a deste banco".into()))?;
            key.copy_from_slice(&v);
        } else {
            key.copy_from_slice(&s.key[..32]);
        }
        Ok(key)
    }

    /// Destrói a chave. Depois disto os dados não voltam. Repetir não é erro.
    ///
    /// O arquivo antigo também é coberto de zeros, e isso é o melhor que um
    /// programa consegue: um SSD pode guardar a página velha por um tempo. Com
    /// chave mestra, o que sobrar lá está cifrado.
    pub fn destroy(&self, t: TrajectoryId) -> Result<()> {
        let mut k = self.lock();
        let Some(p) = k.places.get(&t.0).copied() else {
            return Err(Error::KeyMissing(t));
        };
        if p.destroyed {
            return Ok(());
        }
        let path = self.dir.join(name(p.file));
        let what = || format!("destruir uma chave em {}", path.display());
        let mut b = Zeroizing::new(self.env.read(&path, MAX_FILE).ctx(what)?);
        let vaga = Slot {
            trajectory: t.0,
            state: DESTROYED,
            wrapped: false,
            nonce: [0; 12],
            key: Zeroizing::new([0; 48]),
        };
        let at = HEADER + p.slot as usize * SLOT;
        b[at..at + SLOT].copy_from_slice(&vaga.encode()[..]);
        let antigo = self.env.fs.open(&path, OpenMode::ReadWrite).ctx(what)?;
        let publicado = self.env.publish(&path, &b);
        // O arquivo temporário de uma troca que falhou também tem chaves.
        if publicado.is_err() {
            let tmp = self.dir.join(format!("{}.tmp", name(p.file)));
            let _ = wipe(&self.env, &tmp);
        }
        publicado.ctx(what)?;
        if let Some(x) = k.places.get_mut(&t.0) {
            x.destroyed = true;
        }
        b.zeroize();
        b.resize(at + SLOT, 0);
        let _ = antigo.write_all_at(0, &b).and_then(|()| antigo.sync());
        Ok(())
    }

    /// Uma gravação de chaves falhou, e não se sabe o que ficou no disco.
    pub fn is_broken(&self) -> bool {
        self.lock().dead
    }

    /// Se a trajetória tem chave viva.
    pub fn is_live(&self, t: TrajectoryId) -> bool {
        self.lock().places.get(&t.0).is_some_and(|p| !p.destroyed)
    }

    /// As trajetórias com chave viva, em ordem.
    pub fn live(&self) -> Vec<TrajectoryId> {
        let k = self.lock();
        let vivas = k.places.iter().filter(|(_, p)| !p.destroyed);
        let mut v: Vec<_> = vivas.map(|(t, _)| TrajectoryId(*t)).collect();
        v.sort_unstable();
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: [u8; 16] = [3; 16];

    fn open(d: &Path, m: Option<[u8; 32]>) -> Result<(KeyStore, KeyStoreReport)> {
        KeyStore::open(Env::os(), d, ID, m.map(MasterKey::new))
    }
    fn ids(r: std::ops::Range<u64>) -> Vec<TrajectoryId> {
        r.map(TrajectoryId).collect()
    }
    fn selar(k: &KeyStore, t: u64) -> Vec<u8> {
        let mut v = format!("trajetoria {t}").into_bytes();
        v.resize(v.len() + TAG, 0);
        let c = k.cipher(TrajectoryId(t)).unwrap();
        c.seal(&[1; 12], b"cabecalho", &mut v).unwrap();
        v
    }
    fn abrir(k: &KeyStore, t: u64, v: &[u8]) -> Result<Vec<u8>> {
        let mut v = v.to_vec();
        k.cipher(TrajectoryId(t))?
            .open(&[1; 12], b"cabecalho", &mut v)?;
        v.truncate(v.len() - TAG);
        Ok(v)
    }

    /// Um bit na parte, na etiqueta, no que vai junto ou no *nonce*: não abre, e
    /// não entrega nada decifrado.
    #[test]
    fn a_cifra_recusa_tudo_o_que_mudou() {
        let d = tempfile::tempdir().unwrap();
        let (k, _) = open(d.path(), None).unwrap();
        k.create(&ids(1..2)).unwrap();
        let (c, certo) = (k.cipher(TrajectoryId(1)).unwrap(), selar(&k, 1));
        for bit in 0..certo.len() * 8 {
            let mut v = certo.clone();
            v[bit / 8] ^= 1 << (bit % 8);
            let estragado = v.clone();
            let e = c.open(&[1; 12], b"cabecalho", &mut v).unwrap_err();
            assert_eq!(e.code(), "JEPA_E_CORRUPT");
            assert_eq!(v, estragado);
        }
        let mut nonce = [1; 12];
        nonce[11] = 0;
        assert!(c.open(&nonce, b"cabecalho", &mut certo.clone()).is_err());
        assert!(c.open(&[1; 12], b"cabecalh0", &mut certo.clone()).is_err());
        // Menor que a etiqueta.
        assert!(c.open(&[1; 12], b"", &mut [0; 15]).is_err());
        assert!(c.seal(&[1; 12], b"", &mut [0; 15]).is_err());
    }

    #[test]
    fn jepa_0008_r17_o_nome_cifrado_so_abre_onde_foi_feito() {
        let (d, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        for master in [None, Some([8; 32])] {
            let d = d.path().join(format!("{}", master.is_some()));
            let (k, _) = open(&d, master).unwrap();
            k.create(&ids(1..1500)).unwrap();
            let (t, name) = (TrajectoryId(1), b"consulta da Ana".to_vec());
            let sealed = k.seal_name(t, name.clone()).unwrap();
            assert_eq!(k.names().open(t, &sealed).unwrap(), name);

            // Cada vez com outro *nonce*: dois nomes iguais não se parecem.
            let again = k.seal_name(t, name.clone()).unwrap();
            assert!(again[..NONCE] != sealed[..NONCE] && again[NONCE..] != sealed[NONCE..]);
            // A chave dos blocos não abre: a dos nomes é outra.
            let (nonce, text) = sealed.split_first_chunk().unwrap();
            let blocks = k.cipher(t).unwrap();
            let aad = k.name_aad(t.0);
            assert!(blocks.open(nonce, &aad, &mut text.to_vec()).is_err());
            // Nem com a própria chave, se o que vai junto é de outra trajetória ou de
            // outro banco.
            let names = names_cipher(&k.key(t).unwrap());
            assert!(names.open(nonce, &aad, &mut text.to_vec()).is_ok());
            assert!(names
                .open(nonce, &k.name_aad(2), &mut text.to_vec())
                .is_err());
            let (far, _) = KeyStore::open(Env::os(), other.path(), [4; 16], None).unwrap();
            assert!(names
                .open(nonce, &far.name_aad(1), &mut text.to_vec())
                .is_err());

            let code = |t, b: &[u8]| k.names().open(TrajectoryId(t), b).unwrap_err().code();
            for bit in 0..sealed.len() * 8 {
                let mut bad = sealed.clone();
                bad[bit / 8] ^= 1 << (bit % 8);
                assert_eq!(code(1, &bad), "JEPA_E_CORRUPT");
            }
            for n in 0..sealed.len() {
                assert_eq!(code(1, &sealed[..n]), "JEPA_E_CORRUPT");
            }
            assert_eq!(code(2, &sealed), "JEPA_E_CORRUPT");
            assert_eq!(code(9999, &sealed), "JEPA_E_KEY_MISSING");

            // Muitos de uma vez, em mais de um arquivo de chaves, e fora de ordem.
            let all: Vec<_> = ids(1..1500)
                .into_iter()
                .map(|t| (t, k.seal_name(t, t.0.to_string().into()).unwrap()))
                .collect();
            let mut names = k.names();
            for (t, s) in all.iter().chain(all.iter().rev().step_by(700)) {
                assert_eq!(names.open(*t, s).unwrap(), t.0.to_string().into_bytes());
            }
            k.destroy(t).unwrap();
            assert_eq!(code(1, &sealed), "JEPA_E_SHREDDED");
        }
    }

    #[test]
    fn destruir_uma_chave_nao_toca_nas_outras() {
        for m in [None, Some([8; 32])] {
            let d = tempfile::tempdir().unwrap();
            let (k, r) = open(d.path(), m).unwrap();
            assert_eq!(r, KeyStoreReport::default());
            k.create(&ids(1..1500)).unwrap();
            k.create(&ids(1400..1600)).unwrap();
            let selados: Vec<_> = [1, 1024, 1025, 1599].map(|t| (t, selar(&k, t))).into();
            let perdido = selar(&k, 700);
            k.destroy(TrajectoryId(700)).unwrap();
            k.destroy(TrajectoryId(700)).unwrap();
            drop(k);

            let (k, r) = open(d.path(), m).unwrap();
            assert_eq!((r.live, r.destroyed, r.unreadable), (1598, 1, 0));
            for (t, v) in &selados {
                assert_eq!(
                    abrir(&k, *t, v).unwrap(),
                    format!("trajetoria {t}").into_bytes()
                );
                let outra = if *t == 1 { 2 } else { t - 1 };
                assert_eq!(abrir(&k, outra, v).unwrap_err().code(), "JEPA_E_CORRUPT");
            }
            assert_eq!(
                abrir(&k, 700, &perdido).unwrap_err(),
                Error::Shredded(TrajectoryId(700))
            );
            // Uma trajetória apagada não volta com chave nova.
            assert_eq!(
                k.create(&ids(700..701)).unwrap_err().code(),
                "JEPA_E_SHREDDED"
            );
            assert_eq!(
                k.cipher(TrajectoryId(9999)).unwrap_err().code(),
                "JEPA_E_KEY_MISSING"
            );
            assert!(!k.live().contains(&TrajectoryId(700)));
        }
    }

    #[test]
    fn a_chave_mestra_nao_fica_na_pasta() {
        let d = tempfile::tempdir().unwrap();
        let (k, _) = open(d.path(), Some([8; 32])).unwrap();
        k.create(&ids(1..3)).unwrap();
        for errada in [None, Some([9; 32])] {
            let (k, _) = open(d.path(), errada).unwrap();
            let e = k.cipher(TrajectoryId(1)).unwrap_err();
            assert!(e.to_string().contains("mestra"), "{e}");
        }
        let p = d.path().join("m");
        for (texto, serve) in [
            ("ab".repeat(32) + "\n", true),
            ("x".repeat(32), true),
            ("curta".into(), false),
        ] {
            std::fs::write(&p, texto).unwrap();
            assert_eq!(MasterKey::load(&Env::os(), &p).is_ok(), serve);
        }
        assert_eq!(format!("{:?}", MasterKey::new([7; 32])), "MasterKey(..)");
    }

    /// Uma queda no meio da gravação de chaves novas: as antigas ficam, e as novas
    /// entram em outro arquivo, sem escrever por cima do que não se sabe ler.
    #[test]
    fn cauda_cortada_em_qualquer_ponto() {
        let d = tempfile::tempdir().unwrap();
        let (k, _) = open(d.path(), None).unwrap();
        k.create(&ids(1..4)).unwrap();
        let v = selar(&k, 2);
        let p = d.path().join(name(1));
        let antes = std::fs::metadata(&p).unwrap().len() as usize;
        k.create(&ids(4..6)).unwrap();
        drop(k);
        let tudo = std::fs::read(&p).unwrap();
        for corte in antes..tudo.len() {
            std::fs::write(&p, &tudo[..corte]).unwrap();
            let _ = std::fs::remove_file(d.path().join(name(2)));
            let (k, r) = open(d.path(), None).unwrap();
            let inteiras = (corte - antes) / SLOT;
            assert_eq!(r.live, 3 + inteiras as u64);
            assert_eq!(r.unreadable, !(corte - antes).is_multiple_of(SLOT) as u64);
            k.create(&ids(4..8)).unwrap();
            assert_eq!(abrir(&k, 2, &v).unwrap(), b"trajetoria 2");
            drop(k);
            let (k, r) = open(d.path(), None).unwrap();
            assert_eq!(r.live, 7);
            (1..8).for_each(|t| drop(selar(&k, t)));
        }
    }

    /// Um arquivo de chaves que se perdeu leva as dele. As outras ainda se copiam.
    #[test]
    fn arquivo_perdido_nao_impede_de_copiar_os_outros() {
        let (d, para) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (k, _) = open(d.path(), None).unwrap();
        k.create(&ids(1..1500)).unwrap();
        let v = selar(&k, 1400);
        drop(k);
        std::fs::remove_file(d.path().join(name(1))).unwrap();
        let (k, r) = open(d.path(), None).unwrap();
        assert_eq!(r.live, 475);
        k.copy_to(para.path()).unwrap();
        let (copia, r) = open(para.path(), None).unwrap();
        assert_eq!(r.live, 475);
        assert_eq!(abrir(&copia, 1400, &v).unwrap(), b"trajetoria 1400");
    }

    /// Destruir a chave alcança toda cópia que este programa fez dela. Cada
    /// arquivo trocado continua no disco até o sistema escrever por cima, e aqui
    /// um segundo nome o segura para se poder olhar.
    #[test]
    fn jepa_0008_r8_nenhuma_copia_da_chave_fica_para_tras() {
        let d = tempfile::tempdir().unwrap();
        let fora = tempfile::tempdir().unwrap();
        let p = d.path().join(name(1));
        let (k, _) = open(d.path(), None).unwrap();
        k.create(&ids(1..4)).unwrap();
        drop(k);
        let at = HEADER + SLOT + 24;
        let chave = std::fs::read(&p).unwrap()[at..at + 32].to_vec();
        // Cada abertura, e uma queda que deixou um arquivo pela metade.
        for i in 0..3 {
            std::fs::hard_link(&p, fora.path().join(format!("velho{i}"))).unwrap();
            drop(open(d.path(), None).unwrap());
        }
        let meio = d.path().join(format!("{}.tmp", name(1)));
        std::fs::copy(&p, &meio).unwrap();
        std::fs::hard_link(&meio, fora.path().join("meio")).unwrap();

        let (k, _) = open(d.path(), None).unwrap();
        k.destroy(TrajectoryId(2)).unwrap();
        for pasta in [d.path(), fora.path()] {
            for e in std::fs::read_dir(pasta).unwrap() {
                let e = e.unwrap().path();
                let b = std::fs::read(&e).unwrap();
                let tem = b.windows(32).any(|w| w == chave);
                assert!(!tem, "a chave destruída está em {}", e.display());
            }
        }
        (1..4).filter(|t| *t != 2).for_each(|t| drop(selar(&k, t)));
    }
}
