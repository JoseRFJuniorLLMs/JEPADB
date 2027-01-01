//! A marca de durabilidade: até que byte um `fsync` já devolveu com êxito.
//!
//! É escrita **depois** do `fsync`, por isso pode estar atrasada, nunca adiantada.
//! Ela mesma só vai ao disco uma vez por segundo, para não dobrar o custo de cada
//! commit: a morte do processo não a atrasa, só um corte de energia.
//!
//! Duas vagas em setores distantes. A vaga que já está no disco nunca é reescrita
//! antes de a outra também estar: uma queda estraga no máximo uma, e a que sobra
//! é verdadeira.

use crate::frame::u64_at;
use jepa_types::error::IoContext;
use jepa_types::io::{Env, File, OpenMode};
use jepa_types::Result;
use std::io::ErrorKind;
use std::path::Path;

pub const NAME: &str = "durable.jpd";
const MAGIC: [u8; 8] = *b"JPDMARK1";
const SLOT: usize = 48;
const SLOTS: [u64; 2] = [0, 4096];
const SYNC_EVERY_US: u64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Point {
    pub segment: u64,
    pub bytes: u64,
}

#[derive(Debug)]
pub struct Mark {
    file: Box<dyn File>,
    seq: u64,
    last: Point,
    /// A vaga que com certeza está no disco.
    safe: usize,
    synced_at: Option<u64>,
}

fn encode(seq: u64, p: Point) -> [u8; SLOT] {
    let mut b = [0u8; SLOT];
    b[..8].copy_from_slice(&MAGIC);
    b[8..16].copy_from_slice(&seq.to_le_bytes());
    b[16..24].copy_from_slice(&p.segment.to_le_bytes());
    b[24..32].copy_from_slice(&p.bytes.to_le_bytes());
    let c = crc32c::crc32c(&b[..44]);
    b[44..].copy_from_slice(&c.to_le_bytes());
    b
}

fn decode(b: &[u8]) -> Option<(u64, Point)> {
    let b = b.get(..SLOT)?;
    (b[..8] == MAGIC && b[44..] == crc32c::crc32c(&b[..44]).to_le_bytes()).then(|| {
        (
            u64_at(b, 8),
            Point {
                segment: u64_at(b, 16),
                bytes: u64_at(b, 24),
            },
        )
    })
}

/// A vaga mais nova: qual é, a sequência e o que diz.
fn newest(bytes: &[u8]) -> Option<(usize, u64, Point)> {
    (0..SLOTS.len())
        .filter_map(|i| decode(bytes.get(SLOTS[i] as usize..)?).map(|(seq, p)| (i, seq, p)))
        .max_by_key(|(_, seq, _)| *seq)
}

/// A última marca publicada, ou `None` se não há arquivo ou as duas vagas estão
/// ilegíveis, o que vale o mesmo: não se sabe.
pub fn read(env: &Env, dir: &Path) -> Result<Option<Point>> {
    match env.read(&dir.join(NAME), 1 << 16) {
        Ok(b) => Ok(newest(&b).map(|(_, _, p)| p)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).ctx(|| "ler a marca de durabilidade".into()),
    }
}

impl Mark {
    pub fn open(env: &Env, dir: &Path) -> Result<Self> {
        let path = dir.join(NAME);
        let (safe, seq, last) = match env.read(&path, 1 << 16) {
            Ok(b) => newest(&b).unwrap_or_default(),
            Err(e) if e.kind() == ErrorKind::NotFound => {
                env.publish(&path, &[0; SLOTS[1] as usize + 512])
                    .ctx(|| "criar a marca de durabilidade".into())?;
                Default::default()
            }
            Err(e) => return Err(e).ctx(|| "ler a marca de durabilidade".into()),
        };
        let file = env
            .fs
            .open(&path, OpenMode::ReadWrite)
            .ctx(|| "abrir a marca de durabilidade".into())?;
        // O que se acabou de ler pode estar só na memória do sistema.
        file.sync()
            .ctx(|| "sincronizar a marca de durabilidade".into())?;
        Ok(Self {
            file,
            seq,
            last,
            safe,
            synced_at: None,
        })
    }

    /// A primeira marca de um segmento, **antes** de gravar qualquer coisa nele.
    /// Tem de ficar no disco.
    pub fn begin(&mut self, p: Point, now_us: u64) -> Result<()> {
        self.write(p, now_us, true)
            .ctx(|| "gravar a marca de durabilidade".into())
    }

    /// Só depois de um `fsync` do segmento ter devolvido com êxito. Uma falha aqui
    /// não é falha do commit: a marca anterior continua verdadeira.
    pub fn advance(&mut self, p: Point, now_us: u64) {
        // Dois `fsync` podem acabar fora de ordem; a marca nunca recua.
        if (p.segment, p.bytes) > (self.last.segment, self.last.bytes) {
            let _ = self.write(p, now_us, false);
        }
    }

    fn write(&mut self, p: Point, now_us: u64, now: bool) -> std::io::Result<()> {
        let seq = self.seq + 1;
        let slot = 1 - self.safe;
        self.file.write_all_at(SLOTS[slot], &encode(seq, p))?;
        self.seq = seq;
        self.last = p;
        if now
            || self
                .synced_at
                .is_none_or(|t| now_us.saturating_sub(t) >= SYNC_EVERY_US)
        {
            self.file.sync()?;
            self.safe = slot;
            self.synced_at = Some(now_us);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vaga_rasgada_devolve_a_anterior_e_a_marca_nao_recua() {
        let d = tempfile::tempdir().unwrap();
        let env = Env::os();
        assert_eq!(read(&env, d.path()).unwrap(), None);
        let p = |segment, bytes| Point { segment, bytes };
        let mut m = Mark::open(&env, d.path()).unwrap();
        m.begin(p(3, 100), 0).unwrap();
        m.advance(p(3, 200), 1);
        m.advance(p(3, 150), 2);
        m.advance(p(2, 900), 3);
        assert_eq!(read(&env, d.path()).unwrap(), Some(p(3, 200)));
        let path = d.path().join(NAME);
        let mut b = std::fs::read(&path).unwrap();
        // Só a primeira foi ao disco, na vaga 1; a segunda está na 0.
        b[30] ^= 1;
        std::fs::write(&path, &b).unwrap();
        assert_eq!(read(&env, d.path()).unwrap(), Some(p(3, 100)));
        let mut m = Mark::open(&env, d.path()).unwrap();
        m.begin(p(4, 128), 0).unwrap();
        assert_eq!(read(&env, d.path()).unwrap(), Some(p(4, 128)));
    }
}
